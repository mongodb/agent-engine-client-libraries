/**
 * SecureToolWrapper — routes all tool calls through OE for logging and policy enforcement.
 *
 * Provides:
 *   SecureToolWrapper: wraps tool execution calls to route through OE
 *   createSecureToolFunction: wraps a tool function with runtime context lookup
 *   requestOeApproval / reportOeResult: low-level OE HTTP helpers (exported for SecureLLMProxy)
 *   PolicyDeniedException / ToolExecutionError / LLMInvocationError: exception classes
 */

import { AsyncLocalStorage } from "node:async_hooks";
import { isDeepStrictEqual } from "node:util";

import { create } from "@bufbuild/protobuf";

import { getLogger } from "./logger.js";
import { ownerDelivered } from "./owner_callback.js";
import {
  ElicitationInfoSchema,
  SuspendPayloadSchema,
  ToolExecuteResponseSchema,
  coerceTokenUsage,
  type ElicitationInfo,
  type GuardrailMeta,
  type ToolExecuteResponse,
  type ToolResultRequest,
} from "./models.js";
import {
  classifyToolAPIError,
  redactThrownToolError,
  redactToolErrorText,
  requestCredentialValues,
  requestNamedCredentialValues,
  ToolAPIErrorSchema,
  type ToolAPIError,
} from "./tool_api_error.js";
import {
  getRequestTimeout,
  getToolReadTimeout,
  logToolRequest,
  logToolResult,
  logCachedResult,
  logPolicyBlocked,
  OE_RETRYABLE_MAX_ATTEMPTS,
} from "./utils.js";
import {
  getCurrentExecutionId,
  getCurrentOeOwnerUrl,
  getCurrentUserId,
  getCurrentWrapper,
  getRequestedSuspend,
  runWithCallAbortSignal,
  runWithCustomerOrigin,
  reportOeOwnerUrlFailure,
  runWithSuspendRequestContext,
  withExecutionSignal,
  isExecutionAborted,
} from "./context.js";
import { withoutA2AHeaders } from "./a2a_headers.js";

/** The abort surfaced when the execution-wide signal ends a call mid-flight. */
function executionAbortedError(cause: unknown): Error {
  const err = new Error("The operation was aborted", { cause });
  err.name = "AbortError";
  return err;
}
import { getSuspendHandler } from "./hooks.js";
import {
  fetchPlatform,
  getFetchOptionsForLongCall,
  getFetchOptionsWithTLS,
} from "./tls_client.js";
import {
  discardResponseBody,
  retryAfterWaitMs,
  waitForRetry,
} from "./server/http_retry.js";
import { SpanStatusCode } from "@opentelemetry/api";
import { ZodError, z } from "zod";
import { getCurrentTraceContext, getTracer } from "./tracing/setup.js";
import { runWithToolMemoryReadOwnership } from "./tool_memory_ownership.js";
import {
  ActivityContextSchema,
  ActivityKind,
  ActivityOutcomeKind,
  ActivityReplay,
  DurableActivityDeniedError,
  DurableActivityInterrupted,
  type DurableMemoryState,
  OperationPathSchema,
  OperationPathSegmentSchema,
  ReplayedActivityFailedError,
  WorkflowClient,
  WorkflowClientError,
  WorkflowErrorCode,
  activityRequiresReconstruction,
  allocateActivityPosition,
  allocateToolEffectPosition,
  buildActivityCommand,
  currentAttemptContext,
  interruptedActivityAnswered,
  recordInterruptedActivity,
  recordObservedActivity,
  runSerialActivity,
  toolActivityKey,
  unwrapActivityOutcome,
  type OnUnknownOutcome,
  type OperationPath,
  validateOnUnknownOutcome,
} from "./workflow/index.js";
import { semanticInputFromJson, valueToJson } from "./workflow/activity.js";

const logger = getLogger("agent_engine_runner_shared.secure_wrapper");
const DURABLE_TOOL_RESULT_JSON_ERROR =
  "durable workflow values must be JSON-safe";

// =============================================================================
// Token usage extraction
// =============================================================================

/**
 * Normalized usage shape returned by `extractUsage`.
 * Mirrors Python's dict-shaped return so downstream consumers can pass these
 * fields straight into `reportOeResult`.
 */
export interface ExtractedUsage {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  model: string | null;
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/**
 * Extract token usage from an LLM response's `response_metadata`.
 *
 * Handles provider-variant key names:
 *   - OpenAI:   `response_metadata.usage.{prompt_tokens, completion_tokens, total_tokens}`
 *   - Anthropic: `response_metadata.usage.{input_tokens, output_tokens}`
 *   - Some providers: `response_metadata.token_usage.{...}`
 *
 * Returns an object with keys `prompt_tokens`, `completion_tokens`,
 * `total_tokens`, `model`. All values may be `null` if unavailable.
 *
 * Mirrors Python's `agent_engine_runner_shared.secure_wrapper.extract_usage` 1:1.
 */
export function extractUsage(
  response: unknown,
  fallbackModel: string | null = null,
): ExtractedUsage {
  const result: ExtractedUsage = {
    prompt_tokens: null,
    completion_tokens: null,
    total_tokens: null,
    model: fallbackModel,
  };

  const respObj = isObject(response) ? response : {};
  const rm = isObject(respObj["response_metadata"])
    ? respObj["response_metadata"]
    : {};

  // Coerce each key independently so an empty or malformed `usage`
  // still falls through to `token_usage`.
  let usageTu = coerceTokenUsage(rm["usage"]);
  if (usageTu === undefined) {
    usageTu = coerceTokenUsage(rm["token_usage"]);
  }
  if (usageTu === undefined) {
    usageTu = coerceTokenUsage(respObj["usage_metadata"]);
  }
  if (usageTu === undefined) {
    usageTu = coerceTokenUsage(respObj["usage"]);
  }

  if (usageTu !== undefined) {
    const prompt = usageTu.promptTokens ?? usageTu.inputTokens;
    const completion = usageTu.completionTokens ?? usageTu.outputTokens;
    const total = usageTu.totalTokens;
    if (prompt != null) result.prompt_tokens = prompt;
    if (completion != null) result.completion_tokens = completion;
    if (total != null) {
      result.total_tokens = total;
    } else if (
      result.prompt_tokens !== null &&
      result.completion_tokens !== null
    ) {
      result.total_tokens = result.prompt_tokens + result.completion_tokens;
    }
    if (usageTu.model) result.model = usageTu.model;
  }

  // Python: `rm.get("model_name") or rm.get("model") or fallback_model`
  const modelName =
    (rm["model_name"] as string | undefined) ||
    (rm["model"] as string | undefined) ||
    result.model ||
    fallbackModel;
  result.model = modelName ?? null;

  return result;
}

// =============================================================================
// Exceptions
// =============================================================================

export class PolicyDeniedException extends Error {
  readonly reason: string;
  /** Guardrail policy identity when the denial came from a guardrail policy. */
  readonly guardrailMeta: GuardrailMeta | null;
  constructor(
    reason: string,
    guardrailMeta: GuardrailMeta | null = null,
    options?: ErrorOptions,
  ) {
    super(`Policy denied: ${reason}`, options);
    this.name = "PolicyDeniedException";
    this.reason = reason;
    this.guardrailMeta = guardrailMeta;
  }
}

/**
 * OE never gave a readable answer to a /tool/execute request. It stays a
 * PolicyDeniedException for model calls; a tool call turns it into a
 * ToolPlatformError, because OE may already have run the tool.
 */
class OEUnreachableError extends PolicyDeniedException {
  constructor(reason: string, options?: ErrorOptions) {
    super(reason, null, options);
  }
}

class OERetryAfterError extends Error {
  readonly waitMs: number;
  constructor(waitMs: number, options?: ErrorOptions) {
    super(`OE retry after ${waitMs}ms`, options);
    this.name = "OERetryAfterError";
    this.waitMs = waitMs;
  }
}

/** Raised when tool execution fails. */
export class ToolExecutionError extends Error {
  readonly error: string;
  constructor(error: string, options?: ErrorOptions) {
    super(`Tool execution error: ${error}`, options);
    this.name = "ToolExecutionError";
    this.error = error;
  }
}

/**
 * The runner was lost while this durable tool call was in flight, so it may
 * have taken effect and OE did not run it again. `error` is OE's message,
 * written for the model reading it.
 */
export class ToolOutcomeUnknownError extends ToolExecutionError {
  constructor(error: string, options?: ErrorOptions) {
    super(error, options);
    this.name = "ToolOutcomeUnknownError";
  }
}

/**
 * Raised when the platform, not the tool, failed a tool call.
 *
 * The tool may already have run, for example when OE rejects or never
 * acknowledges its result, so it must not reach the model as a failed tool it
 * could call again: the wrapper records it and refuses the execution's next
 * model call and durable step (see {@link SecureToolWrapper.throwIfPlatformFailed}).
 */
export class ToolPlatformError extends ToolExecutionError {
  constructor(error: string, options?: ErrorOptions) {
    super(error, options);
    this.name = "ToolPlatformError";
  }
}

const TERMINAL_EXECUTION_REASONS: Record<string, string> = {
  "execution already error":
    "This execution already ended in error; later tool calls are rejected.",
  "execution already completed":
    "This execution already completed; later tool calls are rejected.",
  "execution already cancelled":
    "This execution was cancelled; later tool calls are rejected.",
};

export class TerminalExecutionError extends ToolPlatformError {
  constructor(error: string, options?: ErrorOptions) {
    super(error, options);
    this.name = "TerminalExecutionError";
  }
}

export function raiseForOeRejection(
  reason: string | null | undefined,
  guardrailMeta: GuardrailMeta | null = null,
): never {
  const text = reason ?? "Policy denied";
  if (Object.hasOwn(TERMINAL_EXECUTION_REASONS, text)) {
    throw new TerminalExecutionError(TERMINAL_EXECUTION_REASONS[text]);
  }
  throw new PolicyDeniedException(text, guardrailMeta);
}

/**
 * Raised when a tool call outlives its deadline.
 *
 * Distinct from PolicyDeniedException on purpose. A timeout means the call was
 * permitted and ran — it just ran too long — so reporting it as a denial sends
 * the developer to debug governance instead of their tool.
 */
export class ToolCallTimeoutError extends ToolExecutionError {
  readonly toolName: string;
  readonly timeoutSeconds: number;
  readonly elapsedSeconds: number;
  constructor(
    toolName: string,
    timeoutSeconds: number,
    elapsedSeconds: number,
    options?: ErrorOptions,
  ) {
    const message =
      `Tool '${toolName}' timed out after ${elapsedSeconds.toFixed(1)}s ` +
      `(deadline ${timeoutSeconds.toFixed(0)}s). It can be given longer via ` +
      `RUNNER_TOOL_READ_TIMEOUT, or interrupted while running.`;
    super(message, options);
    this.name = "ToolCallTimeoutError";
    this.message = message;
    this.toolName = toolName;
    this.timeoutSeconds = timeoutSeconds;
    this.elapsedSeconds = elapsedSeconds;
  }
}

/**
 * Whether an error is this call outliving a deadline, as opposed to a transport
 * failure. Covers the caller's AbortSignal.timeout and Undici's own
 * headers/body budgets, which surface as a TypeError carrying a code.
 */
function isCallDeadlineError(exc: Error): boolean {
  if (exc.name === "TimeoutError") return true;
  const code = (exc as { cause?: { code?: string } }).cause?.code;
  return code === "UND_ERR_HEADERS_TIMEOUT" || code === "UND_ERR_BODY_TIMEOUT";
}

class DurableToolActivityFailedError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "DurableToolActivityFailedError";
  }
}

const DURABLE_TOOL_FAILURE_PREFIX = "__agentic_durable_tool_failure_v1__:";

const durableToolBody = new AsyncLocalStorage<true>();
const DURABLE_TOOL_FAILURE_FALLBACK = "durable activity failed";

function toolErrorMessage(error: unknown): string {
  const message =
    error instanceof ToolExecutionError
      ? error.error
      : error instanceof Error
        ? error.message
        : String(error);
  return message || DURABLE_TOOL_FAILURE_FALLBACK;
}

/**
 * Encode a tool call's failure as a string a durable record can keep: its
 * kind, redacted message and classification fields. {@link decodeToolFailure}
 * rebuilds the same error type from it, in this process or another.
 */
export function encodeToolFailure(error: unknown): string {
  const payload: Record<string, unknown> = {
    kind: "execution",
    // Recorded with the durable outcome and replayed to the model on resume.
    message: redactToolErrorText(
      toolErrorMessage(error),
      requestNamedCredentialValues(),
    ),
  };
  if (error instanceof ToolCallTimeoutError) {
    payload["kind"] = "timeout";
    payload["tool_name"] = error.toolName;
    payload["timeout_seconds"] = error.timeoutSeconds;
    payload["elapsed_seconds"] = error.elapsedSeconds;
  } else if (error instanceof ExternalAPICallError) {
    payload["kind"] = "external_api";
    payload["tool_api_error"] = error.tool_api_error;
  } else if (error instanceof ToolPlatformError) {
    // A replay must still keep a platform failure away from the model.
    payload["kind"] = "platform";
  }
  return `${DURABLE_TOOL_FAILURE_PREFIX}${JSON.stringify(payload)}`;
}

/**
 * Rebuild the error {@link encodeToolFailure} recorded, with its class and
 * fields. A string without the encoding's prefix is OE's own failure message.
 */
export function decodeToolFailure(
  message: string,
  cause?: Error,
): ToolExecutionError {
  if (!message.startsWith(DURABLE_TOOL_FAILURE_PREFIX)) {
    // Every failure a runner reports is prefixed, so this one is OE's own.
    if (
      cause instanceof WorkflowClientError &&
      cause.code === WorkflowErrorCode.OUTCOME_UNKNOWN &&
      message
    ) {
      return new ToolOutcomeUnknownError(message, { cause });
    }
    return new ToolExecutionError(message || DURABLE_TOOL_FAILURE_FALLBACK, {
      cause,
    });
  }
  let payload: unknown;
  try {
    payload = JSON.parse(message.slice(DURABLE_TOOL_FAILURE_PREFIX.length));
  } catch {
    return new ToolExecutionError(message, { cause });
  }
  if (!isObject(payload)) return new ToolExecutionError(message, { cause });
  const failureMessage =
    typeof payload["message"] === "string" && payload["message"]
      ? payload["message"]
      : DURABLE_TOOL_FAILURE_FALLBACK;
  const kind = payload["kind"];
  if (kind === "platform") {
    return new ToolPlatformError(failureMessage, { cause });
  }
  if (kind === "external_api") {
    const parsed = ToolAPIErrorSchema.safeParse(payload["tool_api_error"]);
    if (!parsed.success) {
      return new ToolExecutionError(failureMessage, { cause });
    }
    return new ExternalAPICallError(failureMessage, parsed.data, { cause });
  }
  if (kind !== "timeout") {
    return new ToolExecutionError(failureMessage, { cause });
  }
  const toolName = payload["tool_name"];
  const timeoutSeconds = payload["timeout_seconds"];
  const elapsedSeconds = payload["elapsed_seconds"];
  if (
    typeof toolName !== "string" ||
    typeof timeoutSeconds !== "number" ||
    !Number.isFinite(timeoutSeconds) ||
    typeof elapsedSeconds !== "number" ||
    !Number.isFinite(elapsedSeconds)
  ) {
    return new ToolExecutionError(failureMessage, { cause });
  }
  return new ToolCallTimeoutError(toolName, timeoutSeconds, elapsedSeconds, {
    cause,
  });
}

export class ExternalAPICallError extends ToolExecutionError {
  readonly tool_api_error: ToolAPIError;
  constructor(
    error: string,
    toolApiError: ToolAPIError,
    options?: ErrorOptions,
  ) {
    super(error, options);
    this.name = "ExternalAPICallError";
    this.tool_api_error = toolApiError;
  }
}

export class LLMInvocationError extends Error {
  readonly error: string;
  /** Invoke-owner attribution. Only `"llm"` means the provider failed. */
  readonly source?: string;
  /**
   * Machine-readable classification the tool sandbox stamped on the failure
   * (e.g. a provider credential rejection), when it did. Travels to the
   * OE/UI on the ERROR chunk metadata instead of the generic invocation
   * code so consumers can classify without string-matching prose.
   */
  readonly error_code?: string;
  constructor(
    error: string,
    options?: ErrorOptions & { source?: string; error_code?: string },
  ) {
    super(`LLM invocation error: ${error}`, options);
    this.name = "LLMInvocationError";
    this.error = error;
    this.source = options?.source;
    this.error_code = options?.error_code;
  }
}

// =============================================================================
// OE Communication Helpers
// =============================================================================

export interface RequestOeApprovalArgs {
  oeUrl: string;
  executionId: string;
  toolName: string;
  arguments: Record<string, unknown>;
  step: number;
  kind?: string | null;
  isLocal?: boolean;
  /** Top-level tool argument names to redact from execution logs. */
  redactFields?: readonly string[];
  provider?: string | null;
  scopes?: readonly string[];
  metadata?: Record<string, unknown>;
  /** Stable LLM tool-call id, forwarded to OE for the execution-log join key. */
  toolCallId?: string;
  /** Caller-provided headers carried only for this active request. */
  customHeaders?: Record<string, string>;
  /**
   * Overall request deadline in milliseconds. Defaults to `getToolReadTimeout()`.
   * The LLM proxy passes a longer value (`LLM_READ_TIMEOUT`) for `invoke_llm`,
   * because OE holds `/tool/execute` open while the LLM call completes — the
   * analog of Python's `httpx.Timeout(get_request_timeout(), read=LLM_READ_TIMEOUT)`.
   */
  timeoutMs?: number;
  /**
   * Set by callers that pause for the guardrail review a halt names and then
   * resolve the call with `reviewId`.
   */
  reviewProtocol?: number | null;
  /** Asks OE to answer this invoke_llm call from a decided guardrail review. */
  reviewId?: string | null;
}

/**
 * OE refused to answer a resolving call from a guardrail review: the review is
 * unknown or undecided, or the call is not the reviewed one.
 */
export const GUARDRAIL_REVIEW_INVALID_CODE = "GUARDRAIL_REVIEW_INVALID";

/** Whether OE refused a resolving call: the review cannot answer this request. */
async function isGuardrailReviewRefusal(response: Response): Promise<boolean> {
  if (response.status !== 409) return false;
  try {
    // Read a clone so a malformed body leaves the original intact for the
    // caller's discard path.
    const body: unknown = await response.clone().json();
    return isObject(body) && body["code"] === GUARDRAIL_REVIEW_INVALID_CODE;
  } catch {
    return false;
  }
}

/**
 * Request approval from OE before executing a tool/LLM call.
 * Any HTTP or network error becomes PolicyDeniedException — fail-safe.
 */
export async function requestOeApproval(
  args: RequestOeApprovalArgs,
): Promise<ToolExecuteResponse> {
  try {
    return await requestOeApprovalRaw(args);
  } catch (exc) {
    if (exc instanceof OERetryAfterError) {
      throw new OEUnreachableError("OE unreachable; blocking for safety", {
        cause: exc,
      });
    }
    throw exc;
  }
}

async function requestOeApprovalRaw(
  args: RequestOeApprovalArgs,
): Promise<ToolExecuteResponse> {
  const {
    oeUrl,
    executionId,
    toolName,
    arguments: toolArgs,
    step,
    kind,
    isLocal = true,
    redactFields,
    provider,
    scopes,
    metadata,
    toolCallId,
    customHeaders,
    timeoutMs,
    reviewProtocol,
    reviewId,
  } = args;

  const { traceId, spanId } = getCurrentTraceContext();
  const body: Record<string, unknown> = {
    execution_id: executionId,
    tool_name: toolName,
    arguments: toolArgs,
    step_number: step,
    tool_call_id: toolCallId ?? null,
    kind: kind ?? null,
    is_local: isLocal,
    redact_fields: redactFields ?? [],
    provider: provider ?? null,
    scopes: scopes ?? [],
    metadata: metadata ?? {},
    // The OE forwards these to the tool pod, and tools must never hold an
    // A2A credential, even when the OE-side strip is off.
    custom_headers: customHeaders && withoutA2AHeaders(customHeaders),
    trace_id: traceId ?? undefined,
    span_id: spanId ?? undefined,
  };
  // Each review field is sent only when set, matching Python: a resolving
  // call that names a review without opting in still reaches OE's refusal
  // instead of silently running as an ordinary model call.
  if (reviewProtocol != null) body["review_protocol"] = reviewProtocol;
  if (reviewId != null) body["review_id"] = reviewId;

  let resp: Response;
  // The OE keeps /tool/execute open until the tool returns, so this deadline
  // bounds the tool's own runtime. Callers with a different profile (the LLM
  // proxy) pass their own timeoutMs.
  const deadlineMs = timeoutMs ?? getToolReadTimeout() * 1000;
  const startedAt = Date.now();
  try {
    // Undici's own headers/body budgets have to be raised to the call deadline
    // too, or they cap it independently of the AbortSignal. The connect budget
    // stays short so an unreachable OE still fails fast.
    const tlsOptions = getFetchOptionsForLongCall(oeUrl, deadlineMs);
    resp = await fetchPlatform(`${oeUrl.replace(/\/$/, "")}/tool/execute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: withExecutionSignal(AbortSignal.timeout(deadlineMs)),
      ...tlsOptions,
    });
    if (!resp.ok) {
      const status = resp.status;
      const statusText = resp.statusText;
      const retryAfter = resp.headers?.get?.("Retry-After") ?? null;
      if (status === 409 && (await isGuardrailReviewRefusal(resp))) {
        logger.error(
          { step, toolName },
          "OE refused to resolve the guardrail review",
        );
        throw new LLMInvocationError(
          "Guardrail review could not resolve this call",
          { error_code: GUARDRAIL_REVIEW_INVALID_CODE },
        );
      }
      await discardResponseBody(resp);
      if (status === 503) {
        const waitMs = retryAfterWaitMs(retryAfter);
        if (waitMs !== null) {
          throw new OERetryAfterError(waitMs);
        }
      }
      throw new Error(`HTTP ${status}: ${statusText}`);
    }
  } catch (exc) {
    // Only a refused review keeps its own failure type through the fail-safe
    // conversion below; every other LLMInvocationError stays fail-safe.
    if (
      exc instanceof LLMInvocationError &&
      exc.error_code === GUARDRAIL_REVIEW_INVALID_CODE
    ) {
      throw exc;
    }
    if (exc instanceof OERetryAfterError) {
      throw exc;
    }
    // The execution-wide signal firing mid-fetch is a cancel/drain, not an
    // unreachable OE: the abort arrives here as whatever reason value the
    // controller carried (not reliably an Error), so key on the signal and
    // surface a real AbortError — the call settles interrupted rather than
    // wearing a policy denial it never earned.
    if (isExecutionAborted()) {
      throw executionAbortedError(exc);
    }
    // AbortSignal.any propagates the reason of whichever signal fired, so a
    // TimeoutError is this call's own deadline; an AbortError is the execution
    // being torn down (cancel/interrupt), which is not a timeout. Undici raises
    // its own headers/body deadline as a TypeError with a code rather than a
    // TimeoutError, so match that too — it is still the call outliving a
    // deadline, and reporting it as an unreachable OE is what this replaces.
    if (exc instanceof Error && isCallDeadlineError(exc)) {
      const elapsedSeconds = (Date.now() - startedAt) / 1000;
      logger.error(
        { step, toolName, elapsedSeconds },
        `Step ${step}: Tool '${toolName}' timed out`,
      );
      throw new ToolCallTimeoutError(
        toolName,
        deadlineMs / 1000,
        elapsedSeconds,
        { cause: exc },
      );
    }
    logger.error(
      { step, err: String(exc) },
      `Step ${step}: Failed to request OE approval`,
    );
    throw new OEUnreachableError("OE unreachable; blocking for safety", {
      cause: exc,
    });
  }

  // Reading the body is part of the fail-safe contract: a 200 with a
  // non-JSON/truncated body (e.g. a proxy error page) must still block rather
  // than surface a raw SyntaxError that bypasses the policy-denied path.
  let data: unknown;
  try {
    data = await resp.json();
  } catch (exc) {
    logger.error(
      { step, err: String(exc) },
      `Step ${step}: Failed to read OE approval response`,
    );
    throw new OEUnreachableError(
      "OE response unreadable; blocking for safety",
      { cause: exc },
    );
  }
  // A schema mismatch is a programming/contract bug, not a network error, so
  // let the ZodError propagate rather than masking it as a policy denial.
  return ToolExecuteResponseSchema.parse(data);
}

/**
 * Repeat the same /tool/execute while OE says the failure is retryable.
 * Reservation-loss returns status=error with retryable=true after releasing
 * the step stamp. Retrying the same step here keeps durable activity from
 * recording FAILED on a call that can still succeed.
 */
export async function requestOeApprovalRetryable(
  args: RequestOeApprovalArgs,
): Promise<ToolExecuteResponse> {
  // Started as the active span before the first requestOeApproval call, so
  // its trace_id/span_id — read via getCurrentTraceContext() inside
  // requestOeApproval — reflect this span, not whatever was active before it.
  // Without a span here, a retried call (OE-side reservation loss) is
  // invisible: the surrounding tool-node span just looks slower, with no
  // record of how many attempts happened or how long each took.
  return getTracer().startActiveSpan(
    "secure_wrapper.request_oe_approval",
    async (span) => {
      let attemptCount = 0;
      try {
        let response: ToolExecuteResponse | undefined;
        for (let attempt = 0; attempt < OE_RETRYABLE_MAX_ATTEMPTS; attempt++) {
          try {
            response = await requestOeApprovalRaw(args);
          } catch (err) {
            if (!(err instanceof OERetryAfterError)) {
              throw err;
            }
            attemptCount = attempt + 1;
            if (attempt >= OE_RETRYABLE_MAX_ATTEMPTS - 1) {
              throw new OEUnreachableError(
                "OE unreachable; blocking for safety",
                { cause: err },
              );
            }
            const waited = await waitForRetry(
              err.waitMs,
              withExecutionSignal(new AbortController().signal),
            );
            if (!waited) {
              // The wait only ends early when the execution-wide signal fired:
              // a cancel/drain, not an unreachable OE — settle interrupted,
              // never denied.
              if (isExecutionAborted()) {
                throw executionAbortedError(err);
              }
              throw new OEUnreachableError(
                "OE unreachable; blocking for safety",
                { cause: err },
              );
            }
            continue;
          }
          attemptCount = attempt + 1;
          if (response.status !== "error" || !response.retryable) {
            break;
          }
        }
        if (response === undefined) {
          throw new OEUnreachableError("OE unreachable; blocking for safety");
        }
        return response;
      } catch (err) {
        span.recordException(err as Error);
        span.setStatus({ code: SpanStatusCode.ERROR });
        throw err;
      } finally {
        span.setAttribute("attempt_count", attemptCount);
        span.end();
      }
    },
  );
}

export interface ReportOeResultArgs {
  oeUrl: string;
  executionId: string;
  toolName: string;
  step: number;
  toolCallId?: string;
  status: string;
  result?: unknown;
  error?: string | null;
  durationMs: number;
  podName?: string | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
  totalTokens?: number | null;
  model?: string | null;
  kind?: string | null;
  metadata?: Record<string, unknown>;
  /**
   * Validated replica-specific OE owner base URL, already checked against
   * `oeUrl` by the caller. When set, a single owner pre-attempt runs before the
   * service loop and does not consume the service retry budget; the owner is
   * best-effort, so any failure — a transport error OR any non-2xx response —
   * marks the replica unusable and falls through to the trusted `oeUrl` loop.
   * The owner is never retried and an owner response never throws.
   */
  ownerUrl?: string | null;
  /** Called once when the owner pre-attempt fails, before service fallback. */
  onOwnerFailure?: (() => void) | null;
  toolApiError?: ToolAPIError | null;
}

/**
 * Report an execution result and require OE to acknowledge settlement.
 *
 * Started as the active span before getCurrentTraceContext() is read below,
 * so the trace_id/span_id put on the wire reflect this span. Without a span
 * here, a slow-to-ack OE (or a retried settlement) is invisible: the
 * surrounding tool-node span just looks slower, with no record of how many
 * attempts happened.
 */
export async function reportOeResult(args: ReportOeResultArgs): Promise<void> {
  return getTracer().startActiveSpan(
    "secure_wrapper.report_oe_result",
    async (span) => {
      let attemptCount = 0;
      try {
        await reportOeResultAttempts(args, (count) => {
          attemptCount = count;
        });
      } catch (err) {
        span.recordException(err as Error);
        span.setStatus({ code: SpanStatusCode.ERROR });
        throw err;
      } finally {
        span.setAttribute("attempt_count", attemptCount);
        span.end();
      }
    },
  );
}

async function reportOeResultAttempts(
  args: ReportOeResultArgs,
  onAttempt: (attemptCount: number) => void,
): Promise<void> {
  const {
    oeUrl,
    executionId,
    toolName,
    step,
    status,
    result,
    error,
    durationMs,
    podName,
    promptTokens,
    completionTokens,
    totalTokens,
    model,
    kind,
    metadata,
    toolCallId,
    ownerUrl,
    onOwnerFailure,
    toolApiError,
  } = args;

  const { traceId, spanId } = getCurrentTraceContext();
  const body: ToolResultRequest = {
    execution_id: executionId,
    step_number: step,
    tool_name: toolName,
    tool_call_id: toolCallId ?? undefined,
    status,
    result,
    error: error ?? undefined,
    duration_ms: durationMs,
    pod_name: podName ?? undefined,
    prompt_tokens: promptTokens ?? undefined,
    completion_tokens: completionTokens ?? undefined,
    total_tokens: totalTokens ?? undefined,
    model: model ?? undefined,
    kind: kind ?? undefined,
    metadata: metadata ?? {},
    trace_id: traceId ?? undefined,
    span_id: spanId ?? undefined,
    tool_api_error: toolApiError ?? undefined,
  };

  const serializedBody = JSON.stringify(body);
  const serviceUrl = `${oeUrl.replace(/\/$/, "")}/tool/result`;

  // Owner pre-attempt per the shared owner-callback policy (owner_callback.ts):
  // a single best-effort POST that does not consume the service retry budget.
  const ownerResultUrl = ownerUrl
    ? `${ownerUrl.replace(/\/$/, "")}/tool/result`
    : null;
  const attemptOffset = ownerResultUrl === null ? 0 : 1;
  if (ownerResultUrl !== null) onAttempt(1);
  if (
    ownerResultUrl !== null &&
    (await ownerDelivered(
      ownerResultUrl,
      () => ({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializedBody,
        signal: AbortSignal.timeout(getRequestTimeout() * 1000),
        ...getFetchOptionsWithTLS(ownerResultUrl),
      }),
      (msg) => logger.warn(`/tool/result ${msg} URL ${serviceUrl}`),
    ))
  ) {
    return;
  }
  if (ownerResultUrl !== null) {
    onOwnerFailure?.();
  }

  const tlsOptions = getFetchOptionsWithTLS(serviceUrl);
  let lastError: unknown;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    let retryWaitMs: number | null = null;
    onAttempt(attemptOffset + attempt + 1);
    let response: Response | undefined;
    try {
      response = await fetchPlatform(serviceUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: serializedBody,
        signal: AbortSignal.timeout(getRequestTimeout() * 1000),
        ...tlsOptions,
      });
    } catch (error) {
      lastError = error;
    }
    if (response !== undefined) {
      const ok = response.ok;
      const responseStatus = response.status;
      const retryAfter = response.headers?.get?.("Retry-After") ?? null;
      await discardResponseBody(response);
      if (ok) return;
      const error = new ToolPlatformError(
        `OE rejected result settlement with HTTP ${responseStatus}`,
      );
      if (responseStatus >= 400 && responseStatus < 500) {
        throw error;
      }
      lastError = error;
      if (responseStatus === 503) {
        retryWaitMs = retryAfterWaitMs(retryAfter);
      }
    }
    if (attempt < 2) {
      await new Promise((resolve) =>
        setTimeout(resolve, retryWaitMs ?? 100 * 2 ** attempt),
      );
    }
  }
  throw new ToolPlatformError(
    `OE did not acknowledge tool result settlement: ${String(lastError)}`,
  );
}

// =============================================================================
// Interrupt marker
// =============================================================================

// Marker key for an OE-triggered call interruption, kept out of the plain
// shape a real tool result could return, and namespaced to avoid collision
// with a tool's own artifact keys.
//
import { CALL_INTERRUPTED_ARTIFACT_KEY } from "./call_interrupted.js";
import { CALL_INTERRUPT_REASON, type DrainRegistry } from "./server/drain.js";

// Re-exported so existing `secure_wrapper.js` importers keep working; the
// canonical owner is `./call_interrupted.js` (see its comment).
export { CALL_INTERRUPTED_ARTIFACT_KEY };
export const INTERRUPTED_CALL_CONTENT =
  "This call was stopped before completing.";

// Identity-checked sentinel distinguishing an OE-triggered interrupt from any
// real tool return value. Never shape-checked — a tool cannot return this by accident.
class CallInterrupted {}
const CALL_INTERRUPTED = new CallInterrupted();

/**
 * Race a tool body against its per-call abort signal. Node has no preemptive
 * cancel: the abort stops the wait so the graph continues, while the body's
 * detached promise runs out — its late settlement is swallowed by the race's
 * own handlers.
 */
function raceWithCallAbort<T>(
  task: Promise<T>,
  signal: AbortSignal,
): Promise<T> {
  if (signal.aborted) {
    return Promise.reject(callAbortError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(callAbortError());
    signal.addEventListener("abort", onAbort, { once: true });
    task.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(error instanceof Error ? error : new Error(String(error)));
      },
    );
  });
}

/** The race's rejection shape: AbortError, so error paths read it as interrupted. */
function callAbortError(): Error {
  const error = new Error(INTERRUPTED_CALL_CONTENT);
  error.name = "AbortError";
  return error;
}

/** A whole-run drain latched before the tool body started. */
function drainAbortError(): Error {
  const error = new Error("execution is draining");
  error.name = "AbortError";
  return error;
}

const INTERRUPTED_WIRE_MARKER = Object.freeze({
  [CALL_INTERRUPTED_ARTIFACT_KEY]: true,
});

/** Canonical tool inputs used for durable identity and replay matching. */
interface ToolActivityInput {
  arguments: Record<string, unknown>;
  is_local: boolean;
  metadata?: Record<string, unknown>;
  provider?: string;
  scopes?: string[];
  tool_call_id?: string;
  /** Set for OAuth tools, whose recorded results are typed outcome envelopes. */
  oauth_outcome?: 1;
}

function isLocalTool(options: ExecuteToolOptions): boolean {
  return (
    (options.isLocal ?? true) &&
    !options.provider &&
    (options.scopes?.length ?? 0) === 0
  );
}

function buildToolActivityInput(
  args: Record<string, unknown>,
  options: ExecuteToolOptions,
): ToolActivityInput {
  const input: ToolActivityInput = {
    arguments: args,
    is_local: isLocalTool(options),
  };
  if (options.metadata !== undefined) input.metadata = options.metadata;
  if (options.provider != null) {
    input.provider = options.provider;
    // OE compares a tool's input exactly on replay, so a history recorded
    // before typed OAuth outcomes is refused before its result is decoded.
    input.oauth_outcome = 1;
  }
  if (options.scopes !== undefined && options.scopes.length > 0) {
    input.scopes = [...options.scopes].sort();
  }
  if (options.toolCallId) input.tool_call_id = options.toolCallId;
  return input;
}

function encodeToolActivityResult(value: unknown): unknown {
  let encoded: unknown;
  if (value === CALL_INTERRUPTED) {
    encoded = INTERRUPTED_WIRE_MARKER;
  } else if (
    typeof value !== "object" ||
    value === null ||
    Array.isArray(value) ||
    !(CALL_INTERRUPTED_ARTIFACT_KEY in value)
  ) {
    encoded = value;
  } else {
    const result = { ...(value as Record<string, unknown>) };
    delete result[CALL_INTERRUPTED_ARTIFACT_KEY];
    encoded = result;
  }
  assertDurableToolResultJsonSafe(encoded);
  return encoded;
}

function assertDurableToolResultJsonSafe(value: unknown): void {
  let roundTripped: unknown;
  try {
    roundTripped = valueToJson(semanticInputFromJson(value));
  } catch {
    throw new TypeError(DURABLE_TOOL_RESULT_JSON_ERROR);
  }
  if (!isDeepStrictEqual(value, roundTripped)) {
    throw new TypeError(DURABLE_TOOL_RESULT_JSON_ERROR);
  }
}

/** Name of the durable activity that records one OAuth consent wait. */
export const OAUTH_AUTHORIZATION_ACTIVITY_NAME = "oauth.authorization";

const OAUTH_STILL_REQUIRED =
  "OAuth authorization is still required after continuation";

/**
 * The recorded outcome of one OAuth tool phase. A resource result is nested
 * under `result`, so a tool's own data can never read as a consent challenge.
 */
const OAuthOutcomeSchema = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("result"), result: z.unknown() }).strict(),
  z
    .object({
      kind: z.literal("authorization_required"),
      elicitation: ElicitationInfoSchema,
      // The recorded challenge activity: it names this wait even when the
      // credential broker coalesces several calls into one consent flow.
      activity_id: z.string().min(1),
      // Operational-step watermark OE reported before the wait.
      step: z.number().int().min(1),
    })
    .strict(),
]);
type OAuthChallenge = Extract<
  z.infer<typeof OAuthOutcomeSchema>,
  { kind: "authorization_required" }
>;

function parseOAuthOutcome(value: unknown): z.infer<typeof OAuthOutcomeSchema> {
  const parsed = OAuthOutcomeSchema.safeParse(value);
  // The parse error would echo the recorded result, so it is not attached.
  if (!parsed.success) {
    throw new ToolExecutionError("Invalid recorded OAuth tool outcome");
  }
  return parsed.data;
}

/**
 * Thrown inside a durable Tool activity when OE asks for consent, so the
 * activity records the challenge instead of pausing in the middle of itself.
 */
class OAuthAuthorizationRequired extends Error {
  constructor(
    readonly elicitation: ElicitationInfo,
    readonly step: number,
  ) {
    super("OAuth authorization is required");
  }
}

function childOperationPath(
  path: OperationPath,
  name: string,
  ordinal: number,
): OperationPath {
  return create(OperationPathSchema, {
    segments: [
      ...path.segments,
      create(OperationPathSegmentSchema, { name, ordinal: BigInt(ordinal) }),
    ],
  });
}

function decodeToolActivityResult(
  value: unknown,
  rawOnInterrupt: boolean,
): unknown {
  const isInterrupt =
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    Object.keys(value).length === 1 &&
    (value as Record<string, unknown>)[CALL_INTERRUPTED_ARTIFACT_KEY] === true;
  if (!isInterrupt) return value;
  return rawOnInterrupt ? CALL_INTERRUPTED : { interrupted: true };
}

// =============================================================================
// OperationalStepAllocator
// =============================================================================

/**
 * Process-local operational step_number mint for one agent sandbox execution.
 *
 * Shared by SecureToolWrapper and SecureLLMProxy so parallel tools and LLM
 * calls cannot collide under a single agent sandbox. Not a multi-OE authority.
 * Node's single-threaded event loop makes a plain counter
 * safe across concurrent async tasks as long as minting stays synchronous
 * before the first await.
 */
export interface OperationalStepSource {
  next(): number;
  observeAtLeast(n: number): void;
  current(): number;
}

export class OperationalStepAllocator implements OperationalStepSource {
  private n = 0;

  next(): number {
    this.n += 1;
    return this.n;
  }

  observeAtLeast(n: number): void {
    if (n <= 0) return;
    if (n > this.n) this.n = n;
  }

  current(): number {
    return this.n;
  }
}

// =============================================================================
// SecureToolWrapper
// =============================================================================

/**
 * Optional args for {@link SecureToolWrapper.executeTool}, grouped into an
 * object rather than positional parameters so future additions cannot silently
 * shift values with overlapping types into the wrong slot.
 */
export interface ExecuteToolOptions {
  metadata?: Record<string, unknown> | undefined;
  provider?: string | null | undefined;
  scopes?: readonly string[] | undefined;
  toolCallId?: string | undefined;
  /**
   * The tool call this call performs an operation for, when the call is not
   * itself a tool the model requested. In a durable workflow the operation
   * runs alongside other activities, at a position derived from that tool call.
   * Unlike `toolCallId`, it does not join the result to a session message.
   */
  owningToolCallId?: string | undefined;
  /**
   * When true, an OE `interrupted` status resolves to the raw `CALL_INTERRUPTED`
   * sentinel instead of `{ interrupted: true }`. Only the LangGraph tool-wrapping
   * path (`createSecureToolFunction`) requests this — it coerces the sentinel
   * into a safe shape immediately, never returning it to the caller.
   */
  rawOnInterrupt?: boolean | undefined;
  /** The tool's `redact_fields` policy, applied to the debug argument dump. */
  redactFields?: readonly string[] | undefined;
  /** Whether OE should return the approved call to this agent sandbox. */
  isLocal?: boolean | undefined;
  /** Invoke the registered tool on the current framework stack. */
  localExecutor?: (() => unknown | Promise<unknown>) | undefined;
  /** Identify framework-owned native control-flow errors. */
  isFrameworkControlFlow?: ((error: unknown) => boolean) | undefined;
  /**
   * Declares the tool body honors the per-call stop signal (available to the
   * body via `getCallAbortSignal()`). Opt-in tools answer a per-call Stop
   * with `interrupted` and stop at their next signal checkpoint; tools
   * without it answer `not_cancellable` and run out — Node has no preemptive
   * cancel, so claiming stoppability the body never honors would report
   * Stopped while side effects continue.
   */
  supportsCallInterrupt?: boolean | undefined;
  /**
   * What a retry does when the runner was lost while this tool was in flight
   * in a durable workflow: `"rerun"` runs it again, `"fail"` refuses the
   * retry. Unset uses OE's default.
   */
  onUnknownOutcome?: OnUnknownOutcome | undefined;
}

export class SecureToolWrapper {
  readonly oeUrl: string;
  readonly executionId: string;
  readonly customHeaders: Record<string, string>;
  /**
   * Validated replica-specific OE owner base URL, or null. Forwarded
   * to `reportOeResult` for the in-process (local-callback) tool-result path so
   * settlement prefers the owning OE replica.
   */
  readonly oeOwnerUrl: string | null;
  private ownerUrlFailed = false;
  /** Shared with SecureLLMProxy for this execution (single-agent-sandbox assumption). */
  readonly operationalSteps: OperationalStepSource;
  durableMemory: DurableMemoryState | null = null;
  /**
   * Per-execution drain registry, enabling the per-call abort (POST
   * /interrupt/call) for tools this wrapper runs locally; null leaves local
   * calls unaddressable, as before.
   */
  private readonly drainRegistry: DrainRegistry | null;
  private platformFailure: ToolPlatformError | null = null;

  constructor(
    oeUrl: string,
    executionId: string,
    customHeaders?: Record<string, string>,
    oeOwnerUrl?: string | null,
    drainRegistry?: DrainRegistry | null,
  ) {
    this.oeUrl = oeUrl.replace(/\/$/, "");
    this.executionId = executionId;
    this.customHeaders = customHeaders ?? {};
    this.oeOwnerUrl = oeOwnerUrl ?? null;
    this.drainRegistry = drainRegistry ?? null;
    this.operationalSteps = new OperationalStepAllocator();
  }

  private currentOeOwnerUrl(): string | null {
    if (this.ownerUrlFailed) return null;
    if (getCurrentExecutionId() === this.executionId) {
      return getCurrentOeOwnerUrl();
    }
    return this.oeOwnerUrl;
  }

  private reportOeOwnerFailure(): void {
    this.ownerUrlFailed = true;
    if (getCurrentExecutionId() === this.executionId) {
      reportOeOwnerUrlFailure();
    }
  }

  /** Current operational-step watermark for compatibility readers. */
  get stepCounter(): number {
    return this.operationalSteps.current();
  }

  /** Allocate the next operational step_number for this execution. */
  nextOperationalStep(): number {
    return this.operationalSteps.next();
  }

  /** Raise the allocator watermark (e.g. from OE latest_step_number). */
  observeOperationalStep(n: number): void {
    this.operationalSteps.observeAtLeast(n);
  }

  async close(): Promise<void> {
    // no-op — available for future cleanup
  }

  /**
   * Throw the first platform failure a tool call in this execution hit.
   *
   * Frameworks such as LangGraph.js turn any error a tool throws into a
   * message for the model, so the error type alone cannot end the turn. The
   * framework adapter calls this before the next model call and before
   * committing a durable step.
   */
  throwIfPlatformFailed(): void {
    if (this.platformFailure !== null) throw this.platformFailure;
  }

  /**
   * Fail the rest of this execution's turn with `error`, as a platform
   * failure inside a tool call does. The first recorded failure is kept.
   *
   * For tool-boundary code outside {@link executeTool}, such as a framework
   * adapter's per-call checkpoint, whose failures the framework would
   * otherwise hand to the model as an ordinary tool error.
   */
  recordPlatformFailure(error: ToolPlatformError): void {
    this.platformFailure ??= error;
  }

  /**
   * Execute a tool call through OE.
   *
   * Flow:
   *   1. POST /tool/execute — OE approves or denies
   *   2. OE returns a final outcome or routes the call back in process
   *   3. Wrapper logs the outcome and converts suspend payloads back into framework interrupts
   */
  async executeTool(
    toolName: string,
    args: Record<string, unknown>,
    options: ExecuteToolOptions = {},
  ): Promise<unknown> {
    // The turn has already failed; no further tool side effects.
    this.throwIfPlatformFailed();
    const step = this.nextOperationalStep();
    // The tool's redact_fields policy must reach the debug argument dump —
    // it ships to the centralized log sink even at debug level.
    logToolRequest(toolName, args, step, "TOOL", options.redactFields ?? []);

    try {
      if (currentAttemptContext() === null) {
        return await this.executeToolNative(toolName, args, step, options);
      }
      return await this.executeToolDurably(toolName, args, step, options);
    } catch (error) {
      if (error instanceof ToolPlatformError) this.recordPlatformFailure(error);
      throw error;
    }
  }

  /**
   * Run one tool call as durable activities.
   *
   * An ordinary tool is one activity. An OAuth tool (one with a provider)
   * records a typed outcome: when OE asks for consent, the activity records
   * the challenge, a separate `oauth.authorization` activity waits for the
   * answer, and the call runs again under a child position derived from the
   * call's own. A second challenge after the answer fails the call. The
   * consent answer only wakes the call: it never becomes the tool's result or
   * Memory content.
   */
  private async executeToolDurably(
    toolName: string,
    args: Record<string, unknown>,
    step: number,
    options: ExecuteToolOptions,
  ): Promise<unknown> {
    const { toolCallId, rawOnInterrupt = false } = options;
    const oauth = Boolean(options.provider);
    // A recorded tool replays without running its body, so an operation inside
    // the body would never be observed again and OE would refuse the replay.
    // It stays exclusive, which rejects it while the enclosing tool is running.
    const owningToolCallId =
      durableToolBody.getStore() === true
        ? undefined
        : options.owningToolCallId;
    const durableMemory = this.durableMemory;
    const activityKey = toolCallId ? toolActivityKey(toolCallId) : undefined;
    // A tool its model requested may run in another LangGraph Send task; it
    // still takes the position the model preallocated for its call id.
    const position = owningToolCallId
      ? allocateToolEffectPosition(owningToolCallId)
      : allocateActivityPosition(activityKey);
    let { operationPath, activityOrdinal } = position;
    let phaseStep = step;
    for (const continuation of [false, true]) {
      const currentStep = phaseStep;
      let result: unknown;
      try {
        result = await runSerialActivity({
          client: new WorkflowClient(this.oeUrl),
          kind: ActivityKind.TOOL,
          name: toolName,
          activityOrdinal,
          operationPath,
          semanticInput: buildToolActivityInput(args, options),
          execute: (context) =>
            durableToolBody.run(true, () =>
              this.executeToolActivity(
                toolName,
                args,
                currentStep,
                options,
                context.activityId,
                continuation,
              ),
            ),
          onActivityResolved:
            durableMemory === null
              ? undefined
              : (client, context, value) => {
                  let toolResult = value;
                  if (oauth) {
                    const recorded = parseOAuthOutcome(value);
                    if (recorded.kind === "authorization_required") {
                      // A challenge adds nothing to the conversation.
                      return durableMemory.acknowledge(
                        client as WorkflowClient,
                        context,
                      );
                    }
                    toolResult = recorded.result;
                  }
                  return durableMemory.synchronizeTool(
                    client as WorkflowClient,
                    context,
                    toolResult,
                    getCurrentUserId(),
                    toolCallId,
                    toolName,
                  );
                },
          exclusive: activityKey === undefined && !owningToolCallId,
          onUnknownOutcome: options.onUnknownOutcome,
        });
      } catch (error) {
        if (error instanceof DurableActivityDeniedError) {
          if (error.cause instanceof PolicyDeniedException) throw error.cause;
          throw new PolicyDeniedException(error.message, null, {
            cause: error,
          });
        }
        if (error instanceof ReplayedActivityFailedError) {
          throw decodeToolFailure(error.message, error);
        }
        if (error instanceof DurableToolActivityFailedError) {
          throw decodeToolFailure(error.message, error);
        }
        if (error instanceof WorkflowClientError) {
          // OE's workflow API failed around the call, possibly after the tool
          // ran, e.g. while recording its outcome.
          throw new ToolPlatformError(error.message, { cause: error });
        }
        throw error;
      }
      if (!oauth) return decodeToolActivityResult(result, rawOnInterrupt);
      const recorded = parseOAuthOutcome(result);
      if (recorded.kind === "result") {
        return decodeToolActivityResult(recorded.result, rawOnInterrupt);
      }
      if (continuation) throw new ToolExecutionError(OAUTH_STILL_REQUIRED);
      this.observeOperationalStep(recorded.step);
      await this.awaitOAuthAuthorization(
        recorded,
        operationPath,
        activityOrdinal,
        options.isFrameworkControlFlow,
      );
      // The resource phase takes a child of the call's own position. A shared
      // next ordinal would let sibling calls that pass consent in another
      // order on a later attempt swap their recorded results.
      operationPath = childOperationPath(
        operationPath,
        "oauth:resource",
        activityOrdinal,
      );
      activityOrdinal = 1;
      phaseStep = this.nextOperationalStep();
    }
    throw new ToolExecutionError(OAUTH_STILL_REQUIRED);
  }

  /**
   * Wait for the answer to one recorded consent challenge.
   *
   * The wait is its own `oauth.authorization` activity under the call's
   * position. It pauses the graph through the framework's suspend handler;
   * the session settles it with OE, which owns the answer. Once this attempt
   * has settled the wait, the call continues without pausing again. A wait OE
   * already answered in an earlier attempt still pauses once per attempt, so
   * the session reproduces the same suspension frontier before continuing.
   */
  private async awaitOAuthAuthorization(
    challenge: OAuthChallenge,
    toolPath: OperationPath,
    activityOrdinal: number,
    isFrameworkControlFlow: ((error: unknown) => boolean) | undefined,
  ): Promise<void> {
    const interrupt = getSuspendHandler();
    if (interrupt == null) {
      throw new ToolExecutionError(
        "No suspend handler registered for OAuth authorization",
      );
    }
    const value = {
      suspend_reason: "authorization_required",
      suspend_context: challenge.elicitation,
      oauth_authorization_wait: challenge.activity_id,
    };
    const attempt = currentAttemptContext();
    if (attempt === null) {
      throw new ToolPlatformError(
        "OAuth authorization requires a durable attempt",
      );
    }
    const command = buildActivityCommand({
      attempt,
      kind: ActivityKind.TOOL,
      name: OAUTH_AUTHORIZATION_ACTIVITY_NAME,
      activityOrdinal: 1,
      operationPath: childOperationPath(
        toolPath,
        "oauth:authorization",
        activityOrdinal,
      ),
      semanticInput: { value },
      // Asking for consent has no outside effect, so a replacement attempt
      // may pause on it again when the runner was lost before the wait was
      // recorded. Without this, OE settles the wait as an unknown failure.
      onUnknownOutcome: "rerun",
    });
    const position = command.position;
    if (position === undefined) {
      throw new ToolPlatformError("OAuth authorization requires a position");
    }
    const client = new WorkflowClient(this.oeUrl);
    let started;
    try {
      started = await client.startActivity(command);
    } catch (error) {
      if (error instanceof WorkflowClientError) {
        throw new ToolPlatformError(error.message, { cause: error });
      }
      throw error;
    }
    recordObservedActivity(position);
    if (
      started instanceof ActivityReplay &&
      started.outcome.outcomeKind !== ActivityOutcomeKind.SUSPENDED
    ) {
      // Throws for a wait OE recorded as failed or denied.
      unwrapActivityOutcome(started.outcome);
      const outcome = started.outcome;
      try {
        await this.durableMemory?.acknowledge(
          client,
          create(ActivityContextSchema, {
            workflowIdentity: outcome.workflowIdentity,
            activityId: outcome.activityId,
            attemptId: outcome.attemptId,
            fencingToken: outcome.fencingToken,
          }),
        );
      } catch (error) {
        if (error instanceof WorkflowClientError) {
          throw new ToolPlatformError(error.message, { cause: error });
        }
        throw error;
      }
      if (interruptedActivityAnswered(position)) return;
    }
    try {
      interrupt(value);
    } catch (control) {
      if (isFrameworkControlFlow?.(control) === true) {
        recordInterruptedActivity(command, control);
      }
      throw control;
    }
    // A suspend handler that returns, as outside a framework pause, only
    // wakes the call: the credential gate is still asked again.
  }

  private async executeToolActivity(
    toolName: string,
    args: Record<string, unknown>,
    step: number,
    options: ExecuteToolOptions,
    activityId: string,
    oauthContinuation: boolean,
  ): Promise<unknown> {
    try {
      if (
        isLocalTool(options) &&
        options.localExecutor !== undefined &&
        activityRequiresReconstruction(activityId)
      ) {
        // OE already resolved this exact admitted activity. Re-enter its
        // captured callback so LangGraph can reconstruct interrupt(). The
        // isolated suspend scope keeps a legacy app.suspend() marker from
        // leaking past this callback, and the durable rejection below still
        // sees it after the recorded answer is resumed.
        const localExecutor = options.localExecutor;
        let suspendMarker: Record<string, unknown> | null = null;
        const reconstructed = await runWithSuspendRequestContext(async () => {
          const value = await localExecutor();
          suspendMarker = getRequestedSuspend();
          return value;
        });
        if (suspendMarker !== null) {
          throw new ToolPlatformError(
            "durable Tool activities support terminal outcomes only; " +
              "the framework adapter must own suspension and resume",
          );
        }
        return encodeToolActivityResult(reconstructed);
      }
      const result = await this.executeToolNative(
        toolName,
        args,
        step,
        { ...options, rawOnInterrupt: true },
        "reject",
      );
      const encoded = encodeToolActivityResult(result);
      return options.provider ? { kind: "result", result: encoded } : encoded;
    } catch (error) {
      if (error instanceof OAuthAuthorizationRequired) {
        if (oauthContinuation) {
          throw new DurableToolActivityFailedError(
            encodeToolFailure(new ToolExecutionError(OAUTH_STILL_REQUIRED)),
            { cause: error },
          );
        }
        return {
          kind: "authorization_required",
          elicitation: error.elicitation,
          activity_id: activityId,
          step: error.step,
        };
      }
      if (error instanceof PolicyDeniedException) {
        throw new DurableActivityDeniedError(error.reason, { cause: error });
      }
      if (options.isFrameworkControlFlow?.(error) === true) {
        throw new DurableActivityInterrupted(error);
      }
      throw new DurableToolActivityFailedError(encodeToolFailure(error), {
        cause: error,
      });
    }
  }

  /**
   * Asks OE to approve one native tool call, mapping transport and contract
   * failures to ToolPlatformError.
   */
  private async requestNativeApproval(
    toolName: string,
    args: Record<string, unknown>,
    step: number,
    options: ExecuteToolOptions,
    isLocal: boolean,
  ): Promise<ToolExecuteResponse> {
    try {
      return await requestOeApprovalRetryable({
        oeUrl: this.oeUrl,
        executionId: this.executionId,
        toolName,
        arguments: args,
        step,
        isLocal,
        redactFields: options.redactFields,
        provider: options.provider,
        scopes: options.scopes,
        toolCallId: options.toolCallId,
        metadata: options.metadata,
        customHeaders: this.customHeaders,
      });
    } catch (error) {
      if (error instanceof OEUnreachableError) {
        throw new ToolPlatformError(error.reason, { cause: error });
      }
      // OE answers only after running a remote tool, so a reply that breaks
      // the contract may follow a tool that already ran.
      if (error instanceof ZodError) {
        throw new ToolPlatformError(
          "OE tool response does not match its contract",
          { cause: error },
        );
      }
      throw error;
    }
  }

  private async executeToolNative(
    toolName: string,
    args: Record<string, unknown>,
    step: number,
    options: ExecuteToolOptions,
    interruptMode: "framework" | "reject" = "framework",
  ): Promise<unknown> {
    const {
      metadata,
      provider,
      scopes,
      toolCallId,
      rawOnInterrupt = false,
      isLocal = true,
      localExecutor,
      isFrameworkControlFlow,
    } = options;
    const effectiveIsLocal = isLocalTool({
      isLocal,
      provider,
      scopes,
    });
    const effectiveLocalExecutor = effectiveIsLocal ? localExecutor : undefined;

    let response = await this.requestNativeApproval(
      toolName,
      args,
      step,
      options,
      effectiveIsLocal,
    );
    if (response.elicitation) {
      if (interruptMode === "reject") {
        if (!provider) {
          throw new ToolPlatformError(
            "durable Tool activities support terminal outcomes only; " +
              "the framework adapter must own authorization interrupts",
          );
        }
        // A durable activity records the challenge; its caller waits.
        throw new OAuthAuthorizationRequired(
          response.elicitation,
          Math.max(step, response.latest_step_number ?? step),
        );
      }
      const interrupt = getSuspendHandler();
      if (interrupt == null) {
        throw new Error(
          "No suspend handler registered. Ensure the framework SDK calls registerSuspendHandler() before run().",
        );
      }
      // OE strips the envelope of a bare reason/context payload, the legacy
      // tool-review shape. The kind keeps the interrupt ID public, so the
      // application answers this wait by ID and the answer cannot also
      // satisfy a later wait in the same node.
      interrupt({
        kind: "oauth_authorization",
        suspend_reason: "authorization_required",
        suspend_context: {
          authorization_url: response.elicitation.authorization_url,
          elicitation_id: response.elicitation.elicitation_id,
          message: response.elicitation.message,
          created: response.elicitation.created,
        },
      });
      // On a native resume interrupt() returns the Continue answer instead of
      // pausing. The answer only wakes the call: the token gate is asked again
      // at a fresh step, and a second challenge fails rather than running the
      // tool without a credential.
      this.observeOperationalStep(
        Math.max(step, response.latest_step_number ?? step),
      );
      response = await this.requestNativeApproval(
        toolName,
        args,
        this.nextOperationalStep(),
        options,
        effectiveIsLocal,
      );
      if (response.elicitation) {
        throw new ToolExecutionError(OAUTH_STILL_REQUIRED);
      }
    }

    if (!response.proceed) {
      const reason = response.reason ?? "Policy denied";
      // A transient platform failure, such as the credential broker being
      // unavailable, not a policy decision. OE has recorded the step as
      // failed, so it is not retried here.
      if (response.retryable) throw new ToolPlatformError(reason);
      if (!Object.hasOwn(TERMINAL_EXECUTION_REASONS, reason)) {
        logPolicyBlocked(toolName, step, reason);
      }
      raiseForOeRejection(reason, response.guardrail_meta ?? null);
    }

    if (response.latest_step_number != null) {
      this.observeOperationalStep(response.latest_step_number);
    }

    if (response.from_cache) {
      logCachedResult(toolName, step);
    }

    if (response.route_to === "callback") {
      if (!effectiveIsLocal) {
        throw new ToolPlatformError(
          "OE returned a local callback route for a tool declared as remote",
        );
      }
      if (effectiveLocalExecutor == null) {
        // Registered-tool adapters always install this executor. Merely
        // running in AER is not enough for a low-level caller: the wrapper
        // still needs the original framework tool object to invoke.
        throw new ToolPlatformError(
          "Local callback route is missing its registered tool executor",
        );
      }
      const startedAt = performance.now();
      // Register the call with the drain registry so POST /interrupt/call can
      // address it. A controller exists only for tools that declared
      // call-interrupt support: Node has no preemptive cancel, so the abort
      // stops the wait, fires the signal the opted-in body honors, and lets
      // the graph continue. A tool without the declaration answers
      // not_cancellable and its outcome flows honestly.
      const registry = this.drainRegistry;
      const supportsCallInterrupt = options.supportsCallInterrupt === true;
      let callController: AbortController | undefined;
      let preAborted = false;
      if (registry != null) {
        callController = supportsCallInterrupt
          ? new AbortController()
          : undefined;
        try {
          preAborted = registry.beginWork(
            this.executionId,
            callController,
            step,
          );
        } catch {
          // A whole-run drain latched between the OE approval and this
          // dispatch: the run is terminal, so the tool must not start.
          throw drainAbortError();
        }
      }
      let localResult: unknown;
      let suspendMarker: Record<string, unknown> | null = null;
      try {
        await runWithSuspendRequestContext(async () => {
          if (preAborted) {
            // The Stop landed in the OE-approval → in-graph-dispatch handoff:
            // skip the body and settle interrupted.
            throw callAbortError();
          }
          localResult = await runWithCustomerOrigin(() => {
            const controller = callController;
            if (controller === undefined) {
              return Promise.resolve().then(() => effectiveLocalExecutor());
            }
            // The body must be scheduled inside the signal's scope:
            // AsyncLocalStorage context is captured when the promise chain is
            // created, so a chain built outside would run signal-blind.
            return runWithCallAbortSignal(controller.signal, () =>
              raceWithCallAbort(
                Promise.resolve().then(() => effectiveLocalExecutor()),
                controller.signal,
              ),
            );
          });
          suspendMarker = getRequestedSuspend();
        });
      } catch (error) {
        // Snapshot the stop decision before the settlement awaits below: a
        // Stop landing mid-report must not repaint an already-classified
        // genuine error (or a drain abort) as a stopped call.
        const stoppedByCallInterrupt =
          preAborted ||
          (callController !== undefined &&
            callController.signal.reason === CALL_INTERRUPT_REASON);
        // Close interruptibility ahead of the report: a Stop landing
        // mid-report reads already_settled, not a stop the durable record
        // will contradict. No await runs between the snapshot and this claim,
        // so no abort can slip between them.
        registry?.claimSettlement(this.executionId, step);
        const interrupted =
          isFrameworkControlFlow?.(error) === true ||
          (error instanceof Error && error.name === "AbortError");
        const propagatedError = interrupted
          ? error
          : redactThrownToolError(error, requestNamedCredentialValues());
        const durationMs = performance.now() - startedAt;
        const status = interrupted ? "interrupted" : "error";
        const classified =
          status === "error"
            ? await classifyToolAPIError(
                propagatedError,
                undefined,
                requestCredentialValues(),
              )
            : undefined;
        const errorText = classified
          ? classified.message
          : propagatedError instanceof Error
            ? `${propagatedError.name}: ${propagatedError.message}`
            : String(propagatedError);
        logToolResult(toolName, step, status, null, errorText, durationMs);
        try {
          await reportOeResult({
            oeUrl: this.oeUrl,
            ownerUrl: this.currentOeOwnerUrl(),
            onOwnerFailure: () => this.reportOeOwnerFailure(),
            executionId: this.executionId,
            toolName,
            step,
            toolCallId,
            status,
            result: null,
            error: errorText,
            durationMs,
            metadata,
            toolApiError: classified?.toolApiError,
          });
        } catch (settlementError) {
          // OE never recorded the tool's failure, so the turn must end rather
          // than let the model call the tool again.
          throw new ToolPlatformError(
            "In-process tool result settlement failed",
            {
              cause: new AggregateError(
                [propagatedError, settlementError],
                "In-process tool result settlement failed",
                { cause: settlementError },
              ),
            },
          );
        }
        if (stoppedByCallInterrupt) {
          // This call was deliberately stopped: the graph continues with the
          // stopped-call result instead of unwinding.
          return rawOnInterrupt ? CALL_INTERRUPTED : { interrupted: true };
        }
        throw propagatedError;
      } finally {
        if (registry != null) {
          registry.endWork(this.executionId, callController, step);
        }
      }
      const durationMs = performance.now() - startedAt;
      if (suspendMarker !== null && interruptMode === "reject") {
        const error = new ToolPlatformError(
          "durable Tool activities support terminal outcomes only; " +
            "the framework adapter must own suspension and resume",
        );
        logToolResult(toolName, step, "error", null, error.message, durationMs);
        await reportOeResult({
          oeUrl: this.oeUrl,
          ownerUrl: this.currentOeOwnerUrl(),
          onOwnerFailure: () => this.reportOeOwnerFailure(),
          executionId: this.executionId,
          toolName,
          step,
          toolCallId,
          status: "error",
          result: null,
          error: error.message,
          durationMs,
          metadata,
        });
        throw error;
      }
      const status = suspendMarker === null ? "success" : "suspend";
      const reportedResult =
        suspendMarker === null ? localResult : JSON.stringify(suspendMarker);
      logToolResult(toolName, step, status, reportedResult, null, durationMs);
      await reportOeResult({
        oeUrl: this.oeUrl,
        ownerUrl: this.currentOeOwnerUrl(),
        onOwnerFailure: () => this.reportOeOwnerFailure(),
        executionId: this.executionId,
        toolName,
        step,
        toolCallId,
        status,
        result: reportedResult,
        error: null,
        durationMs,
        metadata,
      });
      if (suspendMarker !== null) {
        // suspendPayloadToJson records this out of band, so relayed tool output
        // cannot forge a wait.
        return this.handleSuspend(reportedResult);
      }
      return localResult;
    }
    if (response.route_to != null) {
      throw new ToolPlatformError(
        `Unexpected OE tool route: ${response.route_to}`,
      );
    }

    const status = response.status ?? "error";
    const result = response.result;
    const error = response.error;
    const durationMs = response.duration_ms ?? 0;

    logToolResult(toolName, step, status, result, error ?? null, durationMs);

    if (status === "interrupted") {
      // Only the LangGraph tool-wrapping path requests the raw sentinel and
      // coerces it immediately; every other caller keeps the plain dict.
      return rawOnInterrupt ? CALL_INTERRUPTED : { interrupted: true };
    }
    if (status === "error") {
      // OE marks only its own failures retryable, before dispatching the
      // tool; this is the reply left after the retries ran out.
      if (response.retryable) {
        throw new ToolPlatformError(error ?? "OE could not dispatch the tool");
      }
      if (response.tool_api_error) {
        throw new ExternalAPICallError(
          error ?? "Unknown error",
          response.tool_api_error,
        );
      }
      throw new ToolExecutionError(error ?? "Unknown error");
    }
    // Suspend is honored only from the OE-confirmed status channel, whose
    // provenance is the tool author's suspendPayloadToJson call — never from
    // sniffing result content, which a relayed untrusted payload controls.
    // A successful result is returned verbatim.
    if (status === "suspend") {
      if (interruptMode === "reject") {
        throw new ToolPlatformError(
          "durable Tool activities support terminal outcomes only; " +
            "the framework adapter must own suspension and resume",
        );
      }
      return this.handleSuspend(result);
    }
    if (status !== "success") {
      throw new ToolPlatformError(`Unexpected OE tool status: ${status}`);
    }

    return result;
  }

  /** Fire the framework HITL interrupt for an OE-confirmed suspend. */
  private handleSuspend(result: unknown): unknown {
    let parsed = result;
    if (typeof result === "string") {
      try {
        parsed = JSON.parse(result);
      } catch {
        /* not JSON, keep as-is */
      }
    }
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed)
    ) {
      throw new ToolPlatformError(
        "OE reported suspend but the result is not a suspend payload",
      );
    }
    const interrupt = getSuspendHandler();
    if (interrupt == null) {
      throw new Error(
        "No suspend handler registered. Ensure the framework SDK calls registerSuspendHandler() before run().",
      );
    }
    const validated = SuspendPayloadSchema.safeParse(parsed);
    if (!validated.success) {
      throw new ToolPlatformError(
        "OE reported suspend but the result is not a suspend payload",
        { cause: validated.error },
      );
    }
    const payload = validated.data;
    const humanDecision = interrupt(payload as Record<string, unknown>);
    if (
      typeof humanDecision !== "object" ||
      humanDecision === null ||
      Array.isArray(humanDecision)
    ) {
      throw new TypeError(
        `Expected object from HITL interrupt, got ${typeof humanDecision}`,
      );
    }
    return JSON.stringify(humanDecision);
  }
}

// =============================================================================
// content_and_artifact coercion
// =============================================================================

export type ToolResponseFormat = "content" | "content_and_artifact";

function isTwoElementArray(value: unknown): value is [unknown, unknown] {
  return Array.isArray(value) && value.length === 2;
}

/**
 * Shapes a tool result for LangChain's content_and_artifact wire format.
 * `toolDeclaredFormat` (the tool's own original format, independent of the
 * forced wire-level `responseFormat`) decides whether a real result gets
 * shape-matched into (content, artifact) — otherwise it's never split.
 */
function coerceContentAndArtifact(
  result: unknown,
  responseFormat: ToolResponseFormat,
  toolDeclaredFormat: ToolResponseFormat = "content",
): unknown {
  if (result === CALL_INTERRUPTED) {
    if (responseFormat === "content_and_artifact") {
      return [
        INTERRUPTED_CALL_CONTENT,
        { [CALL_INTERRUPTED_ARTIFACT_KEY]: true },
      ];
    }
    return { interrupted: true };
  }
  if (responseFormat !== "content_and_artifact") return result;
  if (
    toolDeclaredFormat === "content_and_artifact" &&
    isTwoElementArray(result)
  ) {
    const [content, artifact] = result;
    // Only the interrupted branch above may set this key — a tool's own
    // artifact must never be able to forge it.
    if (
      typeof artifact === "object" &&
      artifact !== null &&
      CALL_INTERRUPTED_ARTIFACT_KEY in artifact
    ) {
      const stripped = { ...(artifact as Record<string, unknown>) };
      delete stripped[CALL_INTERRUPTED_ARTIFACT_KEY];
      return [content, stripped];
    }
    return result;
  }
  return [result, null];
}

// =============================================================================
// Context-Aware Tool Wrapper
// =============================================================================

/**
 * The subset of the LangChain JS run config a wrapped tool reads. When a tool
 * is invoked with a ToolCall, ToolNode populates `toolCall` (whose `id` is the
 * stable tool-call id) and mirrors the id onto `configurable.tool_call_id`.
 */
export interface SecureToolRunConfig {
  toolCall?: { id?: unknown };
  configurable?: Record<string, unknown>;
}

/**
 * Optional args for {@link createSecureToolFunction}, grouped into an object
 * for the same reason as {@link ExecuteToolOptions}.
 */
export interface CreateSecureToolFunctionOptions {
  metadata?: Record<string, unknown> | undefined;
  provider?: string | null | undefined;
  scopes?: readonly string[] | undefined;
  /** The wire format the caller's StructuredTool is built with. See {@link coerceContentAndArtifact}. */
  responseFormat?: ToolResponseFormat | undefined;
  /**
   * The tool author's own original format, used only to decide whether a
   * normal result gets shape-matched into a tuple. Defaults to `responseFormat`.
   */
  toolDeclaredFormat?: ToolResponseFormat | undefined;
  /** The tool's `redact_fields` policy, forwarded to the wrapper's debug argument dump. */
  redactFields?: readonly string[] | undefined;
  /** Whether to execute the approved tool on the current agent sandbox stack. */
  isLocal?: boolean | undefined;
  /** Identify framework-owned native control-flow errors. */
  isFrameworkControlFlow?: ((error: unknown) => boolean) | undefined;
  /**
   * Declares the tool body honors the per-call stop signal. See
   * {@link ExecuteToolOptions.supportsCallInterrupt}.
   */
  supportsCallInterrupt?: boolean | undefined;
  /**
   * The tool's declared retry policy for an unknown outcome. See
   * {@link ExecuteToolOptions.onUnknownOutcome}.
   */
  onUnknownOutcome?: OnUnknownOutcome | undefined;
}

/**
 * Create a wrapped tool function that routes through SecureToolWrapper.
 *
 * The wrapper is looked up from AsyncLocalStorage context at call time,
 * so the tool can be built before execution context exists.
 *
 * The registered tool must expose an `invoke` method for both approved local
 * execution and the direct-execution debugging path. Direct execution is
 * UNSAFE and only for debugging.
 */
export function createSecureToolFunction(
  originalTool: unknown,
  toolName: string,
  allowDirect = false,
  options: CreateSecureToolFunctionOptions = {},
): (
  kwargs?: Record<string, unknown>,
  config?: SecureToolRunConfig,
) => Promise<unknown> {
  const {
    metadata,
    provider,
    scopes,
    responseFormat = "content",
    toolDeclaredFormat,
    redactFields,
    isLocal = true,
    isFrameworkControlFlow,
    supportsCallInterrupt = false,
  } = options;
  const onUnknownOutcome = validateOnUnknownOutcome(options.onUnknownOutcome);
  const effectiveToolFormat = toolDeclaredFormat ?? responseFormat;
  return async (
    kwargs: Record<string, unknown> = {},
    config?: SecureToolRunConfig,
  ) => {
    // When a tool is invoked with a ToolCall, LangChain JS exposes it on
    // config.toolCall (toolCall.id is the stable id) and also mirrors the id
    // onto config.configurable.tool_call_id. Prefer config.toolCall.id — that is
    // the documented shape ToolNode produces — and fall back to configurable.
    // Forward it to OE for the execution-log join key.
    const rawToolCallId =
      config?.toolCall?.id ?? config?.configurable?.tool_call_id;
    const toolCallId =
      typeof rawToolCallId === "string" ? rawToolCallId : undefined;
    const wrapper = getCurrentWrapper() as SecureToolWrapper | null;
    if (wrapper == null) {
      if (!allowDirect) {
        throw new Error(
          `SecureToolWrapper missing for tool ${toolName}; ` +
            "execution not allowed (RUNNER_ALLOW_DIRECT_TOOL_EXECUTION=false)",
        );
      }
      logger.warn(
        `No wrapper for tool ${toolName}, executing directly (UNSAFE)`,
      );
      const tool = originalTool as {
        invoke: (kwargs: Record<string, unknown>) => unknown;
      };
      return coerceContentAndArtifact(
        await tool.invoke(kwargs),
        responseFormat,
        effectiveToolFormat,
      );
    }

    // Capture the registered tool object and this invocation's arguments. OE
    // approves first; invoking this closure afterward keeps execution on the
    // framework's original stack with its live native context.
    const localExecutor = isLocal
      ? () =>
          runWithToolMemoryReadOwnership(() => {
            const tool = originalTool as {
              invoke: (input: Record<string, unknown>) => unknown;
            };
            return tool.invoke(kwargs);
          })
      : undefined;

    try {
      const result = await wrapper.executeTool(toolName, kwargs, {
        metadata,
        provider,
        scopes,
        toolCallId,
        rawOnInterrupt: true,
        redactFields,
        isLocal,
        localExecutor,
        isFrameworkControlFlow,
        // Absent unless declared: a present-but-false key would read as a
        // declared capability to exact-shape consumers.
        ...(supportsCallInterrupt && { supportsCallInterrupt }),
        ...(onUnknownOutcome !== undefined && { onUnknownOutcome }),
      });
      return coerceContentAndArtifact(
        result,
        responseFormat,
        effectiveToolFormat,
      );
    } catch (exc) {
      // Both branches re-throw; the only distinction is that a
      // ToolExecutionError is logged as it propagates to the graph.
      if (exc instanceof ToolExecutionError) {
        logger.info(
          { tool_name: toolName, error: exc.error },
          `Propagating tool execution error to graph for ${toolName}: ${exc.error}`,
        );
      }
      throw exc;
    }
  };
}

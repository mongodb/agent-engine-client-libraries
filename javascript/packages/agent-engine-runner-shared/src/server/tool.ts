/**
 * Tool Executor Pod server — executes tool functions in isolated pods.
 *
 * Responsibilities:
 * - Execute registered tool functions
 * - Invoke LLMs routed from AER via SecureWrappedLLM
 * - Return results to OE
 *
 * Mirrors Python's `ToolServer` in `server/tool.py`.
 */

import { AsyncResource } from "node:async_hooks";
import os from "node:os";
import { once } from "node:events";
import type { ServerResponse } from "node:http";
import type { FastifyInstance } from "fastify";
import { SpanStatusCode, type Span } from "@opentelemetry/api";
import type { JsonValue, LLMStreamChunk } from "@mongodb-js/agent-engine-sdk";
import type { LLMTokenUsage } from "@mongodb-js/agent-engine-sdk";
import { getLogger } from "../logger.js";
import { withMetrics } from "../metrics.js";
import {
  getCurrentExecutionMetadata,
  getRequestedSuspend,
  runWithCustomerOrigin,
  runWithExecutionContext,
} from "../context.js";
import {
  getLLMAdapterFactory,
  getNamedLlm,
  populateLlmRegistryFromEntrypoint,
} from "../hooks.js";
import { checkMcpLock, loadMcpLock, type McpLock } from "../mcp_lock.js";
import {
  isConfiguredMcpSdkToolName,
  makeMcpSdkToolName,
  makeMcpToolCallable,
  MCPConfigError,
  resolveConfiguredMcpToolBinding,
} from "../mcp_tools.js";
import {
  registerConnectorTools,
  withConnectorEnvironment,
  type ConnectorToolRuntime,
} from "../connectors/index.js";
import {
  GuardrailCheckRequestSchema,
  LLMPodInvokeRequestSchema,
  LLMPodInvokeResponseSchema,
  LLMPodStreamEventSchema,
  mergeTokenUsage,
  normalizeLLMPodInvokeResponse,
  ToolPodExecuteRequestSchema,
  type GuardrailCheckRequest,
  type GuardrailCheckResponse,
  type LLMPodInvokeRequest,
  type LLMPodInvokeResponse,
  type LLMPodStreamEvent,
  type ToolPodExecuteRequest,
  type ToolPodExecuteResponse,
  type ToolsListResponse,
} from "../models.js";
import { redactText } from "../error_reporting.js";
import { TimeoutError } from "../timeout.js";
import { fatalWithTermination } from "../launcher.js";
import { evaluateGuardrailCheck } from "../guardrails_evaluator/index.js";
import { evaluateGuardrailCheckTraced } from "./guardrail_span.js";
import {
  runWithInboundTraceContext,
  streamWithInboundTraceContext,
} from "./inbound_trace_span.js";
import {
  TOOL_EXECUTE,
  TOOL_INVOKE_LLM,
  TOOL_INVOKE_LLM_STREAM,
  OpenInferenceSpanKind,
} from "../span_names.js";
import { SecureLLMProxy } from "../secure_llm_proxy.js";
import { closeAllTLSAgents } from "../tls_client.js";
import {
  ExecutionCredential,
  runWithExecutionCredential,
  stripReservedCustomHeaders,
} from "../execution_credential.js";
import {
  executeErrorResponse,
  redactToolErrorText,
  requestCredentialValues,
  requestNamedCredentialValues,
} from "../tool_api_error.js";
import {
  withMetadataEnv,
  withMetadataEnvGen,
  mergeMetadataEnv,
} from "./metadata.js";
import {
  LLM_BACKOFF_MULTIPLIER,
  LLM_INITIAL_BACKOFF,
  LLM_MAX_BACKOFF,
  LLM_MAX_RETRIES,
  formatLlmError,
  isLlmCredentialRejection,
  isRetryableError,
  logToolRequest,
  normalizeToolCallArgs,
  tenantEnvVars,
  toolRedactFields,
} from "../utils.js";
import { BaseServer, type ITenantRuntime, type ServerToolFn } from "./base.js";
import { LLM_CREDENTIAL_REJECTED_ERROR_CODE } from "./chunk_types.js";
import {
  BUILTIN_TOOL_NAMES,
  registerBuiltinTools,
} from "../toolpod_handlers.js";
import { resolveOeUrl } from "./oe_url.js";
import { resolveOwnerUrl } from "./owner_url.js";
import {
  bindRequestExecution,
  runWithRequestExecution,
} from "./request_execution.js";
import { runAsCallerRecordedConversation } from "../tracing/conversation.js";

const logger = getLogger("agent_engine_runner_shared.server.tool");

// Instrumentation scope for the tool pod's boundary spans, matching the Python
// tool pod's `get_tracer("agent-engine-runner-shared.tool")`.
const TOOL_TRACER_NAME = "agent-engine-runner-shared.tool";

/**
 * Record ERROR on a tool-pod boundary span when the handler reported a failure
 * in-band instead of throwing.
 *
 * The real `/execute` and `/invoke_llm` handlers catch tool/LLM failures and
 * return an `error` status rather than rethrowing, and the streaming handler
 * yields an `error` frame. Without this the boundary would finish UNSET and a
 * backend renders it as OK while the caller sees a failure. The HTTP/SSE
 * response contract is unchanged — only the span status is set.
 */
function markBoundaryOutcome(span: Span, status: string | undefined): void {
  if (status === "error") {
    span.setStatus({ code: SpanStatusCode.ERROR });
  }
}

/**
 * Max time to wait for a slow SSE client to drain before aborting the stream.
 * Prevents unbounded buffering and long-lived holds on the credential gate
 * when a peer never reads.
 */
export const SSE_DRAIN_TIMEOUT_MS = 30_000;

/**
 * Pipe SSE `data:` lines to a hijacked Node response with disconnect cancel,
 * backpressure, and no process-crashing unhandled `error` events.
 *
 * Fastify's `reply.hijack()` removes framework lifecycle management; this
 * helper owns the raw socket for the rest of the stream.
 *
 * Disconnect is detected via the *response* `close` event when the peer drops
 * before `end()` — not via `IncomingMessage` `close`, which also fires after a
 * normally-consumed POST body and would abort a valid stream.
 *
 * `lines` may be an AsyncIterable or a factory that receives the pipe's
 * AbortSignal so upstream generation (retries/backoff) can stop promptly.
 *
 * Force-close paths (peer drop, drain timeout, socket error) call
 * `res.destroy()` rather than `res.end()`: end only queues FIN behind data
 * already stuck in the writable buffer, which never drains for a never-reading
 * peer and leaks the socket/FD indefinitely.
 */
export async function pipeSseLinesToResponse(
  res: ServerResponse,
  lines:
    | AsyncIterable<string>
    | ((signal: AbortSignal) => AsyncIterable<string>),
  opts: {
    drainTimeoutMs?: number;
    signal?: AbortSignal;
    // Fired exactly once when the generator has truly finished: synchronously
    // on the graceful path, or whenever the deferred return() settles after a
    // force-close — possibly never for a generator parked on an await that
    // ignores the signal. The drain receiver keys its work release off this:
    // socket teardown must not masquerade as quiescence.
    onGeneratorSettled?: () => void;
  } = {},
): Promise<void> {
  const drainTimeoutMs = opts.drainTimeoutMs ?? SSE_DRAIN_TIMEOUT_MS;
  const ac = new AbortController();
  // `ac` carries the pipe's own lifecycle (peer drop, socket error, drain
  // timeout); an external signal (e.g. an execution drain) combines in so
  // either source unblocks a parked iterator.next() — including when the
  // upstream adapter ignores the signal it was handed.
  const signal = opts.signal
    ? combineAbortSignals(ac.signal, opts.signal)
    : ac.signal;
  let iterator: AsyncIterator<string>;
  try {
    const iterable = typeof lines === "function" ? lines(signal) : lines;
    iterator = iterable[Symbol.asyncIterator]();
  } catch (err) {
    // Nothing ever started, so nothing is pending: settle immediately.
    opts.onGeneratorSettled?.();
    throw err;
  }

  // Bound because a listener runs in the emitter's context, not the caller's.
  // The warning, and whatever the abort triggers in the provider, belong to
  // the caller's execution.
  const onResError = AsyncResource.bind((err: Error): void => {
    logger.warn(`SSE response error: ${err.message}`);
    if (!ac.signal.aborted) ac.abort();
  });
  const onResClose = AsyncResource.bind((): void => {
    // Normal completion also emits `close` after `end()`; only abort when the
    // peer dropped the connection before we finished writing.
    if (!res.writableEnded && !ac.signal.aborted) {
      ac.abort();
    }
  });

  // Without this listener, write/end on a destroyed socket becomes an
  // unhandled stream 'error' and terminates the Node process.
  res.on("error", onResError);
  res.on("close", onResClose);

  // Graceful end only when the iterable finishes without abort/timeout.
  let forceClose = false;

  try {
    while (true) {
      if (signal.aborted || res.destroyed || res.writableEnded) {
        forceClose = true;
        break;
      }

      // Race next() against abort so a hung provider / backoff sleep cannot
      // keep the credential gate locked after the peer is gone.
      const stepped = await nextOrAbort(iterator, signal);
      if (stepped === "aborted") {
        forceClose = true;
        break;
      }
      if (stepped.done) break;

      const line = stepped.value;
      if (signal.aborted || res.destroyed || res.writableEnded) {
        forceClose = true;
        break;
      }
      const ok = res.write(line);
      if (!ok) {
        const drained = await waitForDrainOrAbort(res, signal, drainTimeoutMs);
        if (!drained || signal.aborted || res.destroyed || res.writableEnded) {
          forceClose = true;
          if (!ac.signal.aborted) ac.abort();
          break;
        }
      }
    }
  } catch (err) {
    forceClose = true;
    if (!ac.signal.aborted) {
      logger.warn(
        `SSE stream failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  } finally {
    // Stop aborting on the post-end `close`; keep `error` attached through
    // close/destroy and the following turn so async EPIPE/hangup is still
    // handled.
    res.off("close", onResClose);
    try {
      if (forceClose) {
        // A generator parked at an unresolved await (e.g. an adapter ignoring
        // the abort signal) never settles return(); teardown must not wait on
        // it. Fire-and-forget — and notify settlement only when the generator
        // actually unwinds, so a drain cannot report completed while provider
        // work is still pending; it times out honestly instead.
        Promise.resolve(iterator.return?.())
          .catch(() => {
            /* ignore */
          })
          .finally(() => opts.onGeneratorSettled?.());
      } else {
        await iterator.return?.();
        opts.onGeneratorSettled?.();
      }
    } catch (err) {
      logger.warn(
        `SSE iterator return failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      // A thrown return() means the generator finished with that error.
      opts.onGeneratorSettled?.();
    }
    if (!res.writableEnded && !res.destroyed) {
      try {
        if (forceClose) {
          res.destroy();
        } else {
          res.end();
        }
      } catch (err) {
        logger.warn(
          `SSE response ${forceClose ? "destroy" : "end"} failed: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
    setImmediate(() => {
      res.off("error", onResError);
    });
  }
}

/**
 * Pull the next iterator value, or resolve `"aborted"` if `signal` fires
 * first. Does not cancel the in-flight `next()`; callers should still
 * `return()` the iterator in `finally` to unwind generators.
 */
function nextOrAbort<T>(
  iterator: AsyncIterator<T>,
  signal: AbortSignal,
): Promise<IteratorResult<T> | "aborted"> {
  if (signal.aborted) return Promise.resolve("aborted");
  return new Promise((resolve, reject) => {
    const onAbort = (): void => {
      cleanup();
      resolve("aborted");
    };
    const cleanup = (): void => {
      signal.removeEventListener("abort", onAbort);
    };
    signal.addEventListener("abort", onAbort, { once: true });
    iterator.next().then(
      (result) => {
        cleanup();
        // Abort may have won the race and already resolved; ignore late next.
        if (signal.aborted) return;
        resolve(result);
      },
      (err: unknown) => {
        cleanup();
        if (signal.aborted) return;
        reject(err);
      },
    );
  });
}

/**
 * Abort the returned controller when either source fires. Local
 * `AbortSignal.any` — both signals stay independent of each other otherwise.
 */
function combineAbortSignals(a: AbortSignal, b: AbortSignal): AbortSignal {
  const combined = new AbortController();
  if (a.aborted || b.aborted) {
    combined.abort();
    return combined.signal;
  }
  const abort = (): void => combined.abort();
  a.addEventListener("abort", abort, { once: true });
  b.addEventListener("abort", abort, { once: true });
  return combined.signal;
}

/**
 * Wait until the response drains, the abort signal fires, or the drain
 * timeout elapses. Returns true only when drain won.
 */
function waitForDrainOrAbort(
  res: ServerResponse,
  signal: AbortSignal,
  timeoutMs: number,
): Promise<boolean> {
  if (signal.aborted || res.destroyed || res.writableEnded) {
    return Promise.resolve(false);
  }
  return once(res, "drain", {
    signal: AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]),
  }).then(
    () => true,
    () => false,
  );
}

function isAbortError(err: unknown): boolean {
  return (
    (err instanceof Error && err.name === "AbortError") ||
    (typeof DOMException !== "undefined" &&
      err instanceof DOMException &&
      err.name === "AbortError")
  );
}

/** Abortable sleep used by LLM stream retry backoff. */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("This operation was aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(new DOMException("This operation was aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

// The class lives in its own module so hooks.ts can take the same lock without
// importing a server module. Re-exported here because this module's public
// surface already exposed it, and tests import it from this path.
import { AsyncMutex } from "../async_mutex.js";
export { AsyncMutex };

/**
 * Normalize adapter stream output into an LLMStreamChunk shape.
 *
 * Mirrors Python's `_coerce_stream_chunk`. The framework adapter
 * (`agent-engine-sdk-langgraph-ts`) translates raw LangChain chunks into the
 * camelCase sdk-core `LLMStreamChunk` contract before yielding (see its
 * `chunkToLlmStreamChunk`), so this reads camelCase keys only. Python reads
 * snake_case because it inspects raw LangChain objects directly; the TS
 * adapter pre-translates, so no snake_case ever reaches here. Always emits
 * camelCase.
 */
function coerceStreamChunk(chunk: unknown): LLMStreamChunk {
  if (chunk !== null && typeof chunk === "object" && !Array.isArray(chunk)) {
    const obj = chunk as Record<string, unknown>;

    // Prefer streaming tool-call chunks, then fall back to merged tool calls.
    const rawChunks = (obj["toolCallChunks"] as unknown[] | undefined) ?? [];
    let toolCalls: LLMStreamChunk["toolCalls"] =
      rawChunks.length > 0
        ? rawChunks.flatMap((tc, index) => {
            if (typeof tc !== "object" || tc === null) return [];
            const t = tc as Record<string, unknown>;
            return [
              {
                id: t["id"] as string | undefined,
                name: t["name"] as string | undefined,
                args: normalizeToolCallArgs(t["args"]) ?? undefined,
                type: t["type"] as string | undefined,
                index: (t["index"] as number | undefined) ?? index,
              },
            ];
          })
        : undefined;

    if (!toolCalls) {
      const rawCalls = (obj["toolCalls"] as unknown[] | undefined) ?? [];
      const built = rawCalls.flatMap((tc, index) => {
        if (typeof tc !== "object" || tc === null) return [];
        const t = tc as Record<string, unknown>;
        return [
          {
            id: t["id"] as string | undefined,
            name: t["name"] as string | undefined,
            args:
              normalizeToolCallArgs(t["args"] ?? t["arguments"]) ?? undefined,
            type: t["type"] as string | undefined,
            index: (t["index"] as number | undefined) ?? index,
          },
        ];
      });
      toolCalls = built.length > 0 ? built : undefined;
    }

    return {
      content: typeof obj["content"] === "string" ? obj["content"] : undefined,
      toolCalls,
      usage: obj["usage"] as LLMTokenUsage | undefined,
      id: obj["id"] as string | undefined,
      name: obj["name"] as string | undefined,
      responseMetadata: obj["responseMetadata"] as
        | Record<string, JsonValue>
        | undefined,
      additionalKwargs: obj["additionalKwargs"] as
        | Record<string, JsonValue>
        | undefined,
    };
  }

  return {};
}

function streamChunkHasPayload(streamChunk: LLMStreamChunk): boolean {
  return Boolean(
    streamChunk.content ||
    streamChunk.toolCalls ||
    streamChunk.id !== undefined ||
    streamChunk.name !== undefined ||
    streamChunk.responseMetadata !== undefined ||
    streamChunk.additionalKwargs !== undefined,
  );
}

/** BaseLLM-like interface expected from the registered adapter factory. */
interface AdaptedLLM {
  stream(
    messages: unknown[],
    kwargs?: Record<string, unknown>,
  ): AsyncIterable<unknown>;
}

// A model call's body is its whole conversation, which outgrows Fastify's 1 MiB
// default in a long session. OE limits a durable conversation to 12 MiB, so it
// fits the MongoDB document that stores the call. OE re-encodes the call before
// forwarding it, with its own JSON escaping and fields, so this limit leaves
// headroom for that growth rather than matching OE's limit exactly.
const INVOKE_LLM_BODY_LIMIT_BYTES = 16 * 1024 * 1024;

// Bound on the entrypoint-derived text echoed to the caller. The text comes
// from the agent's own code, which makes it useful, but it is unbounded
// user-authored input on a caller-facing path.
const MAX_ENTRYPOINT_ERROR_TEXT = 512;

/**
 * Stands for "the entrypoint load has not failed" in `llmRegistryLoadError`.
 *
 * A unique symbol rather than `null`: JavaScript permits `throw null`, and a
 * null initializer would make that failure indistinguishable from a successful
 * load, so its bare registration error would be reported instead of the real
 * cause. No user throwable can equal this value.
 */
const NO_RECORDED_LOAD_ERROR = Symbol("noRecordedLlmRegistryLoadError");

/**
 * Error class name, for parity with Python's `type(error).__name__`.
 *
 * `error.name` is inherited as "Error" unless a subclass assigns `this.name`,
 * so an unmarked `class ProviderError extends Error {}` would render as
 * "Error" and lose the specificity the Python implementation reports for the
 * same agent code. Prefer an explicit `this.name` override when one is set,
 * otherwise fall back to the constructor's class name.
 */
function thrownName(error: Error): string {
  const explicit = error.name;
  if (explicit && explicit !== "Error") return explicit;
  return error.constructor?.name || explicit || "Error";
}

/**
 * Render a thrown value for display. JavaScript permits throwing anything, so
 * this must not assume an Error: `null` becomes "null" rather than the
 * misleading "object: null" that `typeof` would produce.
 */
function describeThrown(error: unknown): string {
  if (error instanceof Error) return `${thrownName(error)}: ${error.message}`;
  return String(error);
}

/**
 * Render an entrypoint failure for a caller-facing error, redacted.
 *
 * The cause is the agent's own code failing, which is what makes it worth
 * surfacing at all; but its text can echo a connection string, an API key, or a
 * credential-bearing URL. Two layers, both used for caller-facing text in this
 * package: the shared pattern redactor (URL userinfo, bearer tokens, inline
 * secrets), then exact replacement of the credential values a name marks as
 * secrets (`requestNamedCredentialValues`).
 *
 * Both choices are load-bearing:
 *
 * - Patterns run on the pristine text. Replacing values verbatim first can
 *   destroy the `://` the userinfo patterns anchor on, leaving the credential
 *   in place.
 * - Candidates are selected by variable *name*, not by value length. Tenant env
 *   is mostly not secret and includes single-character values ("1", "/"), and a
 *   length threshold cannot tell those from a short token -- it drops the token
 *   too. Selecting by name keeps "/" out (never redacted) while redacting a
 *   7-character secret (always redacted).
 *
 * Deliberately renders `name: message` rather than `formatLlmError`: that
 * helper unpacks a provider error's `.details`/`.body` wholesale, which is the
 * highest-risk payload to echo, and the error name plus message already
 * carries the actionable part. Mirrors Python's _safe_entrypoint_error_text.
 */
function safeEntrypointErrorText(error: unknown): string {
  let text = redactText(describeThrown(error));
  const values = requestNamedCredentialValues().sort(
    (a, b) => b.length - a.length,
  );
  for (const value of values) {
    text = text.split(value).join("<redacted>");
  }
  if (text.length > MAX_ENTRYPOINT_ERROR_TEXT) {
    text = text.slice(0, MAX_ENTRYPOINT_ERROR_TEXT - 1) + "…";
  }
  return text;
}

/**
 * Wire code for a provider credential rejection, else undefined.
 *
 * Deliberately narrow: only a rejection authenticated by the provider's own
 * HTTP status earns the code, so a rate limit, outage, or agent-side bug
 * keeps its existing generic classification instead of being relabeled as a
 * customer-secret problem. Mirrors Python's _llm_failure_error_code.
 */
function llmFailureErrorCode(error: unknown): string | undefined {
  return isLlmCredentialRejection(error)
    ? LLM_CREDENTIAL_REJECTED_ERROR_CODE
    : undefined;
}

/**
 * Thrown when an LLM lookup fails because the entrypoint registry load failed.
 *
 * The named-LLM registry is populated by running the user entrypoint. When that
 * run throws, the registry is left empty (or holding only import-time
 * registrations) and every lookup of an LLM the entrypoint would have
 * registered fails with a bare "not registered" error -- which points the agent
 * developer at their `app.llm()` calls instead of at the transient cause that
 * actually broke the load. The real cause is named in the message only; it is
 * deliberately not attached as `cause`, because the caller-facing response is
 * rendered by `formatLlmError`, which walks `cause` and would dump a raw
 * provider `.details`/`.body` from there, bypassing the message redaction.
 * Mirrors Python's LLMRegistryLoadError.
 */
export class LLMRegistryLoadError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "LLMRegistryLoadError";
  }
}

export class ToolServer extends BaseServer {
  // Serialize the credential-bearing endpoints (/execute, /invoke_llm,
  // /invoke_llm/stream): applyMetadataEnv mutates process-global process.env,
  // so per-call delegated credentials and request context must never
  // overlap. Restriction is off, so the gate is skipped.
  private readonly executeGate = new AsyncMutex();
  private readonly restrictionDisabled: boolean;
  // Guards one-time registry loading across startup and request paths.
  private readonly llmRegistryLock = new AsyncMutex();
  private llmRegistryLoaded = false;
  // Why the last entrypoint run failed, or NO_RECORDED_LOAD_ERROR after a
  // successful load. Read by createLlmForPod to replace a downstream "not
  // registered" throw with the real cause. Mirrors Python's
  // _llm_registry_load_error, except that the sentinel is distinct from every
  // throwable value: a JavaScript entrypoint may legally `throw null`, and a
  // null initializer would make that failure indistinguishable from success.
  private llmRegistryLoadError: unknown = NO_RECORDED_LOAD_ERROR;
  private connectorRuntime: ConnectorToolRuntime | null = null;
  // mcp-tools.lock.json, read once by onStartup(); null when there is none.
  private mcpLock: McpLock | null = null;

  constructor(runtime: ITenantRuntime) {
    super(runtime);
    this.restrictionDisabled = true;
  }

  /**
   * Run `fn` under restricted or unrestricted secret handling.
   *
   * Restricted (default): take `executeGate` and apply/restore metadata env.
   * Unrestricted: merge metadata without restore and skip the gate.
   */
  private async withCredentialIsolation<T>(fn: () => Promise<T>): Promise<T> {
    if (this.restrictionDisabled) {
      mergeMetadataEnv();
      return fn();
    }
    return this.executeGate.runExclusive(() => withMetadataEnv(fn));
  }

  /**
   * Streaming variant of `withCredentialIsolation` for `/invoke_llm/stream`.
   */
  private async *withCredentialIsolationGen<T>(
    genFactory: () => AsyncGenerator<T>,
  ): AsyncGenerator<T> {
    if (this.restrictionDisabled) {
      mergeMetadataEnv();
      yield* genFactory();
      return;
    }
    yield* this.executeGate.runExclusiveGen(() =>
      withMetadataEnvGen(genFactory),
    );
  }

  get modeName(): string {
    return "tool";
  }

  async onStartup(): Promise<void> {
    const agentConfig = this.runtime.getAgentConfig();
    this.loadMcpLock();

    // `features.deep_agent` gates the built-in filesystem + shell handlers.
    // Tenants that don't opt in never get a file/shell attack surface
    // registered on their Tool Pod, so the platform stays agent-type-agnostic
    // and tenants pay only for what they use.
    const deepAgentEnabled = this.runtime
      .getAgentConfig()
      .featureEnabled("deep_agent", false);
    if (deepAgentEnabled) {
      registerBuiltinTools(this.runtime);
      const missing = [...BUILTIN_TOOL_NAMES].filter(
        (name) => this.runtime.tools[name] === undefined,
      );
      if (missing.length > 0) {
        throw new Error(
          `ToolServer startup: missing built-in tool handlers: ${JSON.stringify(missing.sort())}. ` +
            `Expected all of ${JSON.stringify([...BUILTIN_TOOL_NAMES].sort())} to be registered by registerBuiltinTools().`,
        );
      }
      logger.info(
        `Deep-agent built-in tools registered (features.deep_agent=true): ${JSON.stringify([...BUILTIN_TOOL_NAMES].sort())}`,
      );
    } else {
      logger.info(
        "Deep-agent built-in tools NOT registered (features.deep_agent is off in agent.yaml).",
      );
    }

    if (this.connectorRuntime === null) {
      const reservedNames: string[] = [...BUILTIN_TOOL_NAMES];
      for (const [serverName, config] of Object.entries(
        agentConfig?.mcp?.servers ?? {},
      )) {
        if (config.allowed_tools !== null) {
          for (const toolName of config.allowed_tools) {
            reservedNames.push(makeMcpSdkToolName(serverName, toolName));
          }
        }
      }
      const connectorRuntime = registerConnectorTools(
        this.runtime,
        reservedNames,
      );
      if (connectorRuntime !== null) {
        this.connectorRuntime = connectorRuntime;
        logger.info(
          `Registered ${connectorRuntime.registrations.length} connector tool(s): ${JSON.stringify(
            connectorRuntime.registrations.map(
              (registration) => registration.tool.operation.name,
            ),
          )}`,
        );
      }
    }

    const tools = Object.keys(this.runtime.tools);
    logger.info(`Registered tools: ${JSON.stringify(tools)}`);

    // Populate the registry while the guest warms, before the first model request.
    await this.ensureLlmRegistryLoaded();
  }

  /**
   * Read `mcp-tools.lock.json` beside agent.yaml and check it against agent.yaml.
   *
   * Every locked server's calls are limited to its recorded tools. A lock that
   * disagrees with agent.yaml, or a missing entry for an OAuth app server,
   * fails startup as it does in the runtime.
   */
  private loadMcpLock(): void {
    const agentConfig = this.runtime.getAgentConfig();
    const mcpConfig = agentConfig?.mcp;
    if (Object.keys(mcpConfig?.servers ?? {}).length === 0) return;
    const lock = loadMcpLock(agentConfig.path ?? null);
    checkMcpLock(mcpConfig, lock);
    this.mcpLock = lock;
  }

  /**
   * Populate the registry at startup, retrying failed construction on requests.
   * The lock ensures subsequent calls reuse successful preparation.
   */
  private async ensureLlmRegistryLoaded(): Promise<void> {
    if (this.llmRegistryLoaded) return;
    await this.llmRegistryLock.runExclusive(() => this.loadLlmRegistryLocked());
  }

  /**
   * Resolve a model for one request with the registry lock held.
   *
   * Discovery and the lookup have to be one critical section. A context-free
   * discovery that fails leaves the registry unlatched, so the next request
   * re-runs discovery and begins by clearing the shared registry; resolving
   * after the lock is released lets that clear land first, and the request
   * loses the registration its own discovery retained. The lock is released
   * before the model is used, so provider I/O is not serialized.
   */
  private async resolveLlmForRequest(
    llmId: string,
    tools?: unknown[],
    toolChoice?: unknown,
  ): Promise<AdaptedLLM> {
    return this.llmRegistryLock.runExclusive(async () => {
      await this.loadLlmRegistryLocked();
      return this.createLlmForPod(llmId, tools, toolChoice);
    });
  }

  /** Registry loader body. Runs with `llmRegistryLock` held. */
  private async loadLlmRegistryLocked(): Promise<void> {
    if (this.llmRegistryLoaded) return;
    let loadError: unknown = NO_RECORDED_LOAD_ERROR;
    this.llmRegistryLoaded = await populateLlmRegistryFromEntrypoint(
      this.runtime.graphBuilder,
      logger,
      {
        entrypointFailed:
          "Failed to run entrypoint for LLM registration; " +
          "/invoke_llm will fail if no LLM was registered",
        noLlmRegistered:
          "Entrypoint ran but did not call app.llm(); " +
          "/invoke_llm will fail until an LLM is registered",
      },
      (error) => {
        loadError = error;
      },
      {
        usesPerInvocationBuild:
          this.runtime.usesPerInvocationBuild?.() === true,
      },
    );
    // A successful load clears any cause recorded by an earlier failure, so
    // a later lookup miss is reported as a genuine registration error. The
    // sink only fires on failure, so a success leaves the sentinel in place.
    this.llmRegistryLoadError = loadError;
    // A discovery the caller abandoned on timeout left its build running
    // against the process-global registry. The id set is not final, so the pod
    // cannot resolve models reliably: the next population would reset the
    // registry under that build and the build would then capture a baseline
    // from the reset state. A server that cannot serve is replaced rather than
    // left limping, and its replacement runs discovery again.
    if (loadError instanceof TimeoutError) {
      await fatalWithTermination(
        "the Tool Pod's context-free discovery build did not complete in time; " +
          "the pod cannot resolve LLM ids from an incomplete registry",
        loadError,
      );
    }
  }

  async onShutdown(): Promise<void> {
    await this.connectorRuntime?.close();
    this.connectorRuntime = null;
    // Close all cached TLS agents for graceful shutdown (parity with Python)
    closeAllTLSAgents();
  }

  getHealthDetails(): Record<string, unknown> {
    return {
      tools: Object.keys(this.runtime.tools),
      tool_count: Object.keys(this.runtime.tools).length,
    };
  }

  registerRoutes(app: FastifyInstance): void {
    app.post("/execute", async (request, reply) => {
      const body = ToolPodExecuteRequestSchema.parse(request.body);
      return runWithRequestExecution(request, body.execution_id, async () => {
        // Tool functions receive no AbortSignal (ServerToolFn takes only args),
        // so a drain can only wait this work out: count-only registration, and
        // outliving the deadline is an honest timed_out. Throws 409 if the
        // execution was drained after OE dispatched. The step number makes the
        // call addressable by the per-call interrupt even though tool functions
        // have no signal channel (it reports not_cancellable honestly).
        this.drainRegistry.beginWork(
          body.execution_id,
          undefined,
          body.step_number,
        );
        try {
          const result = await runWithInboundTraceContext(
            {
              name: TOOL_EXECUTE,
              kind: OpenInferenceSpanKind.TOOL,
              tracerName: TOOL_TRACER_NAME,
              // The boundary opens before `runWithExecutionContext`, so the
              // ExecutionContextSpanProcessor cannot stamp identity on it. Carry
              // it here so the boundary keeps the same identity as its children
              // and stays visible to the session/execution trace filters instead
              // of being dropped while its children are returned. Mirrors the
              // AER's `aer.execute` stamping.
              attributes: {
                "execution.id": body.execution_id,
                "session.id": body.session_id,
                "thread.id": body.session_id,
              },
            },
            request.headers,
            async (span) => {
              const result = await this.handleExecute(body);
              // The handler encodes a failed tool call as an error status rather
              // than throwing, so mark the boundary from the outcome.
              markBoundaryOutcome(span, result.status);
              return result;
            },
          );
          return reply.send(result);
        } finally {
          this.drainRegistry.endWork(
            body.execution_id,
            undefined,
            body.step_number,
          );
        }
      });
    });

    const invokeLlmRoute = { bodyLimit: INVOKE_LLM_BODY_LIMIT_BYTES };
    app.post("/invoke_llm", invokeLlmRoute, async (request, reply) => {
      const body = LLMPodInvokeRequestSchema.parse(request.body);
      return runWithRequestExecution(request, body.execution_id, async () => {
        const drainController = new AbortController();
        this.drainRegistry.beginWork(
          body.execution_id,
          drainController,
          body.step_number,
        );
        try {
          const result = await runWithInboundTraceContext(
            {
              name: TOOL_INVOKE_LLM,
              kind: OpenInferenceSpanKind.CHAIN,
              tracerName: TOOL_TRACER_NAME,
              // Opened before `runWithExecutionContext`, so stamp the identity
              // the processor would otherwise add — see the /execute route. The
              // invoke_llm request carries only an execution id (no session id),
              // matching the context its children run under.
              attributes: { "execution.id": body.execution_id },
            },
            request.headers,
            async (span) => {
              const result = await this.handleInvokeLlm(
                body,
                drainController.signal,
              );
              // A failed routed LLM call is encoded as an error status, not
              // thrown, so mark the boundary from the outcome.
              markBoundaryOutcome(span, result.status);
              return result;
            },
          );
          // Mirror Python's `_sync_usage_with_result` model validator: ensure
          // `result.usage` is populated (OE reads `result["usage"]`), not just the
          // top-level `usage`.
          return reply.send(
            normalizeLLMPodInvokeResponse(
              LLMPodInvokeResponseSchema.parse(result),
            ),
          );
        } finally {
          this.drainRegistry.endWork(
            body.execution_id,
            drainController,
            body.step_number,
          );
        }
      });
    });

    app.post("/invoke_llm/stream", invokeLlmRoute, async (request, reply) => {
      const body = LLMPodInvokeRequestSchema.parse(request.body);
      return runWithRequestExecution(
        request,
        body.execution_id,
        async (flushOutput) => {
          // Checked here so a drained execution gets a 409 rather than an SSE
          // error event after the stream has already started.
          this.drainRegistry.checkAdmission(body.execution_id);
          reply.hijack();
          const res = reply.raw;
          res.setHeader("Content-Type", "text/event-stream");
          res.setHeader("Cache-Control", "no-cache");
          res.setHeader("Connection", "keep-alive");
          res.flushHeaders();
          const drainController = new AbortController();
          this.drainRegistry.beginWork(
            body.execution_id,
            drainController,
            body.step_number,
          );
          // The registration is released when the generator has truly settled,
          // not when the socket closes: a signal-ignoring generator can outlive
          // force-close, and a drain must never report completed while provider
          // work is still pending — it times out honestly instead (mirrors the
          // Python twin, whose end_work runs only when the task unwinds).
          //
          // Hijack removes Fastify lifecycle management; pipe owns disconnect
          // cancel, backpressure, and safe end so a dropped client cannot crash
          // the shared tool pod. The drain signal rides
          // the pipe's combined signal, so a drain unblocks the iterator even
          // when the LLM adapter ignores the signal it was handed.
          await pipeSseLinesToResponse(
            res,
            (signal) =>
              streamWithInboundTraceContext(
                {
                  name: TOOL_INVOKE_LLM_STREAM,
                  kind: OpenInferenceSpanKind.CHAIN,
                  tracerName: TOOL_TRACER_NAME,
                  // Opened before `runWithExecutionContext`, so stamp the identity
                  // the processor would otherwise add — see the /execute route.
                  attributes: { "execution.id": body.execution_id },
                },
                request.headers,
                // The boundary span is threaded in so a mid-stream provider failure
                // — surfaced as an error frame, never thrown — can mark it ERROR.
                (span) => this.handleInvokeLlmStream(body, signal, span),
              ),
            {
              signal: drainController.signal,
              // A force-closed stream returns before the generator unwinds,
              // so output its cleanup writes is flushed here, on settlement.
              onGeneratorSettled: () => {
                this.drainRegistry.endWork(
                  body.execution_id,
                  drainController,
                  body.step_number,
                );
                flushOutput();
              },
            },
          );
        },
      );
    });

    app.get(
      "/tools",
      async (): Promise<ToolsListResponse> => ({
        tools: Object.entries(this.runtime.toolDefinitions).map(
          ([name, defn]) => ({ name, ...defn }),
        ),
        count: Object.keys(this.runtime.toolDefinitions).length,
      }),
    );

    // A check carries text taken from a model call, so it accepts the same size.
    // Fastify's 1 MiB default would refuse long text before any policy reads it,
    // and OE blocks a refused check; the policy's own regex text limit decides
    // instead, as it does in the Python Tool Pod.
    const guardrailRoute = { bodyLimit: INVOKE_LLM_BODY_LIMIT_BYTES };
    app.post("/guardrails/check", guardrailRoute, async (request, reply) => {
      const body = GuardrailCheckRequestSchema.parse(request.body);
      return bindRequestExecution(request, body.execution_id, async () => {
        // Count-only registration: the evaluation is synchronous and fast, so
        // there is no abort channel to signal; a drain waits it out.
        this.drainRegistry.beginWork(body.execution_id);
        try {
          return reply.send(
            await this.handleGuardrailsCheck(body, request.headers),
          );
        } finally {
          this.drainRegistry.endWork(body.execution_id);
        }
      });
    });
  }

  private handleGuardrailsCheck = withMetrics(
    "tool_pod_guardrails_check",
    (
      request: GuardrailCheckRequest,
      headers: Record<string, string | string[] | undefined>,
    ): GuardrailCheckResponse =>
      evaluateGuardrailCheckTraced(headers, request, evaluateGuardrailCheck),
    { recordErrors: false },
  );

  private handleExecute = withMetrics(
    "tool_pod_execute",
    (request: ToolPodExecuteRequest) => this.doHandleExecute(request),
    { recordErrors: false },
  );

  private async doHandleExecute(
    request: ToolPodExecuteRequest,
  ): Promise<ToolPodExecuteResponse> {
    const podName = os.hostname();

    // Pin the callback base to the runner's own configured OE (deploy-time
    // OE_URL) before it is the callback base or the owner-URL trust anchor.
    // The request field is only honoured when no OE_URL is stamped (local
    // dev / tests), so the owner URL is validated against a trusted anchor.
    //
    // The tool-scope credential arrives on the body. Drop it before logging
    // or user code, and before custom headers enter the execution context:
    // that map is readable by the tool. Bound for the call so the platform
    // client presents it only to this engine.
    const oeUrl = resolveOeUrl(request.oe_url ?? "");
    const ownerUrl = resolveOwnerUrl(request.oe_owner_url, oeUrl);
    const credential = ExecutionCredential.forOe(
      request.execution_token,
      oeUrl,
      ownerUrl,
    );
    delete request.execution_token;
    if (request.custom_headers) {
      request.custom_headers = stripReservedCustomHeaders(
        request.custom_headers,
      );
    }

    logToolRequest(
      request.tool_name ?? "(empty)",
      request.arguments,
      0,
      "TOOL_POD",
      toolRedactFields(this.runtime.toolDefinitions, request.tool_name),
    );

    if (!request.tool_name) {
      return {
        status: "error",
        error: "Tool name cannot be empty",
        pod_name: podName,
        metadata: {},
      };
    }

    const resolved = this.resolveTool(request.tool_name, request.metadata);
    if ("error" in resolved) {
      return {
        status: "error",
        error: resolved.error,
        pod_name: podName,
        metadata: {},
      };
    }
    const func = resolved.func;

    return runWithExecutionCredential(credential, () =>
      this.withCredentialIsolation(() =>
        runWithExecutionContext(
          {
            executionId: request.execution_id,
            traceId: request.platform_trace_id,
            wrapper: null,
            oeUrl,
            // Emit() from the tool prefers this owner replica, validated
            // against the trusted resolved oeUrl above.
            oeOwnerUrl: ownerUrl,
            userId: request.user_id,
            sessionId: request.session_id,
            authorization: request.authorization,
            customHeaders: request.custom_headers,
            payload: request.payload,
          },
          async () => {
            // Capture the tenant environment after credential isolation has
            // applied this request's secrets. Concurrent calls must each use
            // their own captured map, never the live process environment.
            const connectorEnvironment = tenantEnvVars();
            // Sync tools run on the event loop (no asyncio.to_thread equivalent
            // in TS). This diverges from Python which off-loads sync functions to
            // a thread pool.
            try {
              const maybePromise = runWithCustomerOrigin(() =>
                withConnectorEnvironment(connectorEnvironment, () =>
                  func(request.arguments),
                ),
              );
              const result =
                maybePromise instanceof Promise
                  ? await maybePromise
                  : maybePromise;
              const metadata = getCurrentExecutionMetadata();
              // Author-intended suspend is signaled out of band via
              // suspendPayloadToJson, never inferred from result content — so
              // relayed untrusted data cannot forge a HITL suspend.
              const suspendMarker = getRequestedSuspend();
              if (suspendMarker !== null) {
                return {
                  status: "suspend",
                  result: JSON.stringify(suspendMarker),
                  pod_name: podName,
                  kind: metadata["memory"] ? "memory" : undefined,
                  metadata,
                  oob_suspend_supported: true,
                };
              }
              return {
                status: "success",
                result,
                pod_name: podName,
                kind: metadata["memory"] ? "memory" : undefined,
                metadata,
                oob_suspend_supported: true,
              };
            } catch (e) {
              return executeErrorResponse(
                e,
                this.runtime.toolDefinitions[request.tool_name],
                podName,
                getCurrentExecutionMetadata(),
                requestCredentialValues(),
              );
            }
          },
        ),
      ),
    );
  }

  /**
   * Resolve a tool name to a callable, falling back to a configured MCP tool.
   *
   * Mirrors Python's `ToolServer._resolve_tool()`. The agent sandbox discovers remote MCP
   * schemas at startup and forwards `mcp_server`/`mcp_tool` call metadata
   * when invoking a tool-sandbox-dispatched MCP tool; the direct registry lookup
   * misses for those names because MCP tools aren't pre-registered on the
   * tool sandbox side (it skips `tools/list` startup discovery). The lock read
   * at startup limits every locked server to its recorded tools.
   */
  private resolveTool(
    toolName: string,
    metadata: Record<string, unknown>,
  ): { func: ServerToolFn } | { error: string } {
    const direct = this.runtime.tools[toolName];
    if (direct) return { func: direct };

    const mcpConfig = this.runtime.getAgentConfig().mcp;
    const mcpServerName = metadata["mcp_server"];
    const mcpToolName = metadata["mcp_tool"];
    if (typeof mcpServerName === "string" && typeof mcpToolName === "string") {
      try {
        const binding = resolveConfiguredMcpToolBinding(
          mcpConfig,
          toolName,
          mcpServerName,
          mcpToolName,
          this.mcpLock,
        );
        if (binding === null) {
          return { error: `Unknown tool: ${toolName}` };
        }
        const callable = makeMcpToolCallable(binding);
        return { func: (args: Record<string, unknown>) => callable(args) };
      } catch (err) {
        // Resolution interpolates tenant env into server URLs, so the error
        // text can carry a credential.
        if (err instanceof MCPConfigError) {
          return {
            error: redactToolErrorText(
              err.message,
              requestNamedCredentialValues(),
            ),
          };
        }
        throw err;
      }
    }

    if (isConfiguredMcpSdkToolName(mcpConfig, toolName)) {
      return {
        error:
          `Tool '${toolName}' is a configured MCP tool but the request did ` +
          "not include mcp_server/mcp_tool call metadata",
      };
    }

    return { error: `Unknown tool: ${toolName}` };
  }

  /**
   * Create a BaseLLM-compatible instance for tool pod execution.
   *
   * Retrieves the named LLM from the registry (registered via
   * `app.llm(llm, { llmId })`) and wraps it through the registered adapter
   * factory. No SecureWrappedLLM needed — OE approval already happened in AER.
   */
  private createLlmForPod(
    llmId: string,
    tools?: unknown[],
    toolChoice?: unknown,
  ): AdaptedLLM {
    let llm: unknown;
    try {
      llm = getNamedLlm(llmId);
    } catch (error) {
      const loadError = this.llmRegistryLoadError;
      if (loadError === NO_RECORDED_LOAD_ERROR) throw error;
      // The lookup miss is a symptom of a failed entrypoint load, so reporting
      // it as a missing app.llm() call would misdirect the agent developer.
      // Surface the real cause instead -- redacted, since this text is returned
      // to the caller. This branch is reachable only for a lookup that already
      // failed, so it can never turn a working call into a failure -- in
      // particular the import-time-snapshot path still resolves an llmId the
      // snapshot holds even when the entrypoint run threw.
      //
      // No `cause`: the caller-facing error is rendered by formatLlmError,
      // which walks `error.cause` and would dump a provider error's raw
      // `.details`/`.body` from there, bypassing the redaction in the message.
      throw new LLMRegistryLoadError(
        `llm_id ${JSON.stringify(llmId)} is not registered because the agent ` +
          `entrypoint failed when the LLM registry was loaded. The next LLM ` +
          `call re-runs the entrypoint, so this recovers once the underlying ` +
          `cause clears. Underlying failure: ${safeEntrypointErrorText(loadError)}`,
      );
    }
    // tool_choice forces a specific bound tool (e.g. the schema bound by
    // withStructuredOutput); forward it so the adapter's bindTools call can
    // translate it. OE approval already happened in AER.
    return getLLMAdapterFactory()(llm, {
      tools,
      tool_choice: toolChoice,
    }) as AdaptedLLM;
  }

  private handleInvokeLlm = withMetrics(
    "llm_pod_invoke",
    (request: LLMPodInvokeRequest, signal?: AbortSignal) =>
      this.doHandleInvokeLlm(request, signal),
    { recordErrors: false },
  );

  private async doHandleInvokeLlm(
    request: LLMPodInvokeRequest,
    signal?: AbortSignal,
  ): Promise<LLMPodInvokeResponse> {
    const podName = os.hostname();
    const startTime = performance.now();

    try {
      // The calling agent's span stores this prompt; the model span this call
      // produces would be a second copy of it. Usually a no-op after startup;
      // keep any registry load inside the request's credential isolation, as
      // with model execution below.
      const chunks = await runAsCallerRecordedConversation(
        () =>
          runWithExecutionContext(
            {
              executionId: request.execution_id ?? "",
              wrapper: null,
              oeUrl: "",
              traceId: request.platform_trace_id,
            },
            () =>
              this.withCredentialIsolation(async () => {
                const invokeArgs = request.arguments;
                const llm = await this.resolveLlmForRequest(
                  invokeArgs.llm_id,
                  invokeArgs.tools as unknown[],
                  invokeArgs.tool_choice,
                );
                const collected: LLMStreamChunk[] = [];
                for await (const chunk of this.streamLlmChunks(
                  request,
                  signal,
                  llm,
                )) {
                  collected.push(chunk);
                }
                return collected;
              }),
          ),
        request.pii_masked === true,
      );
      const llmResponse = SecureLLMProxy.responseFromStreamChunks(chunks);
      const durationMs = performance.now() - startTime;
      return {
        status: "success",
        result: {
          content: llmResponse.content,
          tool_calls:
            (llmResponse.toolCalls?.length ?? 0) > 0
              ? llmResponse.toolCalls
              : undefined,
          metadata: llmResponse.metadata,
          id: llmResponse.id,
          name: llmResponse.name,
          additional_kwargs: llmResponse.additionalKwargs,
          response_metadata: llmResponse.responseMetadata,
        } as LLMPodInvokeResponse["result"],
        pod_name: podName,
        duration_ms: durationMs,
        usage: llmResponse.usage,
      };
    } catch (e) {
      const durationMs = performance.now() - startTime;
      return {
        status: "error",
        error: formatLlmError(e),
        error_code: llmFailureErrorCode(e),
        pod_name: podName,
        duration_ms: durationMs,
      };
    }
  }

  /**
   * Stream one `/invoke_llm` request, inside its credential isolation window.
   *
   * The registry is loaded by registryLoadedLlmChunks, through
   * resolveLlmForRequest, which holds llmRegistryLock across both the load and
   * the lookup. Loading it here as well would run a discovery that never
   * latches twice for one request, and would put the lookup outside the
   * critical section that keeps it from seeing a registry mid-reset.
   */
  private async *loadRegistryThenStreamLlmChunks(
    request: LLMPodInvokeRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<LLMStreamChunk> {
    yield* this.registryLoadedLlmChunks(request, signal);
  }

  private async *registryLoadedLlmChunks(
    request: LLMPodInvokeRequest,
    signal?: AbortSignal,
  ): AsyncGenerator<LLMStreamChunk> {
    const invokeArgs = request.arguments;
    const llm = await this.resolveLlmForRequest(
      invokeArgs.llm_id,
      invokeArgs.tools as unknown[],
      invokeArgs.tool_choice,
    );
    yield* this.streamLlmChunks(request, signal, llm);
  }

  private async *streamLlmChunks(
    request: LLMPodInvokeRequest,
    signal: AbortSignal | undefined,
    llm: AdaptedLLM,
  ): AsyncGenerator<LLMStreamChunk> {
    const invokeArgs = request.arguments;
    const messages = invokeArgs.messages;
    const extraKwargs: Record<string, unknown> =
      invokeArgs.options?.toModelKwargs() ?? {};
    // `stop` is the wire key the LLM adapter expects (Python Pydantic serialization alias).
    extraKwargs["stop"] = invokeArgs.stop_sequences;
    // Forward abort so LangChain adapters that honor `signal` can cancel the
    // in-flight provider request (best-effort; not all adapters support it).
    if (signal !== undefined) {
      extraKwargs["signal"] = signal;
    }

    let lastError: unknown = null;
    let streamStarted = false;

    for (let attempt = 0; attempt < LLM_MAX_RETRIES; attempt++) {
      let usage: LLMTokenUsage | undefined;
      if (signal?.aborted) {
        throw new DOMException("This operation was aborted", "AbortError");
      }
      try {
        const stream = llm.stream(messages, extraKwargs);
        for await (const chunk of stream) {
          if (signal?.aborted) {
            throw new DOMException("This operation was aborted", "AbortError");
          }
          const streamChunk = coerceStreamChunk(chunk);
          if (streamChunkHasPayload(streamChunk)) {
            streamStarted = true;
            yield streamChunk;
          }
          if (streamChunk.usage !== undefined) {
            usage = mergeTokenUsage(usage, streamChunk.usage) ?? usage;
          }
        }

        if (usage !== undefined) {
          yield { usage };
        }
        return;
      } catch (e) {
        if (isAbortError(e) || signal?.aborted) {
          throw isAbortError(e)
            ? e
            : new DOMException("This operation was aborted", "AbortError");
        }
        lastError = e;
        if (
          !streamStarted &&
          isRetryableError(e) &&
          attempt < LLM_MAX_RETRIES - 1
        ) {
          const backoff = Math.min(
            LLM_INITIAL_BACKOFF * Math.pow(LLM_BACKOFF_MULTIPLIER, attempt),
            LLM_MAX_BACKOFF,
          );
          logger.warn(
            `LLM Pod Stream: Transient provider failure (attempt ${attempt + 1}/${LLM_MAX_RETRIES}). ` +
              `Retrying in ${backoff.toFixed(1)}s...`,
          );
          await sleep(backoff * 1000, signal);
          continue;
        }
        break;
      }
    }

    if (lastError !== null) throw lastError;
    throw new Error("Failed to create LLM stream");
  }

  private async *handleInvokeLlmStream(
    request: LLMPodInvokeRequest,
    signal?: AbortSignal,
    boundarySpan?: Span,
  ): AsyncGenerator<string> {
    const podName = os.hostname();
    const startTime = performance.now();
    const ctx = {
      executionId: request.execution_id ?? "",
      wrapper: null,
      oeUrl: "",
      traceId: request.platform_trace_id,
    };
    const gen = this.invokeLlmStreamEvents(
      request,
      signal,
      podName,
      startTime,
      boundarySpan,
    );
    try {
      while (true) {
        // Each step runs the model span inside the request's context, which the
        // caller-recorded marker scopes: the agent's own span holds this
        // prompt, so the tool-pod copy is dropped.
        const step = await runAsCallerRecordedConversation(
          () => runWithExecutionContext(ctx, () => gen.next()),
          request.pii_masked === true,
        );
        if (step.done) {
          return;
        }
        yield step.value;
      }
    } finally {
      await gen.return(undefined);
    }
  }

  private async *invokeLlmStreamEvents(
    request: LLMPodInvokeRequest,
    signal: AbortSignal | undefined,
    podName: string,
    startTime: number,
    boundarySpan?: Span,
  ): AsyncGenerator<string> {
    try {
      let usage: LLMTokenUsage | undefined;
      // See the same-gate rationale in doHandleInvokeLlm above.
      for await (const streamChunk of this.withCredentialIsolationGen(() =>
        this.loadRegistryThenStreamLlmChunks(request, signal),
      )) {
        if (!streamChunkHasPayload(streamChunk)) {
          if (streamChunk.usage !== undefined) {
            usage = streamChunk.usage;
          }
          continue;
        }
        const chunkEvent: LLMPodStreamEvent = {
          content: streamChunk.content ?? undefined,
          tool_call_chunks: streamChunk.toolCalls ?? undefined,
          id: streamChunk.id,
          name: streamChunk.name,
          response_metadata: streamChunk.responseMetadata as
            | Record<string, JsonValue>
            | undefined,
          additional_kwargs: streamChunk.additionalKwargs as
            | Record<string, JsonValue>
            | undefined,
        };
        yield `data: ${JSON.stringify(LLMPodStreamEventSchema.parse(chunkEvent))}\n\n`;
      }

      const durationMs = performance.now() - startTime;
      const summary: LLMPodStreamEvent = {
        done: true,
        pod_name: podName,
        duration_ms: durationMs,
        usage,
      };
      yield `data: ${JSON.stringify(LLMPodStreamEventSchema.parse(summary))}\n\n`;
    } catch (e) {
      // Abort is expected on peer drop / drain timeout — no error frame.
      if (isAbortError(e) || signal?.aborted) {
        return;
      }
      // Log even when the SSE consumer is already gone: otherwise adapter
      // teardown failures after disconnect are invisible server-side.
      logger.warn(
        `LLM stream failed: ${e instanceof Error ? e.message : String(e)}`,
      );
      // The failure is surfaced as an in-band frame, not a throw, so the
      // boundary span must be marked here or it would render as OK.
      boundarySpan?.setStatus({ code: SpanStatusCode.ERROR });
      const errorEvent: LLMPodStreamEvent = {
        error: formatLlmError(e),
        error_code: llmFailureErrorCode(e),
      };
      yield `data: ${JSON.stringify(LLMPodStreamEventSchema.parse(errorEvent))}\n\n`;
    }
  }
}

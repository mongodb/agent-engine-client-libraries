/** Process-local executor callback delivery and redelivery. */

import {
  getExecutionCredential,
  runWithExecutionCredential,
  type ExecutionCredential,
} from "../execution_credential.js";
import { runWithLogCorrelation } from "../log_correlation.js";
import type { ExecutorCallbackRequest } from "../models.js";
import { getLogger } from "../logger.js";
import { postWithRetries, RetryablePostError } from "./http_retry.js";

const logger = getLogger("agent_engine_runner_shared.server.callback_delivery");

const CALLBACK_POST_BASE_DELAY_MS = 100;
const CALLBACK_RETRY_MAX_DELAY_MS = 5_000;

interface PendingCallback {
  oeUrl: string;
  callback: ExecutorCallbackRequest;
  /**
   * Captured from the sending turn: redelivery outlives that turn's frame and
   * `/executor/callback` verifies the credential.
   */
  credential: ExecutionCredential | null;
}

function callbackKey(callback: ExecutorCallbackRequest): string | null {
  if (callback.status !== "SUSPENDED") {
    return terminalCallbackKey(
      callback.execution_id,
      callback.attempt_id,
      callback.attempt_fence,
    );
  }
  // Rolling-upgrade compatibility for OE versions that do not yet send a
  // suspension generation. Remove this bounded legacy path once every
  // supported OE consistently supplies suspend_generation.
  if (callback.suspend_generation === undefined) return null;
  return JSON.stringify([
    "suspension",
    callback.execution_id,
    callback.suspend_generation,
  ]);
}

function terminalCallbackKey(
  executionId: string,
  attemptId?: string,
  attemptFence?: number,
): string {
  return JSON.stringify([
    "terminal",
    executionId,
    ...(attemptId === undefined ? [] : [attemptId, attemptFence]),
  ]);
}

function waitForRetry(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const onAbort = (): void => {
      clearTimeout(timer);
      resolve(false);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export class CallbackDelivery {
  private pending = new Map<string, PendingCallback>();
  private tasks = new Map<string, Promise<void>>();
  private retryController = new AbortController();

  async send(
    oeUrl: string,
    callback: ExecutorCallbackRequest,
    ownerUrl?: string | null,
    onOwnerFailure?: (() => void) | null,
  ): Promise<void> {
    const key = callbackKey(callback);
    let pending: PendingCallback | null = null;
    if (key !== null) {
      pending = this.reserve(key, oeUrl, callback);
      if (pending === null) return;
    }

    try {
      await postWithRetries(
        `${oeUrl}/executor/callback`,
        callback,
        ownerUrl ? `${ownerUrl}/executor/callback` : null,
        onOwnerFailure,
        undefined,
        undefined,
        undefined,
        key === null
          ? () => !this.pending.has(terminalCallbackKey(callback.execution_id))
          : undefined,
      );
    } catch (error) {
      if (error instanceof RetryablePostError && key !== null) {
        this.startRedelivery(key, callback.execution_id);
        logger.warn(
          { err: error, execution_id: callback.execution_id },
          "Retaining callback after transient delivery failure",
        );
        return;
      }
      if (key !== null && this.refreshedDuringAttempt(key, pending)) {
        // This attempt already captured the previous credential. A 401 from
        // that token is final, so leaving the refresh in the map with no
        // retry task would drop the terminal result.
        this.startRedelivery(key, callback.execution_id);
        logger.warn(
          { err: error, execution_id: callback.execution_id },
          "Retrying callback with the credential stored during this attempt",
        );
        return;
      }
      logger.error(
        { err: error, execution_id: callback.execution_id },
        key !== null
          ? "Callback failed with a non-retryable error"
          : "Suspension callback failed; not retaining because suspend_generation is absent",
      );
    }

    if (pending !== null && key !== null) {
      // reserve() replaces only the credential, and only for an equal payload.
      // A success has delivered that payload, including when a refresh stored
      // a new object while the POST was in flight. An identity check would
      // leave that object pending and block session release.
      this.pending.delete(key);
    }
  }

  async shutdown(): Promise<void> {
    this.retryController.abort();
    await Promise.allSettled(this.tasks.values());
    this.tasks.clear();
    this.pending.clear();
  }

  async waitForTerminal(
    executionId: string,
    origin: Pick<ExecutorCallbackRequest, "attempt_id" | "attempt_fence"> = {},
  ): Promise<boolean> {
    const key = terminalCallbackKey(
      executionId,
      origin.attempt_id,
      origin.attempt_fence,
    );
    const task = this.tasks.get(key);
    if (task !== undefined) await task;
    return !this.retryController.signal.aborted && !this.pending.has(key);
  }

  private reserve(
    key: string,
    oeUrl: string,
    callback: ExecutorCallbackRequest,
  ): PendingCallback | null {
    const executionId = callback.execution_id;
    if (this.retryController.signal.aborted) {
      logger.error(
        { execution_id: executionId },
        "Cannot retain callback during shutdown",
      );
      return null;
    }

    const pending = { oeUrl, callback, credential: getExecutionCredential() };
    const existing = this.pending.get(key);
    if (existing !== undefined) {
      if (
        existing.oeUrl !== oeUrl ||
        JSON.stringify(existing.callback) !== JSON.stringify(callback)
      ) {
        logger.error(
          { execution_id: executionId },
          "Refusing to replace conflicting callback",
        );
      } else if (existing.credential?.token !== pending.credential?.token) {
        // A later dispatch of this same callback carries a new per-turn
        // token. Redelivery reads the stored credential, and a 401 from the
        // token it replaces is final, so the retained callback has to
        // present the new one or the terminal result is dropped.
        this.pending.set(key, {
          ...existing,
          credential: pending.credential,
        });
      }
      return null;
    }

    this.pending.set(key, pending);
    return pending;
  }

  private startRedelivery(key: string, executionId: string): void {
    if (!this.tasks.has(key)) {
      // The callback, not the context that started the task, names the
      // execution.
      const task = runWithLogCorrelation(executionId, () =>
        this.redeliver(key, executionId, this.retryController.signal),
      ).finally(() => {
        this.tasks.delete(key);
      });
      this.tasks.set(key, task);
    }
  }

  private async redeliver(
    key: string,
    executionId: string,
    signal: AbortSignal,
  ): Promise<void> {
    let delayMs = CALLBACK_POST_BASE_DELAY_MS;
    while (!signal.aborted) {
      if (!(await waitForRetry(delayMs, signal))) return;
      const pending = this.pending.get(key);
      if (pending === undefined) return;
      try {
        await runWithExecutionCredential(pending.credential, () =>
          postWithRetries(
            `${pending.oeUrl}/executor/callback`,
            pending.callback,
            null,
            null,
            signal,
          ),
        );
      } catch (error) {
        if (signal.aborted) return;
        if (error instanceof RetryablePostError) {
          delayMs = Math.min(delayMs * 2, CALLBACK_RETRY_MAX_DELAY_MS);
          logger.warn(
            { err: error, execution_id: executionId },
            "Callback redelivery remains pending",
          );
          continue;
        }
        // The POST used the credential captured for this attempt. A refresh
        // stored during it still has to be sent; the old token's 401 will not
        // be retried on its own.
        if (this.pending.get(key) !== pending && this.pending.has(key)) {
          logger.warn(
            { err: error, execution_id: executionId },
            "Retrying callback with the credential stored during this attempt",
          );
          continue;
        }
        logger.error(
          { err: error, execution_id: executionId },
          "Dropping callback after a non-retryable redelivery error",
        );
        this.pending.delete(key);
        return;
      }

      // Accepted payload. Also drop a credential refresh stored during the
      // POST, or the entry stays pending and session release never runs.
      this.pending.delete(key);
      return;
    }
  }

  private refreshedDuringAttempt(
    key: string,
    pending: PendingCallback | null,
  ): boolean {
    return (
      pending !== null &&
      this.pending.get(key) !== pending &&
      this.pending.has(key)
    );
  }
}

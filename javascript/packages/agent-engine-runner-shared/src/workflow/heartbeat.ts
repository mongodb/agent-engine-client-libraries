/** Fail-closed attempt lease heartbeat. */

import { create } from "@bufbuild/protobuf";

import { AttemptHeartbeatRequestSchema } from "../generated/workflow/v1/runtime_pb.js";
import type { AttemptContext } from "../generated/workflow/v1/runtime_pb.js";
import { WorkflowErrorCode } from "../generated/workflow/v1/common_pb.js";
import {
  runWithExecutionCredential,
  type ExecutionCredential,
} from "../execution_credential.js";
import { runWithLogCorrelation } from "../log_correlation.js";
import { getLogger } from "../logger.js";
import { heartbeatIntervalMs } from "./attempt.js";
import { WorkflowClientError, type WorkflowClient } from "./client.js";

const logger = getLogger("agent_engine_runner_shared.workflow.heartbeat");

const LEASE_LOST_CODES: ReadonlySet<WorkflowErrorCode> = new Set([
  WorkflowErrorCode.STALE_FENCE,
  WorkflowErrorCode.UNAUTHORIZED,
  WorkflowErrorCode.NOT_FOUND,
]);

export class AttemptHeartbeat {
  private timer: ReturnType<typeof setInterval> | null = null;
  private stopped = false;
  private inFlight: Promise<void> = Promise.resolve();

  constructor(
    private readonly attempt: AttemptContext,
    private readonly client: WorkflowClient,
    private readonly credential: ExecutionCredential | null = null,
  ) {}

  async start(): Promise<void> {
    if (this.timer !== null) {
      throw new Error("attempt heartbeat already started");
    }
    const request = this.request();
    // Every renewal is a verified OE call. The interval timer keeps the frame
    // that started it, so the turn's credential is bound explicitly rather
    // than depending on which frame that was.
    const renew = (): Promise<void> =>
      runWithExecutionCredential(this.credential, () =>
        this.client.heartbeat(request),
      );
    try {
      await renew();
    } catch (error) {
      throw new Error("initial durable attempt heartbeat failed", {
        cause: error,
      });
    }
    const interval = heartbeatIntervalMs(this.attempt.heartbeatIntervalMs);
    const tick = (): void => {
      this.inFlight = this.inFlight.then(async () => {
        if (this.stopped) return;
        try {
          await renew();
        } catch (error) {
          if (
            error instanceof WorkflowClientError &&
            LEASE_LOST_CODES.has(error.code)
          ) {
            this.stopped = true;
            if (this.timer !== null) clearInterval(this.timer);
            logger.error(
              { err: error, attempt_id: this.attempt.attemptId },
              "Durable attempt lease permanently lost",
            );
            return;
          }
          logger.warn(
            { err: error, attempt_id: this.attempt.attemptId },
            "Failed to renew durable attempt lease; retrying",
          );
        }
      });
    };
    // The attempt names its own execution. Unbound, the timer would keep
    // whatever context started it.
    const executionId = this.attempt.workflowIdentity?.executionId;
    this.timer = setInterval(
      executionId ? () => runWithLogCorrelation(executionId, tick) : tick,
      interval,
    );
    this.timer.unref();
  }

  async stop(): Promise<void> {
    this.stopped = true;
    if (this.timer !== null) clearInterval(this.timer);
    this.timer = null;
    await this.inFlight;
  }

  private request() {
    if (this.attempt.workflowIdentity === undefined) {
      throw new Error("AttemptContext.workflow_identity is required");
    }
    return create(AttemptHeartbeatRequestSchema, {
      workflowIdentity: this.attempt.workflowIdentity,
      attemptId: this.attempt.attemptId,
      fencingToken: this.attempt.fencingToken,
      ownerId: this.attempt.ownerId,
    });
  }
}

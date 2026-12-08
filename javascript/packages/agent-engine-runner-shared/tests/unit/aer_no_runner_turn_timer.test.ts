import { afterEach, describe, expect, test, vi } from "vitest";

import type { ExecuteRequest } from "../../src/index.js";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
  vi.restoreAllMocks();
});

describe("AER with a stamped RUNNER_EXECUTION_TIMEOUT", () => {
  test("completes a turn that outlives the stamped value", async () => {
    vi.stubEnv("RUNNER_EXECUTION_TIMEOUT", "0.05");
    vi.resetModules();
    const { AERServer } = await import("../../src/index.js");

    const server = Object.create(AERServer.prototype) as {
      runtime: Record<string, unknown>;
      chunkSeq: Map<string, number>;
      durableAckSenders: Map<string, unknown>;
      ownerCallbackUrl: Map<string, string>;
      sendStreamChunk: ReturnType<typeof vi.fn>;
      reportCallback: ReturnType<typeof vi.fn>;
      executeViaAgentStream: (...args: unknown[]) => Promise<unknown>;
      doHandleExecute: (request: ExecuteRequest) => Promise<unknown>;
    };
    server.runtime = { getAgent: () => ({}), orgId: null };
    server.chunkSeq = new Map();
    server.durableAckSenders = new Map();
    server.ownerCallbackUrl = new Map();
    server.sendStreamChunk = vi.fn().mockResolvedValue(undefined);
    server.reportCallback = vi.fn().mockResolvedValue(undefined);

    server.executeViaAgentStream = (
      _agent: unknown,
      ctx: { signal: AbortSignal },
    ) =>
      new Promise((resolve, reject) => {
        const timer = setTimeout(
          () => resolve({ content: "done", messages: [] }),
          200,
        );
        ctx.signal.addEventListener("abort", () => {
          clearTimeout(timer);
          reject(new Error("aborted"));
        });
      });

    const response = await server
      .doHandleExecute({
        execution_id: "exec-long-turn",
        message: "hi",
        platform_api_url: "http://oe:8000",
      } as ExecuteRequest)
      .catch((error: unknown) => error);

    expect(response).toEqual({ status: "completed", result: "done" });
    expect(server.reportCallback.mock.calls.map((call) => call[2])).toEqual([
      "COMPLETED",
    ]);
  });
});

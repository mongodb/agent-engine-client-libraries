/**
 * Lifetime of a per-execution graph build whose caller gave up.
 *
 * Two properties, both driven through the real AER code rather than around it:
 * the execution stays registered as drain work while the build is live, so a
 * drain cannot report the pod idle; and a build that never settles takes the
 * pod out of service through the runner's fatal path, so it cannot sit wedged
 * while the probes keep passing.
 */

import { afterEach, describe, expect, test, vi } from "vitest";

import { AERServer, type ExecuteRequest } from "../../src/index.js";
import {
  DRAIN_ABORT_REASON,
  type DrainRegistry,
} from "../../src/server/drain.js";

interface AerPrivates {
  readonly drainRegistry: DrainRegistry;
  runtime: {
    buildGraph?: (input?: unknown, ctx?: unknown) => Promise<unknown>;
  };
  abandonedBuilds: Map<string, { build: Promise<unknown> }>;
  buildGraphForInvocation: (
    executionId: string,
    agentInput: unknown,
    ctx: unknown,
    drainSignal: AbortSignal,
  ) => Promise<unknown>;
  trackAbandonedBuild: (executionId: string, build: Promise<unknown>) => void;
  endWorkForExecution: (executionId: string) => void;
  exitForUnsettledBuild: (executionId: string) => void;
}

function makeServer(): AerPrivates {
  // `drainRegistry` is a lazy getter on the prototype, so it needs no setup.
  const server = Object.create(AERServer.prototype) as AerPrivates;
  server.abandonedBuilds = new Map();
  server.runtime = {};
  return server;
}

function flush(ms = 0): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** A promise whose settlement the test controls. */
function deferred(): { promise: Promise<void>; settle: () => void } {
  let settle: () => void = () => {};
  const promise = new Promise<void>((resolve) => {
    settle = resolve;
  });
  return { promise, settle };
}

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("an abandoned per-execution build", () => {
  test("keeps the execution registered as drain work until the build settles", async () => {
    const server = makeServer();
    const executionId = "exec-abandoned";
    server.drainRegistry.beginWork(executionId);

    const { promise, settle } = deferred();
    server.trackAbandonedBuild(executionId, promise);

    const endWork = vi.spyOn(server.drainRegistry, "endWork");
    server.endWorkForExecution(executionId);
    await flush();

    // The build is still live, so the execution stays registered as work.
    expect(endWork).not.toHaveBeenCalled();

    settle();
    await flush();

    expect(endWork).toHaveBeenCalledWith(executionId);
    expect(server.abandonedBuilds.size).toBe(0);
  });

  test("ends drain work immediately when no build was abandoned", () => {
    const server = makeServer();
    const executionId = "exec-normal";
    server.drainRegistry.beginWork(executionId);

    const endWork = vi.spyOn(server.drainRegistry, "endWork");
    server.endWorkForExecution(executionId);

    expect(endWork).toHaveBeenCalledWith(executionId);
  });

  test("releases the execution when the abandoned build settles by failing", async () => {
    const server = makeServer();
    const executionId = "exec-failed";
    server.drainRegistry.beginWork(executionId);

    let fail: (error: Error) => void = () => {};
    const build = new Promise<void>((_resolve, reject) => {
      fail = reject;
    });
    server.trackAbandonedBuild(executionId, build);
    // The build's own consumer is gone, so the rejection must not surface as
    // unhandled.
    build.catch(() => {});

    const endWork = vi.spyOn(server.drainRegistry, "endWork");
    server.endWorkForExecution(executionId);
    await flush();
    expect(endWork).not.toHaveBeenCalled();

    fail(new Error("builder failed"));
    await flush();

    expect(endWork).toHaveBeenCalledWith(executionId);
    expect(server.abandonedBuilds.size).toBe(0);
  });

  test("takes the pod out of service when the build never settles", async () => {
    vi.stubEnv("RUNNER_ABANDONED_BUILD_GRACE", "0.01");
    const server = makeServer();
    const exit = vi
      .spyOn(server, "exitForUnsettledBuild")
      .mockImplementation(() => {});

    server.trackAbandonedBuild("exec-wedged", new Promise<void>(() => {}));
    await flush(30);

    expect(exit).toHaveBeenCalledWith("exec-wedged");
  });

  test("stays in service when the build settles inside the grace period", async () => {
    vi.stubEnv("RUNNER_ABANDONED_BUILD_GRACE", "0.05");
    const server = makeServer();
    const exit = vi
      .spyOn(server, "exitForUnsettledBuild")
      .mockImplementation(() => {});

    const { promise, settle } = deferred();
    server.trackAbandonedBuild("exec-recovered", promise);
    settle();
    await flush(80);

    expect(exit).not.toHaveBeenCalled();
  });
});

describe("a drain during a build that ignores the signal", () => {
  test("releases the execution as cancelled and keeps the live build owned", async () => {
    vi.stubEnv("RUNNER_ABANDONED_BUILD_GRACE", "60");
    const server = makeServer() as AerPrivates & {
      chunkSeq: Map<string, number>;
      durableAckSenders: Map<string, unknown>;
      ownerCallbackUrl: Map<string, string>;
      sendStreamChunk: ReturnType<typeof vi.fn>;
      reportCallback: ReturnType<typeof vi.fn>;
      doHandleExecute: (request: ExecuteRequest) => Promise<unknown>;
    };
    server.chunkSeq = new Map();
    server.durableAckSenders = new Map();
    server.ownerCallbackUrl = new Map();
    server.sendStreamChunk = vi.fn().mockResolvedValue(undefined);
    server.reportCallback = vi.fn().mockResolvedValue(undefined);
    vi.spyOn(server, "exitForUnsettledBuild").mockImplementation(() => {});

    const executionId = "exec-stalled-build";
    const entered = deferred();
    server.runtime = {
      buildGraph: () => {
        entered.settle();
        return new Promise<void>(() => {});
      },
    };
    server.drainRegistry.beginWork(executionId);

    const pending = server.doHandleExecute({
      execution_id: executionId,
      message: "hi",
      platform_api_url: "http://oe:8000",
    } as ExecuteRequest);
    await entered.promise;
    server.drainRegistry.apply({
      request_id: "req-drain-build",
      execution_id: executionId,
      reason: "execution_cancelled",
      deadline_at_ms: Date.now() + 5000,
    });

    const outcome = await Promise.race([
      pending,
      flush(1000).then(() => "still waiting on the build"),
    ]);

    expect(outcome).toEqual({ status: "cancelled" });
    expect(server.abandonedBuilds.has(executionId)).toBe(true);
    expect(
      server.sendStreamChunk.mock.calls.filter((call) => call[2] === "error"),
    ).toHaveLength(0);
    expect(server.reportCallback).not.toHaveBeenCalled();
  });
});

describe("buildGraphForInvocation", () => {
  test("a drain releases the caller, keeps the work owned, and recovers on settlement", async () => {
    vi.stubEnv("RUNNER_ABANDONED_BUILD_GRACE", "60");
    const server = makeServer();
    const executionId = "exec-1";
    server.drainRegistry.beginWork(executionId);

    const { promise, settle } = deferred();
    server.runtime = { buildGraph: () => promise };
    const exit = vi
      .spyOn(server, "exitForUnsettledBuild")
      .mockImplementation(() => {});

    const drain = new AbortController();
    const pending = server.buildGraphForInvocation(
      executionId,
      {},
      {},
      drain.signal,
    );
    drain.abort(DRAIN_ABORT_REASON);
    await expect(pending).rejects.toThrow(/drained/);

    // The live build is now owned, so ending the request cannot report the
    // execution idle while author code runs.
    expect(server.abandonedBuilds.has(executionId)).toBe(true);
    const endWork = vi.spyOn(server.drainRegistry, "endWork");
    server.endWorkForExecution(executionId);
    await flush();
    expect(endWork).not.toHaveBeenCalled();

    // Settlement releases both, and the pod keeps serving.
    settle();
    await flush();
    expect(endWork).toHaveBeenCalledWith(executionId);
    expect(server.abandonedBuilds.size).toBe(0);
    expect(exit).not.toHaveBeenCalled();
  });

  test("leaves a global agent alone: no build, no tracking", async () => {
    const server = makeServer();
    server.runtime = { buildGraph: async () => undefined };

    await expect(
      server.buildGraphForInvocation(
        "exec-global",
        {},
        {},
        new AbortController().signal,
      ),
    ).resolves.toBeUndefined();
    expect(server.abandonedBuilds.size).toBe(0);
  });
});

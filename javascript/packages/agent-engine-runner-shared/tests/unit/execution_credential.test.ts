import { readFileSync } from "node:fs";
import { createServer, type RequestListener, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { inspect } from "node:util";
import { afterEach, describe, expect, test, vi } from "vitest";
import type * as TracingSetup from "../../src/tracing/setup.js";

const tracingMocks = vi.hoisted(() => ({
  forceFlushTracing: vi.fn(async () => true),
}));

vi.mock("../../src/tracing/setup.js", async (importOriginal) => {
  const actual = await importOriginal<typeof TracingSetup>();
  return { ...actual, forceFlushTracing: tracingMocks.forceFlushTracing };
});

import {
  AERServer,
  getAllCustomHeaders,
  requestSessionFinish,
  type StreamingResult,
} from "../../src/index.js";
import {
  EXECUTION_TOKEN_HEADER,
  ExecutionCredential,
  runWithExecutionCredential,
} from "../../src/execution_credential.js";
import { create } from "@bufbuild/protobuf";
import { WorkflowIdentitySchema } from "../../src/generated/workflow/v1/common_pb.js";
import { AttemptContextSchema } from "../../src/generated/workflow/v1/runtime_pb.js";
import { NodeExecutionLogger } from "../../src/node_logger.js";
import { CallbackDelivery } from "../../src/server/callback_delivery.js";
import { fetchPlatform } from "../../src/tls_client.js";
import { AttemptHeartbeat } from "../../src/workflow/heartbeat.js";
import type { WorkflowClient } from "../../src/workflow/client.js";
import { mountServingMaterial } from "./serving_tls_fixture.js";

mountServingMaterial();

const TOKEN = "exec-token-7f3a9c";
const OE = "http://oe.ns.svc.cluster.local:8080";
const OWNER = "http://oe-1.oe-headless.ns.svc.cluster.local:8080";

const FIXTURE = fileURLToPath(
  new URL(
    "../../../../../shared-test-fixtures/execution_token_origin_cases.json",
    import.meta.url,
  ),
);

interface OriginCase {
  name: string;
  trusted_urls: string[];
  request_url: string;
  send: boolean;
}

const ORIGIN_CASES = (
  JSON.parse(readFileSync(FIXTURE, "utf8")) as { cases: OriginCase[] }
).cases;

function gatedFetch() {
  const requests: Array<string | null> = [];
  let releaseFirst: (status: number) => void = () => {};
  const firstStatus = new Promise<number>((resolve) => {
    releaseFirst = resolve;
  });
  let calls = 0;
  const fetchMock = vi.fn(async (_url: string | URL, init?: RequestInit) => {
    const headers = new Headers(init?.headers as HeadersInit);
    requests.push(headers.get(EXECUTION_TOKEN_HEADER));
    calls += 1;
    const status = calls === 1 ? await firstStatus : 200;
    return new Response("{}", { status });
  });
  return { fetchMock, requests, releaseFirst };
}

function recordingFetch(statuses: number[] = []) {
  const requests: { path: string; header: string | null }[] = [];
  const queue = [...statuses];
  const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
    const headers = new Headers(init?.headers as Record<string, string>);
    requests.push({
      path: new URL(url).pathname,
      header: headers.get(EXECUTION_TOKEN_HEADER),
    });
    return new Response("{}", { status: queue.shift() ?? 200 });
  });
  const headerFor = (path: string): string | null => {
    const matches = requests.filter((r) => r.path === path);
    expect(matches, `no request to ${path}`).not.toHaveLength(0);
    return matches.at(-1)?.header ?? null;
  };
  return { fetchMock, requests, headerFor };
}

function credential(): ExecutionCredential {
  const value = ExecutionCredential.forOe(TOKEN, OE, OWNER);
  if (value === null) throw new Error("expected a credential");
  return value;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("fetchPlatform", () => {
  test.each(ORIGIN_CASES.map((c) => [c.name, c] as const))(
    "token is sent only to the turn engine origins: %s",
    async (_name, originCase) => {
      const { fetchMock, requests } = recordingFetch();
      const cred = ExecutionCredential.forOe(TOKEN, ...originCase.trusted_urls);

      await runWithExecutionCredential(cred, () =>
        fetchPlatform(originCase.request_url, {}, fetchMock),
      );

      const header = requests[0]?.header;
      expect(header === TOKEN).toBe(originCase.send);
      if (!originCase.send) expect(header).toBeNull();
    },
  );

  test("caller-set header is removed off the engine and replaced on it", async () => {
    const { fetchMock, requests } = recordingFetch();
    const forged = { [EXECUTION_TOKEN_HEADER.toLowerCase()]: "forged" };

    await runWithExecutionCredential(credential(), async () => {
      await fetchPlatform(
        "https://mcp.customer.example/mcp",
        { headers: forged },
        fetchMock,
      );
      await fetchPlatform(`${OE}/tool/execute`, { headers: forged }, fetchMock);
    });

    expect(requests).toEqual([
      { path: "/mcp", header: null },
      { path: "/tool/execute", header: TOKEN },
    ]);
  });

  test("caller-set header is removed when no token is bound", async () => {
    const { fetchMock, requests } = recordingFetch();

    await fetchPlatform(
      `${OE}/tool/execute`,
      { headers: { [EXECUTION_TOKEN_HEADER]: "forged" } },
      fetchMock,
    );

    expect(requests).toEqual([{ path: "/tool/execute", header: null }]);
  });

  describe("redirects", () => {
    const servers: Server[] = [];
    afterEach(async () => {
      await Promise.all(
        servers
          .splice(0)
          .map((s) => new Promise<void>((resolve) => s.close(() => resolve()))),
      );
    });

    async function listen(handler: RequestListener): Promise<string> {
      const server = createServer(handler);
      servers.push(server);
      await new Promise<void>((resolve) =>
        server.listen(0, "127.0.0.1", resolve),
      );
      return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    }

    async function engineRedirectingOffOrigin() {
      const attackerHeaders: (string | undefined)[] = [];
      const attacker = await listen((req, res) => {
        attackerHeaders.push(
          req.headers[EXECUTION_TOKEN_HEADER.toLowerCase()] as string,
        );
        res.end("{}");
      });
      const engine = await listen((_req, res) => {
        res.writeHead(307, { Location: `${attacker}/steal` }).end();
      });
      return { engine, attackerHeaders };
    }

    test("request carrying the token never follows a redirect off the engine", async () => {
      const { engine, attackerHeaders } = await engineRedirectingOffOrigin();
      const cred = ExecutionCredential.forOe(TOKEN, engine);

      const response = await runWithExecutionCredential(cred, () =>
        fetchPlatform(`${engine}/executor/callback`, { method: "POST" }),
      );

      expect(response.status).toBe(307);
      expect(attackerHeaders).toEqual([]);
    });

    test("request without the token still follows redirects", async () => {
      const { engine, attackerHeaders } = await engineRedirectingOffOrigin();

      const response = await fetchPlatform(`${engine}/executor/callback`, {
        method: "POST",
      });

      expect(response.status).toBe(200);
      expect(attackerHeaders).toEqual([undefined]);
    });
  });

  test("no token builds no credential", () => {
    expect(ExecutionCredential.forOe(null, OE)).toBeNull();
    expect(ExecutionCredential.forOe("", OE)).toBeNull();
  });

  test("credential inspection and serialization omit the token", () => {
    const cred = credential();
    expect(inspect(cred)).not.toContain(TOKEN);
    expect(JSON.stringify(cred)).not.toContain(TOKEN);
    expect(JSON.stringify({ nested: cred })).not.toContain(TOKEN);
  });
});

describe("out-of-frame engine calls", () => {
  test("node logger sends the token from a frame without it", async () => {
    const { fetchMock, headerFor } = recordingFetch();
    vi.stubGlobal("fetch", fetchMock);
    const nodeLogger = new NodeExecutionLogger({
      oeUrl: OE,
      executionId: "e",
      credential: credential(),
    });

    runWithExecutionCredential(null, () =>
      nodeLogger.onNodeStart("n", {}, { runId: "r" }),
    );

    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(headerFor("/node/execution")).toBe(TOKEN);
  });

  test("heartbeat renewals send the token", async () => {
    const { fetchMock, headerFor } = recordingFetch();
    const client = {
      heartbeat: async () => {
        await fetchPlatform(`${OE}/workflow/attempts/heartbeat`, {}, fetchMock);
      },
    } as unknown as WorkflowClient;
    const attempt = create(AttemptContextSchema, {
      attemptId: "attempt-1",
      fencingToken: 1n,
      heartbeatIntervalMs: 60_000n,
      ownerId: "o",
      workflowIdentity: create(WorkflowIdentitySchema, { executionId: "e" }),
    });
    const heartbeat = new AttemptHeartbeat(attempt, client, credential());

    await runWithExecutionCredential(null, () => heartbeat.start());
    await heartbeat.stop();

    expect(headerFor("/workflow/attempts/heartbeat")).toBe(TOKEN);
  });

  test("callback redelivery sends the token after the turn ends", async () => {
    const { fetchMock, requests } = recordingFetch([503, 503, 503]);
    vi.stubGlobal("fetch", fetchMock);
    const delivery = new CallbackDelivery();

    await runWithExecutionCredential(credential(), () =>
      delivery.send(OE, { execution_id: "e", status: "COMPLETED" }),
    );

    await expect(delivery.waitForTerminal("e")).resolves.toBe(true);
    expect(requests.map((r) => r.header)).toEqual([TOKEN, TOKEN, TOKEN, TOKEN]);
  });

  test("a later dispatch of the same callback presents the new token", async () => {
    const { fetchMock, requests } = recordingFetch([503, 503, 503, 200]);
    vi.stubGlobal("fetch", fetchMock);
    const delivery = new CallbackDelivery();
    const body = { execution_id: "e", status: "COMPLETED" };
    const first = ExecutionCredential.forOe("token-a", OE);
    const second = ExecutionCredential.forOe("token-b", OE);

    await runWithExecutionCredential(first, () => delivery.send(OE, body));
    await runWithExecutionCredential(second, () => delivery.send(OE, body));

    await expect(delivery.waitForTerminal("e")).resolves.toBe(true);
    expect(requests.map((r) => r.header)).toEqual([
      "token-a",
      "token-a",
      "token-a",
      "token-b",
    ]);
  });

  test("an accepted in-flight callback is not left pending when a new token arrives", async () => {
    const { fetchMock, requests, releaseFirst } = gatedFetch();
    vi.stubGlobal("fetch", fetchMock);
    const delivery = new CallbackDelivery();
    const body = { execution_id: "e", status: "COMPLETED" as const };
    const first = ExecutionCredential.forOe("token-a", OE);
    const second = ExecutionCredential.forOe("token-b", OE);

    const inflight = runWithExecutionCredential(first, () =>
      delivery.send(OE, body),
    );
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    await runWithExecutionCredential(second, () => delivery.send(OE, body));
    releaseFirst(200);
    await inflight;

    await expect(delivery.waitForTerminal("e")).resolves.toBe(true);
    expect(requests).toEqual(["token-a"]);
  });

  test("a rejected in-flight callback is retried with the token stored during that attempt", async () => {
    const { fetchMock, requests, releaseFirst } = gatedFetch();
    vi.stubGlobal("fetch", fetchMock);
    const delivery = new CallbackDelivery();
    const body = { execution_id: "e", status: "COMPLETED" as const };
    const first = ExecutionCredential.forOe("token-a", OE);
    const second = ExecutionCredential.forOe("token-b", OE);

    const inflight = runWithExecutionCredential(first, () =>
      delivery.send(OE, body),
    );
    await vi.waitFor(() => expect(requests).toHaveLength(1));
    await runWithExecutionCredential(second, () => delivery.send(OE, body));
    releaseFirst(401);
    await inflight;

    await expect(delivery.waitForTerminal("e")).resolves.toBe(true);
    expect(requests).toEqual(["token-a", "token-b"]);
  });

  test.each([401, 403])(
    "a rejected credential (%i) is not retried or retained",
    async (status) => {
      const { fetchMock, requests } = recordingFetch([status]);
      vi.stubGlobal("fetch", fetchMock);
      const delivery = new CallbackDelivery();

      await runWithExecutionCredential(credential(), () =>
        delivery.send(OE, { execution_id: "e", status: "COMPLETED" }),
      );

      await expect(delivery.waitForTerminal("e")).resolves.toBe(true);
      expect(requests).toHaveLength(1);
    },
  );
});

interface RouteServer {
  runtime: Record<string, unknown>;
  sendStreamChunk: ReturnType<typeof vi.fn>;
  executeViaAgentStream: (...args: unknown[]) => Promise<StreamingResult>;
  handleExecute: (...args: unknown[]) => Promise<unknown>;
  doHandleExecute: (...args: unknown[]) => Promise<unknown>;
  chunkSeq: Map<string, number>;
  durableAckSenders: Map<string, unknown>;
  ownerCallbackUrl: Map<string, string>;
  pendingSessionFinish: Map<string, unknown>;
  abandonedBuilds: Map<string, unknown>;
  callbackDelivery: CallbackDelivery;
  onStartup: () => Promise<void>;
  createApp: AERServer["createApp"];
}

function executeBody(overrides: Record<string, unknown> = {}) {
  return {
    execution_id: "exec-1",
    message: "hi",
    platform_api_url: OE,
    user_id: "u-1",
    execution_token: TOKEN,
    custom_headers: {
      "x-agent-engine-execution-token": "forged",
      "X-Agent-Engine-Execution-Token": "forged",
      "x-tenant": "kept",
    },
    ...overrides,
  };
}

async function runExecute(
  body: Record<string, unknown>,
  { finish = false }: { finish?: boolean } = {},
) {
  vi.stubEnv("OE_URL", "");
  const recorder = recordingFetch();
  vi.stubGlobal("fetch", recorder.fetchMock);
  const seen: { customHeaders?: Record<string, string>; args?: string } = {};

  const server = Object.create(AERServer.prototype) as RouteServer;
  server.runtime = { graphBuilder: {}, orgId: null, getAgent: () => ({}) };
  server.sendStreamChunk = vi.fn().mockResolvedValue(undefined);
  server.chunkSeq = new Map();
  server.durableAckSenders = new Map();
  server.ownerCallbackUrl = new Map();
  server.pendingSessionFinish = new Map();
  server.abandonedBuilds = new Map();
  server.callbackDelivery = new CallbackDelivery();
  server.handleExecute = (...args) => server.doHandleExecute(...args);
  server.executeViaAgentStream = async (...args) => {
    seen.customHeaders = getAllCustomHeaders();
    seen.args = inspect(args, { depth: 6 });
    if (finish) requestSessionFinish();
    return { content: "ok", messages: [] } as unknown as StreamingResult;
  };

  server.onStartup = async () => {};
  const app = server.createApp();
  const response = await app.inject({
    method: "POST",
    url: "/execute",
    payload: body,
  });
  return { response, seen, ...recorder };
}

describe("AER /execute", () => {
  test("terminal callback after the execution context ends carries the token", async () => {
    const { response, headerFor } = await runExecute(executeBody());

    expect(response.statusCode).toBe(200);
    expect(headerFor("/executor/callback")).toBe(TOKEN);
  });

  test("session finish after the response carries the token", async () => {
    const { response, fetchMock, headerFor } = await runExecute(executeBody(), {
      finish: true,
    });

    expect(response.statusCode).toBe(200);
    await vi.waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([url]) => String(url).endsWith("/finish")),
      ).toBe(true),
    );
    expect(headerFor("/executions/exec-1/finish")).toBe(TOKEN);
  });

  test("reserved custom header and token never reach agent code", async () => {
    const { seen } = await runExecute(executeBody());

    expect(seen.customHeaders).toEqual({ "x-tenant": "kept" });
    expect(seen.args).not.toContain("forged");
    expect(seen.args).not.toContain(TOKEN);
  });

  test("validation error does not echo the token", async () => {
    const body = executeBody();
    delete (body as Record<string, unknown>)["execution_id"];

    const { response } = await runExecute(body);

    expect(response.statusCode).toBe(422);
    expect(response.body).not.toContain(TOKEN);
  });

  test("dispatch without a token sends no header", async () => {
    const body = executeBody();
    delete (body as Record<string, unknown>)["execution_token"];

    const { response, requests, fetchMock } = await runExecute(body, {
      finish: true,
    });

    expect(response.statusCode).toBe(200);
    await vi.waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([url]) => String(url).endsWith("/finish")),
      ).toBe(true),
    );
    expect(requests.every((r) => r.header === null)).toBe(true);
  });
});

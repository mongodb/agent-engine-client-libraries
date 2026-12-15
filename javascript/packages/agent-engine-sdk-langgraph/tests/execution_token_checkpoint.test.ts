import { AIMessage } from "@langchain/core/messages";
import {
  END,
  MemorySaver,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import Fastify from "fastify";
import { afterEach, expect, test, vi } from "vitest";

const TOKEN = "exec-token-7f3a9c";
const OE_URL = "http://oe.test:8000";

interface ServerHarness {
  runtime: Record<string, unknown>;
  chunkSeq: Map<string, number>;
  ownerCallbackUrl: Map<string, string>;
  abandonedBuilds: Map<string, unknown>;
  durableAckSenders: Map<string, unknown>;
  sendStreamChunk: unknown;
  reportCallback: unknown;
  handleExecute: (request: unknown) => Promise<unknown>;
  registerRoutes(app: Fastify.FastifyInstance): void;
}

function makeServer(shared: { AERServer: unknown }, app: unknown) {
  const server = Object.create(
    (shared.AERServer as { prototype: object }).prototype,
  ) as ServerHarness;
  const graphApp = app as {
    getAgent(o: unknown): unknown;
    buildGraph(i: unknown, c: unknown): Promise<unknown>;
    usesPerInvocationBuild(): boolean;
  };
  server.runtime = {
    appName: "test-agent",
    appVersion: "1.0.0",
    memoryEnabled: false,
    graphBuilder: app,
    tools: {},
    toolDefinitions: {},
    getAgentConfig: () => ({ featureEnabled: () => false, mcp: undefined }),
    getMongodbUri: () => null,
    getCurrentUserId: () => null,
    getAgent: (opts: unknown) => graphApp.getAgent(opts),
    buildGraph: (input: unknown, ctx: unknown) =>
      graphApp.buildGraph(input, ctx),
    usesPerInvocationBuild: () => graphApp.usesPerInvocationBuild(),
  };
  server.chunkSeq = new Map();
  server.ownerCallbackUrl = new Map();
  server.abandonedBuilds = new Map();
  server.durableAckSenders = new Map();
  server.sendStreamChunk = vi.fn().mockResolvedValue(undefined);
  server.reportCallback = vi.fn().mockResolvedValue(undefined);
  server.handleExecute = (request: unknown) =>
    (
      server as unknown as { doHandleExecute(r: unknown): Promise<unknown> }
    ).doHandleExecute(request);
  return server;
}

function savedText(saver: MemorySaver): string {
  const decoder = new TextDecoder();
  const parts: string[] = [];
  const visit = (value: unknown): void => {
    if (value instanceof Uint8Array) parts.push(decoder.decode(value));
    else if (Array.isArray(value)) value.forEach(visit);
    else if (value && typeof value === "object")
      Object.values(value).forEach(visit);
    else if (typeof value === "string") parts.push(value);
  };
  visit(saver.storage);
  visit(saver.writes);
  return parts.join("\n");
}

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.resetModules();
});

test("the token is absent from the saved checkpoint and the restored state", async () => {
  vi.resetModules();
  vi.stubEnv("RUNNER_MODE", "aer");
  vi.stubEnv("OE_URL", OE_URL);
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response("{}", { status: 200 })),
  );
  const shared = await import("@mongodb-js/agent-engine-runner-shared");
  const { App } = await import("../src/runtime.js");

  const saver = new MemorySaver();
  const restoredStates: string[] = [];
  const app = new App({ appName: "test-agent" });
  app.entrypoint(() =>
    new StateGraph(MessagesAnnotation)
      .addNode("respond", (state) => {
        restoredStates.push(JSON.stringify(state));
        return { messages: [new AIMessage({ content: "ok" })] };
      })
      .addEdge(START, "respond")
      .addEdge("respond", END)
      .compile({ checkpointer: saver }),
  );

  const fastify = Fastify();
  makeServer(shared, app).registerRoutes(fastify);
  await fastify.ready();
  const execute = (id: string, message: string) =>
    fastify.inject({
      method: "POST",
      url: "/execute",
      payload: {
        execution_id: id,
        session_id: "s1",
        message,
        platform_api_url: OE_URL,
        execution_token: TOKEN,
      },
    });

  expect((await execute("e1", "hi")).statusCode).toBe(200);
  const afterFirst = savedText(saver);
  expect((await execute("e2", "again")).statusCode).toBe(200);
  await fastify.close();

  expect(afterFirst).not.toBe("");
  expect(afterFirst).not.toContain(TOKEN);
  expect(savedText(saver)).not.toContain(TOKEN);
  expect(restoredStates).toHaveLength(2);
  expect(restoredStates[1]).toContain("hi");
  expect(restoredStates[1]).not.toContain(TOKEN);
}, 20000);

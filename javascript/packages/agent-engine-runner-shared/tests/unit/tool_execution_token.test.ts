/**
 * invariant: a tool pod presents the credential it was given, and only to its
 * engine. The pod holds it off the request object, out of custom headers, and
 * on callbacks whose origin is the engine. A dispatch with no token sends nothing.
 */

import { afterEach, describe, expect, test, vi } from "vitest";

import { RuntimeAgentConfig } from "../../src/agent_config.js";
import { getCurrentCustomHeaders } from "../../src/context.js";
import { EXECUTION_TOKEN_HEADER } from "../../src/execution_credential.js";
import {
  ToolPodExecuteRequestSchema,
  type ToolPodExecuteRequest,
} from "../../src/models.js";
import type { ITenantRuntime } from "../../src/server/base.js";
import { ToolServer } from "../../src/server/tool.js";
import { fetchPlatform } from "../../src/tls_client.js";

const TOKEN = "tool-scope-token";
const OE = "http://oe.ns.svc.cluster.local:8080";
const OTHER = "https://mcp.customer.example/mcp";

function runtimeFor(
  tool: (args: Record<string, unknown>) => unknown,
): ITenantRuntime {
  return {
    appName: "test",
    orgId: null,
    graphBuilder: null,
    tools: { my_tool: tool },
    toolDefinitions: {},
    getAgentConfig: () => new RuntimeAgentConfig(),
    getMongodbUri: () => null,
    getAgent: () => {
      throw new Error("unused");
    },
  };
}

function serverFor(tool: (args: Record<string, unknown>) => unknown) {
  return new ToolServer(runtimeFor(tool)) as unknown as {
    doHandleExecute: (
      request: ToolPodExecuteRequest,
    ) => Promise<{ status: string }>;
  };
}

function requestFor(
  extra: Partial<ToolPodExecuteRequest> = {},
): ToolPodExecuteRequest {
  return ToolPodExecuteRequestSchema.parse({
    execution_id: "exec-1",
    tool_name: "my_tool",
    arguments: {},
    session_id: "session-1",
    oe_url: OE,
    ...extra,
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  delete process.env["OE_URL"];
});

describe("tool execution token", () => {
  test("schema keeps the token for the server to read, and a missing field parses", () => {
    const parsed = ToolPodExecuteRequestSchema.parse({
      execution_id: "e",
      tool_name: "t",
      arguments: {},
      session_id: "s",
      execution_token: TOKEN,
    });
    expect(parsed.execution_token).toBe(TOKEN);

    const bare = ToolPodExecuteRequestSchema.parse({
      execution_id: "e",
      tool_name: "t",
      arguments: {},
      session_id: "s",
    });
    expect(bare.execution_token).toBeUndefined();
  });

  test("execute presents the token only to the engine", async () => {
    process.env["OE_URL"] = OE;
    const seen: Record<string, unknown> = {};
    const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers as Record<string, string>);
      seen[new URL(url).pathname] = headers.get(EXECUTION_TOKEN_HEADER);
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const request = requestFor({
      execution_token: TOKEN,
      custom_headers: {
        "X-Agent-Engine-Execution-Token": "forged",
        "x-tenant": "kept",
      },
    });
    const tool = async () => {
      seen["custom_headers"] = getCurrentCustomHeaders();
      seen["request_token"] = request.execution_token ?? null;
      await fetchPlatform(`${OE}/tool/result`, {});
      await fetchPlatform(OTHER, {});
      return "ok";
    };

    const response = await serverFor(tool).doHandleExecute(request);

    expect(response.status).toBe("success");
    expect(seen["/tool/result"]).toBe(TOKEN);
    expect(seen["/mcp"]).toBeNull();
    expect(seen["custom_headers"]).toEqual({ "x-tenant": "kept" });
    expect(seen["request_token"]).toBeNull();
    expect(request.execution_token).toBeUndefined();
  });

  test("execute without a token sends no header", async () => {
    process.env["OE_URL"] = OE;
    const seen: Array<string | null> = [];
    const fetchMock = vi.fn(async (_url: string | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers as Record<string, string>);
      seen.push(headers.get(EXECUTION_TOKEN_HEADER));
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const request = requestFor();
    const tool = async () => {
      await fetchPlatform(`${OE}/tool/result`, {
        headers: { [EXECUTION_TOKEN_HEADER]: "forged" },
      });
      return "ok";
    };

    const response = await serverFor(tool).doHandleExecute(request);

    expect(response.status).toBe("success");
    expect(seen).toEqual([null]);
  });
});

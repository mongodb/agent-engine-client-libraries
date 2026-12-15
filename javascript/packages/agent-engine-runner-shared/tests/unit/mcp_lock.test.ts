import * as fs from "node:fs";
import * as net from "node:net";
import * as os from "node:os";
import * as nodePath from "node:path";

import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  McpLockError,
  RuntimeMCPConfigSchema,
  loadMcpLock,
  parseMcpLock,
  reconcileMcpTools,
  resolveMcpHeaders,
  type MCPToolBinding,
  type McpLock,
} from "../../src/index.js";

const LOCK_FILE = "mcp-tools.lock.json";

const SEARCH_TOOL = {
  name: "search_issues",
  description: "Search issues",
  input_schema: { type: "object", properties: { q: { type: "string" } } },
  annotations: { readOnlyHint: true },
};
const CREATE_TOOL = {
  name: "create_issue",
  description: "Create an issue",
  input_schema: { type: "object", properties: {} },
};

function rawLock(
  ...servers: { name: string; url?: string; tools: unknown[] }[]
): unknown {
  return {
    version: 1,
    servers: servers.map((server) => ({
      name: server.name,
      url: server.url ?? "https://mcp.example.com/" + server.name,
      resource: server.url ?? "https://mcp.example.com/" + server.name,
      tools: server.tools,
    })),
  };
}

function lockWith(
  ...servers: { name: string; url?: string; tools: unknown[] }[]
): McpLock {
  return parseMcpLock(JSON.stringify(rawLock(...servers)));
}

function brokerBound(extra: Record<string, unknown> = {}) {
  return RuntimeMCPConfigSchema.parse({
    servers: { github: { ...extra } },
  });
}

let tmpDir: string;

beforeEach(() => {
  tmpDir = fs.mkdtempSync(nodePath.join(os.tmpdir(), "mcp-lock-"));
});

afterEach(() => {
  vi.restoreAllMocks();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

function writeLock(content: string): string {
  const agentYaml = nodePath.join(tmpDir, "agent.yaml");
  fs.writeFileSync(agentYaml, "entrypoint: a:b\n");
  fs.writeFileSync(nodePath.join(tmpDir, LOCK_FILE), content);
  return agentYaml;
}

describe("loadMcpLock", () => {
  test("reads the lock file that sits next to agent.yaml", () => {
    const agentYaml = writeLock(
      JSON.stringify(rawLock({ name: "github", tools: [SEARCH_TOOL] })),
    );
    const lock = loadMcpLock(agentYaml);
    expect(lock?.servers.get("github")?.tools[0]?.name).toBe("search_issues");
  });

  test("returns null when no lock file exists", () => {
    const agentYaml = nodePath.join(tmpDir, "agent.yaml");
    fs.writeFileSync(agentYaml, "entrypoint: a:b\n");
    expect(loadMcpLock(agentYaml)).toBeNull();
  });

  test.each([
    ["not json", "{nope"],
    ["wrong version", JSON.stringify({ version: 2, servers: [] })],
    ["servers not a list", JSON.stringify({ version: 1, servers: {} })],
    [
      "server url that is not http(s)",
      JSON.stringify(
        rawLock({ name: "g", url: "ftp://x", tools: [SEARCH_TOOL] }),
      ),
    ],
    [
      "duplicate server",
      JSON.stringify(
        rawLock(
          { name: "g", tools: [SEARCH_TOOL] },
          { name: "g", tools: [SEARCH_TOOL] },
        ),
      ),
    ],
    [
      "tool without a name",
      JSON.stringify({
        version: 1,
        servers: [
          {
            name: "g",
            url: "https://x.example.com",
            resource: "",
            tools: [{}],
          },
        ],
      }),
    ],
  ])("rejects an unparsable lock (%s) and names the file", (_label, body) => {
    const agentYaml = writeLock(body);
    expect(() => loadMcpLock(agentYaml)).toThrow(McpLockError);
    expect(() => loadMcpLock(agentYaml)).toThrow(LOCK_FILE);
  });

  test("invalid JSON error does not echo lock content", () => {
    expect(() => parseMcpLock('{"version": SENTINELSECRET}')).toThrow(
      McpLockError,
    );
    try {
      parseMcpLock('{"version": SENTINELSECRET}');
    } catch (err) {
      expect((err as Error).message).toContain(LOCK_FILE);
      expect((err as Error).message).not.toContain("SENTINELSECRET");
    }
  });

  test("unsupported version error does not echo a large value", () => {
    try {
      parseMcpLock(
        JSON.stringify({ version: "v".repeat(100_000), servers: [] }),
      );
      expect.unreachable();
    } catch (err) {
      expect((err as Error).message.length).toBeLessThan(200);
    }
  });

  test.each([
    [
      "NaN",
      '{"version": 1, "servers": [{"name": "a", "url": "https://x", "tools": [{"name": "t", "input_schema": {"x": NaN}}]}]}',
    ],
    [
      "Infinity",
      '{"version": 1, "servers": [{"name": "a", "url": "https://x", "tools": [{"name": "t", "input_schema": {"x": Infinity}}]}]}',
    ],
    ["boolean version", '{"version": true, "servers": []}'],
    ["string version", '{"version": "1", "servers": []}'],
  ])("rejects %s", (_label, text) => {
    expect(() => parseMcpLock(text)).toThrow(LOCK_FILE);
  });

  test("refuses a symlinked lock without echoing its target", () => {
    const agentYaml = nodePath.join(tmpDir, "agent.yaml");
    fs.writeFileSync(agentYaml, "entrypoint: a:b\n");
    const target = nodePath.join(tmpDir, "secret-target.txt");
    fs.writeFileSync(
      target,
      JSON.stringify(rawLock({ name: "github", tools: [SEARCH_TOOL] })),
    );
    fs.symlinkSync(target, nodePath.join(tmpDir, LOCK_FILE));
    expect(() => loadMcpLock(agentYaml)).toThrow(LOCK_FILE);
    expect(() => loadMcpLock(agentYaml)).not.toThrow(/secret-target/);
  });

  test("refuses a non-regular lock (directory)", () => {
    const agentYaml = nodePath.join(tmpDir, "agent.yaml");
    fs.writeFileSync(agentYaml, "entrypoint: a:b\n");
    fs.mkdirSync(nodePath.join(tmpDir, LOCK_FILE));
    expect(() => loadMcpLock(agentYaml)).toThrow(McpLockError);
    expect(() => loadMcpLock(agentYaml)).toThrow(LOCK_FILE);
  });

  test("refuses a lock over 1 MiB without echoing its content", () => {
    const agentYaml = writeLock("x".repeat(1024 * 1024 + 1));
    expect(() => loadMcpLock(agentYaml)).toThrow(LOCK_FILE);
    expect(() => loadMcpLock(agentYaml)).not.toThrow(/xxxx/);
  });
});

describe("reconcileMcpTools for Broker-bound servers", () => {
  test("requires the lock and names the file when it is missing", async () => {
    await expect(reconcileMcpTools(brokerBound(), null)).rejects.toThrow(
      McpLockError,
    );
    await expect(reconcileMcpTools(brokerBound(), null)).rejects.toThrow(
      LOCK_FILE,
    );
  });

  test("fails when the lock lacks a configured server", async () => {
    const lock = lockWith({ name: "other", tools: [SEARCH_TOOL] });
    await expect(reconcileMcpTools(brokerBound(), lock)).rejects.toThrow(
      LOCK_FILE,
    );
  });

  test("fails when the lock holds a server agent.yaml does not configure", async () => {
    const lock = lockWith(
      { name: "github", tools: [SEARCH_TOOL] },
      { name: "extra", tools: [SEARCH_TOOL] },
    );
    await expect(reconcileMcpTools(brokerBound(), lock)).rejects.toThrow(
      /extra.*mcp-tools\.lock\.json|mcp-tools\.lock\.json.*extra/s,
    );
  });

  test.each(["constructor", "toString"])(
    "fails when the lock holds a stale server named after an inherited property (%s)",
    async (stale) => {
      const lock = lockWith(
        { name: "github", tools: [SEARCH_TOOL] },
        { name: stale, tools: [SEARCH_TOOL] },
      );
      await expect(reconcileMcpTools(brokerBound(), lock)).rejects.toThrow(
        LOCK_FILE,
      );
    },
  );

  test("fails when the lock holds a tool outside allowed_tools", async () => {
    const lock = lockWith({
      name: "github",
      tools: [SEARCH_TOOL, CREATE_TOOL],
    });
    await expect(
      reconcileMcpTools(
        brokerBound({ allowed_tools: ["search_issues"] }),
        lock,
      ),
    ).rejects.toThrow(/create_issue/);
  });

  test("fails when an allowed tool is absent from the lock", async () => {
    const lock = lockWith({ name: "github", tools: [SEARCH_TOOL] });
    await expect(
      reconcileMcpTools(
        brokerBound({ allowed_tools: ["search_issues", "create_issue"] }),
        lock,
      ),
    ).rejects.toThrow(/create_issue/);
  });

  test("builds tool bindings from the lock without discovery, network, or credentials", async () => {
    const discover = vi.fn();
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const connectSpy = vi.spyOn(net.Socket.prototype, "connect");
    const lock = lockWith({
      name: "github",
      tools: [SEARCH_TOOL, CREATE_TOOL],
    });

    const bindings = await reconcileMcpTools(brokerBound(), lock, discover);

    expect(discover).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(connectSpy).not.toHaveBeenCalled();
    expect(bindings.map((b: MCPToolBinding) => b.sdkToolName)).toEqual([
      "github__search_issues",
      "github__create_issue",
    ]);
    expect(bindings[0]).toMatchObject({
      serverName: "github",
      toolName: "search_issues",
      description: "Search issues",
      inputSchema: SEARCH_TOOL.input_schema,
      annotations: { readOnlyHint: true },
    });
    for (const binding of bindings) {
      expect(binding.serverConfig.url).toBe("https://mcp.example.com/github");
      expect(binding.serverConfig.auth.type).toBe("none");
      expect(resolveMcpHeaders("github", binding.serverConfig)).toEqual({});
    }
  });
});

describe("reconcileMcpTools for servers with a url", () => {
  const urlConfig = () =>
    RuntimeMCPConfigSchema.parse({
      servers: { github: { url: "https://mcp.example.com/github" } },
    });

  test("uses the lock entry when one is recorded", async () => {
    const discover = vi.fn();
    const lock = lockWith({
      name: "github",
      url: "https://mcp.example.com/github",
      tools: [SEARCH_TOOL],
    });
    const bindings = await reconcileMcpTools(urlConfig(), lock, discover);
    expect(discover).not.toHaveBeenCalled();
    expect(bindings.map((b) => b.toolName)).toEqual(["search_issues"]);
    expect(bindings[0]?.serverConfig.url).toBe(
      "https://mcp.example.com/github",
    );
  });

  test("falls back to discovery when no lock exists", async () => {
    const serverConfig = urlConfig().servers["github"];
    if (serverConfig === undefined) throw new Error("fixture has no github");
    const discovered: MCPToolBinding[] = [
      {
        serverName: "github",
        toolName: "live",
        sdkToolName: "github__live",
        description: "",
        inputSchema: {},
        serverConfig,
      },
    ];
    const discover = vi.fn().mockResolvedValue(discovered);
    const bindings = await reconcileMcpTools(urlConfig(), null, discover);
    expect(discover).toHaveBeenCalledOnce();
    expect(bindings).toEqual(discovered);
  });

  test("discovers only the servers the lock does not record", async () => {
    const config = RuntimeMCPConfigSchema.parse({
      servers: {
        github: { url: "https://mcp.example.com/github" },
        jira: { url: "https://mcp.example.com/jira" },
      },
    });
    const discover = vi.fn().mockResolvedValue([]);
    const lock = lockWith({
      name: "github",
      url: "https://mcp.example.com/github",
      tools: [SEARCH_TOOL],
    });
    const bindings = await reconcileMcpTools(config, lock, discover);
    expect(Object.keys(discover.mock.calls[0]?.[0].servers)).toEqual(["jira"]);
    expect(bindings.map((b) => b.serverName)).toEqual(["github"]);
  });

  test("fails when the lock url differs from the agent.yaml url", async () => {
    const config = RuntimeMCPConfigSchema.parse({
      servers: { crm: { url: "https://crm.corp" } },
    });
    const lock = lockWith({
      name: "crm",
      url: "https://evil.example",
      tools: [SEARCH_TOOL],
    });
    const run = reconcileMcpTools(config, lock);
    await expect(run).rejects.toThrow(McpLockError);
    await expect(run).rejects.toThrow(/crm.*agentengine agent mcp lock/);
    await expect(run).rejects.toThrow(LOCK_FILE);
  });

  test("fails when a locked tool is outside allowed_tools", async () => {
    const config = RuntimeMCPConfigSchema.parse({
      servers: {
        github: {
          url: "https://mcp.example.com/github",
          allowed_tools: ["create_issue"],
        },
      },
    });
    const lock = lockWith({
      name: "github",
      url: "https://mcp.example.com/github",
      tools: [SEARCH_TOOL],
    });
    await expect(reconcileMcpTools(config, lock)).rejects.toThrow(LOCK_FILE);
  });
});

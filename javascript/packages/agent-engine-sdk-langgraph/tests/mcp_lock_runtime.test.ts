import { createServer } from "node:http";
import type { Server } from "node:http";
import {
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import * as net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type * as RunnerSharedTs from "@mongodb-js/agent-engine-runner-shared";

import { App } from "../src/runtime.js";

const { discoverMcpToolsMock } = vi.hoisted(() => ({
  discoverMcpToolsMock: vi.fn(),
}));

vi.mock("@mongodb-js/agent-engine-runner-shared", async (importOriginal) => {
  const actual = await importOriginal<typeof RunnerSharedTs>();
  return { ...actual, discoverMcpTools: discoverMcpToolsMock };
});

const SENTINEL = "sentinel-mcp-token-7f3a91c2";

const TOOL = {
  name: "search_issues",
  description: "Search issues",
  input_schema: {
    type: "object",
    properties: { query: { type: "string" } },
    required: ["query"],
  },
};

function lockFor(name: string, url: string, tools: unknown[] = [TOOL]): string {
  return JSON.stringify({
    version: 1,
    servers: [{ name, url, resource: url, tools }],
  });
}

describe("App — MCP tools built from mcp-tools.lock.json", () => {
  let tmpDir: string;

  beforeEach(() => {
    discoverMcpToolsMock.mockReset();
    tmpDir = mkdtempSync(join(tmpdir(), "mcp-lock-runtime-"));
    vi.stubEnv("AGENTIC_AGENT_WORKDIR", tmpDir);
    vi.stubEnv("RUNNER_MODE", "aer");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
    rmSync(tmpDir, { recursive: true, force: true });
  });

  function writeAgentYaml(serverBody: string[]): void {
    writeFileSync(
      join(tmpDir, "agent.yaml"),
      [
        "entrypoint: mcp.agent:app",
        "mcp:",
        "  servers:",
        "    github:",
        ...serverBody.map((line) => `      ${line}`),
      ].join("\n"),
      "utf-8",
    );
  }

  function writeLock(body: string): void {
    writeFileSync(join(tmpDir, "mcp-tools.lock.json"), body, "utf-8");
  }

  it("registers a Broker-bound server's tools from the lock with no discovery or network", async () => {
    writeAgentYaml(["scopes: [repo]"]);
    writeLock(lockFor("github", "https://mcp.example.com/github"));
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const connectSpy = vi.spyOn(net.Socket.prototype, "connect");

    const app = new App({ appName: "Test Agent" });
    await app.ready();

    expect(discoverMcpToolsMock).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(connectSpy).not.toHaveBeenCalled();
    const def = app
      .getToolDefinitions()
      .find((tool) => tool.name === "github__search_issues");
    expect(def).toMatchObject({ remote: true, description: "Search issues" });
  });

  it("fails ready() naming the lock file when a Broker-bound server has no lock", async () => {
    writeAgentYaml(["scopes: [repo]"]);

    const app = new App({ appName: "Test Agent" });

    await expect(app.ready()).rejects.toThrow("mcp-tools.lock.json");
    expect(discoverMcpToolsMock).not.toHaveBeenCalled();
  });

  it("fails ready() when a locked tool is outside allowed_tools", async () => {
    writeAgentYaml(["allowed_tools: [create_issue]"]);
    writeLock(lockFor("github", "https://mcp.example.com/github"));

    const app = new App({ appName: "Test Agent" });

    await expect(app.ready()).rejects.toThrow("mcp-tools.lock.json");
  });

  it("uses a recorded lock entry for a server with a url instead of listing it", async () => {
    writeAgentYaml(["url: https://mcp.example.com/github"]);
    writeLock(lockFor("github", "https://mcp.example.com/github"));

    const app = new App({ appName: "Test Agent" });
    await app.ready();

    expect(discoverMcpToolsMock).not.toHaveBeenCalled();
    expect(
      app.getToolDefinitions().some((t) => t.name === "github__search_issues"),
    ).toBe(true);
  });

  it("lists a server with a url at startup when the lock has no entry for it", async () => {
    writeAgentYaml(["url: https://mcp.example.com/github"]);
    discoverMcpToolsMock.mockResolvedValue([]);

    const app = new App({ appName: "Test Agent" });
    await app.ready();

    expect(discoverMcpToolsMock).toHaveBeenCalledOnce();
  });

  describe("token isolation", () => {
    let platform: Server;
    let platformHits: number;

    beforeEach(async () => {
      platformHits = 0;
      platform = createServer((_req, res) => {
        platformHits++;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ access_token: SENTINEL }));
      });
      await new Promise<void>((resolve) =>
        platform.listen(0, "127.0.0.1", resolve),
      );
    });

    afterEach(() => {
      platform.close();
    });

    it("never contacts the token endpoint or leaves a token in env, files, tool state, or logs", async () => {
      const address = platform.address();
      if (address === null || typeof address === "string") {
        throw new Error("platform stand-in did not bind a port");
      }
      const platformUrl = `http://127.0.0.1:${address.port}`;
      vi.stubEnv("AGENTIC_PLATFORM_URL", platformUrl); // open-source-refs:ignore — env var name is the runtime contract
      vi.stubEnv("AGENTIC_API_URL", platformUrl);
      writeAgentYaml(["scopes: [repo]"]);
      writeLock(lockFor("github", platformUrl + "/github"));
      const envBefore = { ...process.env };
      const logged: string[] = [];
      const capture = (chunk: unknown): boolean => {
        logged.push(String(chunk));
        return true;
      };
      vi.spyOn(process.stdout, "write").mockImplementation(capture);
      vi.spyOn(process.stderr, "write").mockImplementation(capture);

      const app = new App({ appName: "Test Agent" });
      await app.ready();

      expect(platformHits).toBe(0);
      expect(process.env).toEqual(envBefore);
      expect(JSON.stringify(process.env)).not.toContain(SENTINEL);
      expect(JSON.stringify(app.getToolDefinitions())).not.toContain(SENTINEL);
      expect(JSON.stringify(app.getToolSchemas())).not.toContain(SENTINEL);
      expect(logged.join("")).not.toContain(SENTINEL);
      for (const file of readdirSync(tmpDir)) {
        expect(readFileSync(join(tmpDir, file), "utf-8")).not.toContain(
          SENTINEL,
        );
      }
    });
  });
});

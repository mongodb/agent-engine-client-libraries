import { afterEach, describe, expect, it, vi } from "vitest";

import {
  Memory,
  MemoryNotSupportedError,
} from "@mongodb-js/agent-engine-sdk-memory";

import {
  AppBoundCrudClient,
  AppBoundRuntime,
} from "../../src/memory_appbound.js";
import { runWithExecutionContext } from "../../src/context.js";

interface Recorded {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: unknown;
}

function stubFetch(json: unknown, status = 200): { calls: Recorded[] } {
  const calls: Recorded[] = [];
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    calls.push({
      url,
      method: init.method ?? "GET",
      headers: (init.headers as Record<string, string>) ?? {},
      body: typeof init.body === "string" ? JSON.parse(init.body) : null,
    });
    return new Response(JSON.stringify(json), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  });
  return { calls };
}

function withContext<T>(
  args: {
    oeUrl: string;
    executionId?: string;
    userId?: string;
    sessionId?: string;
    workspaceId?: string;
  },
  fn: () => T,
): T {
  return runWithExecutionContext(
    {
      executionId: args.executionId ?? "exec-1",
      wrapper: null,
      oeUrl: args.oeUrl,
      userId: args.userId ?? null,
      sessionId: args.sessionId ?? null,
      workspaceId: args.workspaceId ?? null,
    },
    fn,
  );
}

describe("AppBoundRuntime", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("requestContext reflects the ambient user/session", () => {
    const rt = new AppBoundRuntime();
    const ctx = withContext(
      { oeUrl: "http://oe.test", userId: "u1", sessionId: "s1" },
      () => rt.requestContext(),
    );
    expect(ctx).toEqual({ userId: "u1", sessionId: "s1" });
  });

  it("throws MemoryNotSupportedError when no OE_URL is in context", async () => {
    const rt = new AppBoundRuntime();
    await expect(rt.searchSemantic({ query: "q" })).rejects.toBeInstanceOf(
      MemoryNotSupportedError,
    );
  });

  it("forwards occurredAt on recordTurn as a UTC string", async () => {
    const { calls } = stubFetch({
      id: "t1",
      session_id: "s1",
      turn_seq: 1,
      acknowledged: true,
    });
    const rt = new AppBoundRuntime();
    await withContext({ oeUrl: "http://oe.test" }, () =>
      rt.recordTurn({
        role: "user",
        content: "hi",
        sessionId: "s1",
        userId: "u1",
        occurredAt: new Date("2024-03-01T10:30:00+01:00"),
      }),
    );
    expect(calls).toHaveLength(1);
    expect((calls[0].body as Record<string, unknown>).occurred_at).toBe(
      "2024-03-01T09:30:00.000Z",
    );
  });

  it("routes searchSemantic through the OE proxy with the execution-id header", async () => {
    const { calls } = stubFetch({ memories: [] });
    const rt = new AppBoundRuntime();
    await withContext(
      { oeUrl: "http://oe.test", executionId: "exec-42", userId: "u1" },
      () => rt.searchSemantic({ query: "q", userId: "u1" }),
    );
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/search");
    expect(calls[0].body).toMatchObject({
      type: "semantic",
      query: "q",
      user_id: "u1",
    });
    expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("exec-42");
    // Legacy name is dual-sent during the rename transition.
    expect(calls[0].headers["X-Agentic-Execution-Id"]).toBe("exec-42");
  });

  it("sends workspace identity under both names when present", async () => {
    const { calls } = stubFetch({ memories: [] });
    const rt = new AppBoundRuntime();
    await withContext(
      { oeUrl: "http://oe.test", executionId: "exec-42", workspaceId: "ws-7" },
      () => rt.searchSemantic({ query: "q" }),
    );
    expect(calls[0].headers["X-Agent-Engine-Agent-Id"]).toBe("ws-7");
    expect(calls[0].headers["X-Agentic-Agent-Id"]).toBe("ws-7");
  });

  it("routes discoverProcedures through the OE proxy and forwards includeHistory only when enabled", async () => {
    const { calls } = stubFetch({ memories: [] });
    const rt = new AppBoundRuntime();
    await withContext(
      { oeUrl: "http://oe.test", executionId: "exec-42", userId: "u1" },
      async () => {
        await rt.discoverProcedures({ query: "deploy", userId: "u1" });
        await rt.discoverProcedures({
          query: "deploy",
          userId: "u1",
          includeHistory: true,
        });
      },
    );
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/search");
    expect(
      "include_history" in (calls[0].body as Record<string, unknown>),
    ).toBe(false);
    expect((calls[1].body as Record<string, unknown>).include_history).toBe(
      true,
    );
  });
});

const CONTEXT_OK = {
  formatted_context: "ctx",
  metadata: { token_count: 0, memory_counts: {}, timing: {} },
};

describe("AppBoundRuntime buildContext maxTokens", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("forwards explicit maxTokens to the terminal OE body as max_tokens", async () => {
    const { calls } = stubFetch(CONTEXT_OK);
    const rt = new AppBoundRuntime();
    await withContext(
      { oeUrl: "http://oe.test", executionId: "exec-42", userId: "u1" },
      () =>
        rt.buildContext({
          query: "q",
          userId: "u1",
          topK: 10,
          maxTokens: 2048,
        }),
    );

    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/context");
    expect(calls[0].method).toBe("POST");
    expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("exec-42");
    // Legacy name is dual-sent during the rename transition.
    expect(calls[0].headers["X-Agentic-Execution-Id"]).toBe("exec-42");
    const body = calls[0].body as Record<string, unknown>;
    expect(body.max_tokens).toBe(2048);
    expect(body.top_k).toBe(10);
    expect(body.query).toBe("q");
    expect(body.user_id).toBe("u1");
  });

  it("omits max_tokens from the terminal OE body when maxTokens is absent", async () => {
    const { calls } = stubFetch(CONTEXT_OK);
    const rt = new AppBoundRuntime();
    await withContext(
      { oeUrl: "http://oe.test", executionId: "exec-42", userId: "u1" },
      () =>
        rt.buildContext({
          query: "q",
          userId: "u1",
          topK: 10,
        }),
    );

    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/context");
    const body = calls[0].body as Record<string, unknown>;
    expect("max_tokens" in body).toBe(false);
    expect(body.top_k).toBe(10);
    expect(body.query).toBe("q");
    expect(body.user_id).toBe("u1");
  });
});

describe("AppBoundCrudClient", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("creates a semantic memory through the OE proxy CRUD route", async () => {
    const { calls } = stubFetch({
      id: "1",
      label: "fav",
      has_embedding: true,
      acknowledged: true,
    });
    const client = new AppBoundCrudClient();
    const res = await withContext(
      { oeUrl: "http://oe.test", userId: "u1" },
      () => client.createSemantic({ label: "fav", text: "teal", userId: "u1" }),
    );
    expect(res.id).toBe("1");
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/semantic");
    expect(calls[0].body).toMatchObject({
      org_id: "",
      project_id: "",
      label: "fav",
    });
  });

  it("createCustom posts to the OE types route with the execution header", async () => {
    const { calls } = stubFetch(
      { id: "m1", type: "tickets", tags: {}, has_embedding: true },
      201,
    );
    const client = new AppBoundCrudClient();
    await withContext({ oeUrl: "http://oe.test", executionId: "ex-1" }, () =>
      client.createCustom({ memoryType: "tickets", content: "c" }),
    );
    expect(calls[0].url).toBe("http://oe.test/api/v1/memory/types/tickets");
    expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("ex-1");
    expect(calls[0].headers["X-Agentic-Execution-Id"]).toBe("ex-1");
    expect(calls[0].body).toEqual({ content: "c" });
  });

  it("retrieveCustom posts to the OE retrieve route", async () => {
    const { calls } = stubFetch({ results: [], count: 0 });
    const client = new AppBoundCrudClient();
    await withContext({ oeUrl: "http://oe.test" }, () =>
      client.retrieveCustom({ memoryType: "tickets", query: "q" }),
    );
    expect(calls[0].url).toBe(
      "http://oe.test/api/v1/memory/types/tickets/retrieve",
    );
    expect(calls[0].body).toEqual({ query: "q", top_k: 10 });
  });
});

describe("app-bound semantic history", () => {
  afterEach(() => vi.unstubAllGlobals());
  it("uses current execution identity through the public facade", async () => {
    const page = {
      entries: [
        {
          id: "old",
          memory_lineage_id: "lineage",
          version: 1,
          is_latest: false,
        },
      ],
      count: 1,
      next_cursor: "next",
    };
    const { calls } = stubFetch(page);
    await withContext(
      {
        oeUrl: "http://oe.test",
        executionId: "execution",
        userId: "ambient-user",
      },
      async () => {
        const memory = new Memory({
          runtime: new AppBoundRuntime(),
          client: new AppBoundCrudClient(),
        });
        expect(
          await memory.getSemanticHistory({
            memoryId: "latest",
            limit: 2,
            cursor: "opaque+cursor=",
          }),
        ).toEqual(page);
      },
    );
    const url = new URL(calls[0].url);
    expect(url.pathname).toBe("/api/v1/memory/semantic/latest/history");
    expect(url.searchParams.get("user_id")).toBe("ambient-user");
    expect(url.searchParams.get("cursor")).toBe("opaque+cursor=");
    expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("execution");
  });
});

describe("app-bound procedural history", () => {
  afterEach(() => vi.unstubAllGlobals());
  it("uses current execution identity through the public facade", async () => {
    const page = {
      entries: [
        {
          id: "old",
          memory_lineage_id: "lineage",
          version: 1,
          is_latest: false,
        },
      ],
      count: 1,
      next_cursor: "next",
    };
    const { calls } = stubFetch(page);
    await withContext(
      {
        oeUrl: "http://oe.test",
        executionId: "execution",
        userId: "ambient-user",
      },
      async () => {
        const memory = new Memory({
          runtime: new AppBoundRuntime(),
          client: new AppBoundCrudClient(),
        });
        expect(
          await memory.getProceduralHistory({
            memoryId: "latest",
            limit: 2,
            cursor: "opaque+cursor=",
          }),
        ).toEqual(page);
      },
    );
    const url = new URL(calls[0].url);
    expect(url.pathname).toBe("/api/v1/memory/procedural/latest/history");
    expect(url.searchParams.get("user_id")).toBe("ambient-user");
    expect(url.searchParams.get("cursor")).toBe("opaque+cursor=");
    expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("execution");
  });
});

describe.each([
  ["semantic", "withdrawSemantic"],
  ["procedural", "withdrawProcedural"],
] as const)("app-bound %s withdrawal", (kind, method) => {
  afterEach(() => vi.unstubAllGlobals());
  it.each([200, 403, 404])(
    "preserves ambient scope and response status %s",
    async (status) => {
      const result = {
        _id: "retired",
        memory_lineage_id: "lineage",
        version: 3,
        is_latest: false,
        lineage_status: "withdrawn",
        withdrawn_at: "2026-01-01T00:00:00Z",
        previous_version_id: "prior",
      };
      const { calls } = stubFetch(result, status);
      await withContext(
        {
          oeUrl: "http://oe.test",
          executionId: "execution",
          userId: "ambient-user",
        },
        async () => {
          const memory = new Memory({
            runtime: new AppBoundRuntime(),
            client: new AppBoundCrudClient(),
          });
          await expect(
            memory[method]({ memoryId: "latest", userId: "foreign" }),
          ).rejects.toThrow("ambient app-bound identity");
          await expect(
            memory.bind({ userId: "foreign" })[method]({ memoryId: "latest" }),
          ).rejects.toThrow("ambient app-bound identity");
          expect(calls).toHaveLength(0);
          const request = memory[method]({
            memoryId: "latest",
            ifVisibility: "shared",
          });
          if (status === 200) expect(await request).toEqual(result);
          else await expect(request).rejects.toMatchObject({ status });
        },
      );
      expect(calls[0].body).toMatchObject({
        user_id: "ambient-user",
        visibility: "shared",
      });
      const url = new URL(calls[0].url);
      expect(url.pathname).toBe(`/api/v1/memory/${kind}/latest/withdraw`);
      expect(url.searchParams.get("if_user_id")).toBe("ambient-user");
      expect(url.searchParams.get("if_visibility")).toBe("shared");
      expect(calls[0].headers["X-Agent-Engine-Execution-Id"]).toBe("execution");
    },
  );
});

import { describe, expect, it } from "vitest";
import { z } from "zod";
import { tool } from "@langchain/core/tools";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";

import type { Message } from "@mongodb-js/agent-engine-sdk";
import { AIMessage } from "@langchain/core/messages";
import { LangChainLLMAdapter } from "../src/llm_adapter.js";
import { SecureWrappedLLM } from "../src/secure_llm.js";
import { prepareProviderCall, prepareTools } from "../src/provider_call.js";

// The provider's reveal-block shape: a nested tool_reference pointing at a
// declared tool, not a flat name (Holly emits the nested form).
const reveal = {
  type: "tool_addition",
  tool: { type: "tool_reference", name: "lookup" },
} as const;

function systemMessage(content: Message["content"]): Message {
  return { role: "system", content } as Message;
}

describe("tool-reveal blocks reach only Anthropic clients", () => {
  it("never reaches a non-Anthropic client", () => {
    const prepared = prepareProviderCall(
      { _llmType: () => "openai" },
      [systemMessage([{ type: "text", text: "hi" }, reveal])],
      {},
    );

    expect(prepared.messages[0]?.content).toEqual([
      { type: "text", text: "hi" },
    ]);
  });

  it("drops a message left with only a reveal block", () => {
    const prepared = prepareProviderCall(
      { _llmType: () => "openai" },
      [systemMessage([reveal])],
      {},
    );

    expect(prepared.messages).toEqual([]);
  });

  it("does not strand an empty system message between other messages", () => {
    // ChatBedrock rejects "multiple non-consecutive system messages"; the
    // reveal-only system message must vanish rather than stay as "".
    const prepared = prepareProviderCall(
      { _llmType: () => "openai" },
      [
        systemMessage([{ type: "text", text: "rules" }]),
        { role: "user", content: [{ type: "text", text: "hi" }] } as Message,
        systemMessage([reveal]),
      ],
      {},
    );

    expect(prepared.messages.map((m) => m.getType())).toEqual([
      "system",
      "human",
    ]);
  });

  it("reaches an Anthropic client unchanged", () => {
    const prepared = prepareProviderCall(
      {
        _llmType: () => "anthropic",
        profile: { midConversationTools: true },
      },
      [systemMessage([reveal, { type: "text", text: "hi" }])],
      {},
    );

    const blocks = prepared.messages[0]?.content as Array<
      Record<string, unknown>
    >;
    expect(blocks).toContainEqual(reveal);
  });
});

// The payload-level check (declare-turn request body for a real ChatAnthropic)
// lives in the Python suite: @langchain/anthropic is not a dependency of this
// package, so these tests lock the exact dicts handed to bindTools instead.
describe("bound tools are shaped for the client", () => {
  const anthropic = { _llmType: () => "anthropic" };
  const parameters = {
    type: "object",
    properties: { country: { type: "string" } },
    required: ["country"],
  };
  const canonical = {
    name: "lookup",
    description: "Look up the capital of a country.",
    parameters,
    defer_loading: true,
  };

  it("replaces parameters with input_schema for Anthropic", () => {
    expect(prepareTools(anthropic, [canonical])).toEqual([
      {
        name: "lookup",
        description: "Look up the capital of a country.",
        input_schema: parameters,
        defer_loading: true,
      },
    ]);
  });

  it("keeps a tool that is not deferred untouched", () => {
    // The rewrite read name and parameters off every Anthropic-bound tool;
    // shapes that carry neither (a raw JSON-Schema dict names itself by
    // title) bound with a null name and an empty argument schema. The
    // client's own conversion binds them, so it gets them unchanged.
    const { defer_loading: _omitted, ...eager } = canonical;

    const [shaped] = prepareTools(anthropic, [eager]);

    expect(shaped).toBe(eager);
  });

  it("keeps a non-deferred raw JSON-Schema dict untouched", () => {
    const plain = {
      title: "lookup_capital",
      description: "Look up the capital of a country.",
      type: "object",
      properties: { country: { type: "string" } },
      required: ["country"],
    };

    const [shaped] = prepareTools(anthropic, [plain]);

    expect(shaped).toBe(plain);
  });

  it("gives other providers the canonical shape without the defer flag", () => {
    // defer_loading is meaningful only to an Anthropic client; on any other
    // transport the tool is eagerly visible regardless, and LangChain
    // forwards the field into the request, where OpenAI Chat Completions
    // rejects it as an unknown parameter.
    expect(prepareTools({ _llmType: () => "openai" }, [canonical])).toEqual([
      {
        name: "lookup",
        description: "Look up the capital of a country.",
        parameters,
      },
    ]);
  });

  it("strips the defer flag from a function-shaped tool for other providers", () => {
    // The secure wrapper emits {type, function, defer_loading}; the OpenAI
    // client forwards that dict verbatim, flag included.
    const [shaped] = prepareTools({ _llmType: () => "openai" }, [
      {
        type: "function",
        function: {
          name: "lookup",
          description: "Look up a capital.",
          parameters,
        },
        defer_loading: true,
      },
    ]);

    expect(shaped).not.toHaveProperty("defer_loading");
    expect(shaped).toEqual({
      type: "function",
      function: {
        name: "lookup",
        description: "Look up a capital.",
        parameters,
      },
    });
  });

  it("returns a tool without the defer flag as-is for other providers", () => {
    const { defer_loading: _omitted, ...eager } = canonical;

    const [shaped] = prepareTools({ _llmType: () => "openai" }, [eager]);

    expect(shaped).toBe(eager);
  });

  it("throws for a deferred tool without a description on Anthropic", () => {
    const { description: _omitted, ...bare } = canonical;

    expect(() => prepareTools(anthropic, [bare])).toThrow(
      /lookup.*description/,
    );
  });

  it("gives a deferred tool without parameters an empty object schema", () => {
    // parameters is optional on the canonical schema, and a dict without it
    // misses the Anthropic passthrough, which would silently drop the flag.
    const { parameters: _omitted, ...zeroArg } = canonical;

    const [shaped] = prepareTools(anthropic, [zeroArg]);

    expect(shaped).toEqual({
      name: "lookup",
      description: "Look up the capital of a country.",
      input_schema: { type: "object", properties: {} },
      defer_loading: true,
    });
  });

  it("keeps Anthropic tool options through the reshape", () => {
    // strict and cache_control were dropped by the reshape, silently turning
    // off strict schema adherence for a tool that had set it.
    const [shaped] = prepareTools(anthropic, [
      {
        ...canonical,
        strict: true,
        cache_control: { type: "ephemeral", ttl: "5m" },
      },
    ]);

    expect(shaped?.["strict"]).toBe(true);
    expect(shaped?.["cache_control"]).toEqual({ type: "ephemeral", ttl: "5m" });
    expect(shaped).not.toHaveProperty("parameters");
  });

  it("reads input_schema from a tool already in Anthropic shape", () => {
    const [shaped] = prepareTools(anthropic, [
      {
        name: "lookup",
        description: "Look up a capital.",
        input_schema: parameters,
        strict: true,
      },
    ]);

    expect(shaped?.["input_schema"]).toBe(parameters);
    expect(shaped?.["strict"]).toBe(true);
  });

  it("keeps Anthropic keys the reshape does not build on a deferred native tool", () => {
    // eager_input_streaming is a valid Anthropic tool option set by the
    // caller; rebuilding the dict from a fixed key list silently removed it
    // from the request. A deferred tool already in Anthropic shape forwards
    // verbatim with only the flag added.
    const [shaped] = prepareTools(anthropic, [
      {
        name: "lookup",
        description: "Look up a capital.",
        input_schema: parameters,
        eager_input_streaming: true,
        defer_loading: true,
      },
    ]);

    expect(shaped).toEqual({
      name: "lookup",
      description: "Look up a capital.",
      input_schema: parameters,
      eager_input_streaming: true,
      defer_loading: true,
    });
  });
});

describe("function-shaped tools from the secure wrapper", () => {
  const anthropic = { _llmType: () => "anthropic" };

  function boundBySecureWrapper(extras?: Record<string, unknown>) {
    const lookup = tool(async () => "ok", {
      name: "lookup",
      description: "Look up the capital of a country.",
      schema: z.object({ country: z.string() }),
      ...(extras ? { extras } : {}),
    });
    const inner = { bindTools: () => inner, model: "claude" };
    const wrapped = new SecureWrappedLLM(
      inner as unknown as BaseChatModel,
      () => null,
    );
    return (
      wrapped.bindTools([lookup]) as unknown as {
        boundTools: Record<string, never>[];
      }
    ).boundTools;
  }

  it("keeps defer_loading and drops the function wrapper for a deferred tool", () => {
    const bound = boundBySecureWrapper({ defer_loading: true });

    const [shaped] = prepareTools(anthropic, bound);

    expect(shaped).not.toHaveProperty("function");
    expect(shaped).not.toHaveProperty("type");
    expect(shaped).toMatchObject({
      name: "lookup",
      description: "Look up the capital of a country.",
      defer_loading: true,
    });
    expect(shaped?.["input_schema"]).toMatchObject({
      type: "object",
      properties: { country: { type: "string" } },
      required: ["country"],
    });
  });

  it("passes a non-deferred function-shaped tool through", () => {
    const bound = boundBySecureWrapper();

    const [shaped] = prepareTools(anthropic, bound);

    expect(shaped).toBe(bound[0]);
    expect(shaped).toHaveProperty("function");
  });
});

describe("reveal messages are placed after a user turn for Anthropic", () => {
  const anthropic = {
    _llmType: () => "anthropic",
    profile: { midConversationTools: true },
  };
  const capital = {
    type: "tool_addition",
    tool: { type: "tool_reference", name: "lookup_capital" },
  } as const;
  const msg = (role: string, content: Message["content"]): Message =>
    ({ role, content }) as Message;
  const types = (messages: readonly { type: string }[]) =>
    messages.map((m) => m.type);

  const conversation = (): Message[] => [
    msg("system", "You are helpful."),
    msg("user", "What is the symbol for gold?"),
    msg("assistant", "Au."),
    msg("system", [capital]),
    msg("user", "What is the capital of Veloria?"),
  ];

  it("moves a reveal that follows an assistant turn behind the user turn", () => {
    const prepared = prepareProviderCall(anthropic, conversation(), {});

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "ai",
      "human",
      "system",
    ]);
    expect(prepared.messages[4]?.content).toEqual([capital]);
  });

  it("keeps a reveal that already follows a user turn", () => {
    const prepared = prepareProviderCall(
      anthropic,
      [
        msg("system", "You are helpful."),
        msg("user", "hi"),
        msg("system", [capital]),
        msg("assistant", "ok"),
      ],
      {},
    );

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "system",
      "ai",
    ]);
  });

  it("moves a reveal behind a run of user-role messages", () => {
    const prepared = prepareProviderCall(
      anthropic,
      [
        msg("system", "You are helpful."),
        msg("user", "hi"),
        msg("assistant", "ok"),
        msg("system", [capital]),
        msg("user", "and now?"),
        msg("user", "really?"),
      ],
      {},
    );

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "ai",
      "human",
      "human",
      "system",
    ]);
  });

  it("moves a reveal that precedes a second user turn behind it", () => {
    // Before the user message that follows, not only after an assistant one,
    // the in-place system message fails: the provider requires an assistant
    // message or the end of the list after it.
    const prepared = prepareProviderCall(
      anthropic,
      [
        msg("system", "You are helpful."),
        msg("user", "hi"),
        msg("system", [capital]),
        msg("user", "and now?"),
      ],
      {},
    );

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "human",
      "system",
    ]);
  });

  it("moves consecutive reveals together behind the user turn", () => {
    // Only the last of a consecutive pair moved, stranding the first behind
    // the assistant turn, where the request fails at the provider.
    const population = {
      type: "tool_addition",
      tool: { type: "tool_reference", name: "lookup_population" },
    } as const;
    const prepared = prepareProviderCall(
      anthropic,
      [
        msg("system", "You are helpful."),
        msg("user", "What is the symbol for gold?"),
        msg("assistant", "Au."),
        msg("system", [capital]),
        msg("system", [population]),
        msg("user", "What is the capital of Veloria?"),
      ],
      {},
    );

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "ai",
      "human",
      "system",
      "system",
    ]);
    expect(prepared.messages[4]?.content).toEqual([capital]);
    expect(prepared.messages[5]?.content).toEqual([population]);
  });

  it("reorders only the request copy", () => {
    const original = conversation();
    const snapshot = JSON.stringify(original);

    prepareProviderCall(anthropic, original, {});

    expect(JSON.stringify(original)).toBe(snapshot);
  });

  it("leaves the response conversion untouched", async () => {
    const seen: string[][] = [];
    const llm = {
      _llmType: () => "anthropic",
      profile: { midConversationTools: true },
      invoke: async (sent: readonly { type: string }[]) => {
        seen.push(types(sent));
        return new AIMessage({ content: "Aster." });
      },
    };

    const response = await new LangChainLLMAdapter(llm as never).invoke(
      conversation(),
    );

    expect(seen[0]).toEqual(["system", "human", "ai", "human", "system"]);
    expect(response.content).toBe("Aster.");
  });

  it("still strips the reveal for a non-Anthropic client", () => {
    const prepared = prepareProviderCall(
      { _llmType: () => "openai" },
      conversation(),
      {},
    );

    expect(types(prepared.messages)).toEqual([
      "system",
      "human",
      "ai",
      "human",
    ]);
  });
});

describe("reveal capability is checked before the request is sent", () => {
  const sonnet5 = {
    _llmType: () => "anthropic",
    model: "claude-sonnet-5",
    profile: { midConversationTools: false },
  };
  // The cache module stamps a cache_control breakpoint on the leading system
  // message's last block; it is not part of the capability contract.
  const withoutCacheMarker = (
    content: unknown,
  ): Array<Record<string, unknown>> =>
    (content as Array<Record<string, unknown>>).map((block) =>
      Object.fromEntries(
        Object.entries(block).filter(([key]) => key !== "cache_control"),
      ),
    );

  it("throws for a model whose profile declines mid-conversation tools", () => {
    // Claude Sonnet 5 is the CLI default; the client appends the tool-change
    // beta headers without consulting the model, so the request failed at
    // the provider instead of here.
    expect(() =>
      prepareProviderCall(sonnet5, [systemMessage([reveal])], {}),
    ).toThrow(/claude-sonnet-5.*midConversationTools/);
  });

  it("throws when nothing declares the capability", () => {
    // An unknown model name resolves no profile, and a client without
    // profile machinery declares nothing: both failed at the provider.
    expect(() =>
      prepareProviderCall(
        { _llmType: () => "anthropic" },
        [systemMessage([reveal])],
        {},
      ),
    ).toThrow(/midConversationTools/);
  });

  it("does not check a request with no reveal blocks", () => {
    const prepared = prepareProviderCall(
      sonnet5,
      [systemMessage([{ type: "text", text: "hi" }])],
      {},
    );

    expect(withoutCacheMarker(prepared.messages[0]?.content)).toEqual([
      { type: "text", text: "hi" },
    ]);
  });

  it("lets a declared profile unlock a custom model name", () => {
    const prepared = prepareProviderCall(
      {
        _llmType: () => "anthropic",
        model: "my-alias",
        profile: { midConversationTools: true },
      },
      [systemMessage([reveal])],
      {},
    );

    expect(withoutCacheMarker(prepared.messages[0]?.content)).toContainEqual(
      reveal,
    );
  });
});

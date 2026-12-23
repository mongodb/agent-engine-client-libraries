/**
 * Apply the provider-specific shape of one LLM request.
 *
 * The adapter's normal work is provider-neutral: convert platform messages,
 * call the client, convert the response back. A provider can still require a
 * request shape that no earlier stage can express — a marker that has to sit on
 * one specific block, say, which a wrapped model loses long before the provider
 * call.
 *
 * Those rules live in one module per provider. The adapter calls
 * `prepareProviderCall` and never names a provider itself, so this dispatcher
 * is also the place a second provider would be wired in.
 */
import type { BaseMessage } from "@langchain/core/messages";

import type { JsonValue, Message } from "@mongodb-js/agent-engine-sdk";
import * as anthropicCache from "./anthropic_cache.js";
import { platformMessagesToLc } from "./messages.js";
import * as toolRevealBlocks from "./tool_reveal_blocks.js";

type ToolDict = Record<string, JsonValue>;

export interface PreparedCall {
  messages: BaseMessage[];
  kwargs: Readonly<Record<string, unknown>>;
}

/**
 * Return the bound-tool dicts in the shape `llm.bindTools` needs.
 *
 * Only a deferred tool is rewritten, into the Anthropic dict that keeps
 * `defer_loading` through the client's conversion. Every other tool is
 * returned unchanged on every provider: the Anthropic client's own conversion
 * already binds a raw JSON-Schema dict under its `title`, an OpenAI function
 * dict, and a native Anthropic declaration, and rewriting those breaks the
 * shapes it does not build itself. A non-Anthropic client gets the dicts
 * without `defer_loading`: the flag is inert there (the tool is eagerly
 * visible) and LangChain forwards it into requests whose tool schema
 * rejects it.
 *
 * Throws when a deferred tool has no description. Without one the Anthropic
 * conversion rebuilds the tool and drops the flag, so the tool would load
 * eagerly instead of deferring.
 */
export function prepareTools(
  llm: unknown,
  tools: readonly ToolDict[],
): ToolDict[] {
  if (!anthropicCache.matches(llm)) return tools.map(stripDeferLoading);
  return tools.map(anthropicTool);
}

/**
 * Copy `tool` without `defer_loading`, or return it unchanged when absent.
 *
 * The flag is meaningful only to an Anthropic client. On any other transport
 * the tool loads eagerly regardless, and LangChain forwards the field into
 * the provider request — on function-shaped dicts verbatim — where OpenAI
 * Chat Completions rejects it as an unknown parameter.
 */
function stripDeferLoading(tool: ToolDict): ToolDict {
  if (!("defer_loading" in tool)) return tool;
  const { defer_loading: _deferLoading, ...rest } = tool;
  return rest;
}

const ANTHROPIC_TOOL_OPTIONAL_KEYS = [
  "strict",
  "cache_control",
  "input_examples",
  "allowed_callers",
] as const;

const objectOrNull = (value: JsonValue | undefined): ToolDict | undefined =>
  value !== null &&
  value !== undefined &&
  typeof value === "object" &&
  !Array.isArray(value)
    ? (value as ToolDict)
    : undefined;

function anthropicTool(tool: ToolDict): ToolDict {
  if (tool["defer_loading"] !== true) return tool;
  if ("function" in tool) return deferredFunctionTool(tool);
  const description = tool["description"];
  if (typeof description !== "string" || description === "") {
    throw new Error(
      `Deferred tool ${JSON.stringify(tool["name"])} needs a description: ` +
        "a deferred tool on an Anthropic client must have one.",
    );
  }
  if (!("parameters" in tool) && objectOrNull(tool["input_schema"])) {
    // Already in Anthropic shape: forward it verbatim with the flag, so
    // Anthropic tool keys this module does not know about survive; only the
    // flag itself would be missing.
    return { ...tool, defer_loading: true };
  }
  // A tool already in Anthropic shape carries its arguments as input_schema;
  // parameters wins when both are present.
  const parameters =
    objectOrNull(tool["parameters"]) ?? objectOrNull(tool["input_schema"]);
  // A deferred tool with no declared arguments still needs an input_schema or
  // the conversion rebuilds it and drops the flag.
  const inputSchema: JsonValue = parameters ?? {
    type: "object",
    properties: {},
  };
  const shaped: ToolDict = {
    name: tool["name"] ?? null,
    description,
    input_schema: inputSchema,
  };
  // The client forwards these verbatim, so a tool that already set one keeps
  // it; everything else is dropped because the API rejects unknown keys.
  for (const key of ANTHROPIC_TOOL_OPTIONAL_KEYS) {
    const value = tool[key];
    if (value !== null && value !== undefined) shaped[key] = value;
  }
  shaped["defer_loading"] = true;
  return shaped;
}

/**
 * Convert a deferred OpenAI-shaped tool to the Anthropic dict.
 *
 * The secure wrapper's `bindTools` serializes a LangChain tool as
 * `{type, function: {name, description, parameters}}` with `defer_loading` on the
 * outer object. The Anthropic client rebuilds a tool from `function` and drops
 * the flag, so the model would see the tool before it is revealed.
 */
function deferredFunctionTool(tool: ToolDict): ToolDict {
  const fn = tool["function"];
  if (fn === null || typeof fn !== "object" || Array.isArray(fn)) return tool;
  const spec = fn as ToolDict;
  return anthropicTool({
    ...spec,
    defer_loading: true,
  });
}

/**
 * Return the provider's request shape for one call.
 *
 * The caller's `kwargs` are never mutated, and a provider with no rules here
 * gets them back unchanged.
 *
 * Throws when the request carries a tool-reveal block and the Anthropic
 * client's model does not declare mid-conversation tool support.
 */
export function prepareProviderCall(
  llm: unknown,
  messages: readonly Message[],
  kwargs: Readonly<Record<string, unknown>>,
): PreparedCall {
  const lcMessages = platformMessagesToLc(messages);
  if (!anthropicCache.matches(llm)) {
    return { messages: toolRevealBlocks.strip(lcMessages), kwargs };
  }
  toolRevealBlocks.ensureModelSupportsReveal(llm, lcMessages);
  const [shapedMessages, shapedKwargs] = anthropicCache.prepare(
    llm,
    toolRevealBlocks.placeForAnthropic(lcMessages),
    kwargs,
  );
  return { messages: shapedMessages, kwargs: shapedKwargs };
}

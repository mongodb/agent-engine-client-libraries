/**
 * Tool-reveal content blocks are an Anthropic request feature.
 *
 * `tool_addition` and `tool_removal` blocks reveal or withdraw a deferred tool
 * mid conversation. Only an Anthropic client understands them, so every other
 * provider would receive a block type it rejects or misreads.
 */
import type { BaseMessage } from "@langchain/core/messages";

import { unwrapChatModel } from "./anthropic_cache.js";

const REVEAL_BLOCK_TYPES = new Set(["tool_addition", "tool_removal"]);

function isRevealBlock(block: unknown): boolean {
  if (block === null || typeof block !== "object") return false;
  const type = (block as { type?: unknown }).type;
  return typeof type === "string" && REVEAL_BLOCK_TYPES.has(type);
}

/**
 * Return `messages` without tool-reveal blocks.
 *
 * A message left with no blocks is dropped. Keeping it would strand an empty
 * system message mid conversation, which the Anthropic and Bedrock formatters
 * reject with `Received multiple non-consecutive system messages.` An empty
 * message carries no turn semantics, so dropping it changes nothing else the
 * provider sees. Messages are copied, never mutated, because the caller's list
 * may be reused by the agent pod.
 */
export function strip(messages: readonly BaseMessage[]): BaseMessage[] {
  const stripped: BaseMessage[] = [];
  for (const message of messages) {
    const content: unknown = message.content;
    if (!Array.isArray(content) || !content.some(isRevealBlock)) {
      stripped.push(message);
      continue;
    }
    const kept = content.filter((block) => !isRevealBlock(block));
    if (kept.length === 0) continue;
    const clone = Object.assign(
      Object.create(Object.getPrototypeOf(message)) as BaseMessage,
      message,
    );
    (clone as unknown as { content: unknown }).content = kept;
    stripped.push(clone);
  }
  return stripped;
}

const USER_ROLE_TYPES = new Set(["human", "tool"]);

function carriesReveal(message: BaseMessage): boolean {
  const content: unknown = message.content;
  return Array.isArray(content) && content.some(isRevealBlock);
}

function isRevealMessage(message: BaseMessage): boolean {
  return message.type === "system" && carriesReveal(message);
}

/**
 * Return `messages` with each reveal message where Anthropic accepts it.
 *
 * The platform records a reveal as a system message ahead of the user turn it
 * applies to, so it follows the previous assistant message. The gateway accepts
 * an in-place system message only after a user turn (a human or tool message)
 * and only before an assistant message or the end of the list: after an
 * assistant message it answers 400 `role 'system' must follow a 'user'
 * message`, and before another user message the request fails the same way. A
 * block inside a user message is rejected too. `@langchain/anthropic` does not
 * check the position and sends the message in place, so the request would
 * reach the provider and fail there.
 *
 * A non-leading reveal therefore counts as placed only when a user-role message
 * precedes it and an assistant message (or nothing) follows it. Otherwise it
 * moves, together with any consecutive reveal messages, behind the run of
 * user-role messages that follows the run, because consecutive reveals are
 * sent as consecutive in-place system turns. Block content is untouched and
 * only the request order changes: the caller's list is not mutated and the
 * response is converted from the model output alone. A run with no following
 * user turn stays where it is.
 */
export function placeForAnthropic(
  messages: readonly BaseMessage[],
): BaseMessage[] {
  const placed = [...messages];
  let index = 1;
  while (index < placed.length) {
    if (!isRevealMessage(placed[index] as BaseMessage)) {
      index += 1;
      continue;
    }
    let runEnd = index;
    while (
      runEnd < placed.length &&
      isRevealMessage(placed[runEnd] as BaseMessage)
    ) {
      runEnd += 1;
    }
    const precededByUser = USER_ROLE_TYPES.has(
      (placed[index - 1] as BaseMessage).type,
    );
    const followedByAssistant =
      runEnd === placed.length || (placed[runEnd] as BaseMessage).type === "ai";
    if (precededByUser && followedByAssistant) {
      index = runEnd;
      continue;
    }
    let end = runEnd;
    while (
      end < placed.length &&
      USER_ROLE_TYPES.has((placed[end] as BaseMessage).type)
    ) {
      end += 1;
    }
    if (end === runEnd) {
      index = runEnd;
      continue;
    }
    const run = placed.splice(index, runEnd - index);
    placed.splice(end - run.length, 0, ...run);
    index = end;
  }
  return placed;
}

/**
 * Raise when a reveal block is present but the client cannot honor it.
 *
 * The Anthropic client appends the tool-change beta headers whenever the
 * blocks are present and never consults the model, so a model whose profile
 * sets `midConversationTools` to false (Claude Sonnet 5, the CLI default)
 * sends a request the provider rejects or ignores. The capability must be
 * positively declared: an unknown model name, or a client without profile
 * machinery, fails here with this error instead of failing at the provider.
 * A custom model name that does support the feature declares it on the
 * client's `profile`.
 *
 * A request with no reveal block is not checked: a model without the
 * capability that never receives one is configured fine.
 */
export function ensureModelSupportsReveal(
  llm: unknown,
  messages: readonly BaseMessage[],
): void {
  if (!messages.some(carriesReveal)) return;
  const client = unwrapChatModel(llm);
  const hasModel = client !== null && typeof client === "object";
  const profile = hasModel
    ? (client as { profile?: unknown }).profile
    : undefined;
  if (
    profile !== null &&
    typeof profile === "object" &&
    (profile as Record<string, unknown>)["midConversationTools"] === true
  ) {
    return;
  }
  const model = hasModel ? (client as { model?: unknown }).model : undefined;
  throw new Error(
    `Model ${JSON.stringify(model)} cannot receive a tool_addition or ` +
      "tool_removal block: its model profile does not declare mid-conversation " +
      "tool changes (midConversationTools). Use a model that supports them, " +
      "declare the capability in the client's profile for a custom model " +
      "name, or stop emitting reveal blocks for this agent.",
  );
}

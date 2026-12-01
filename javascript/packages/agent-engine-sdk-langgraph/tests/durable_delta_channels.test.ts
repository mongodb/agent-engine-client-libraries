import { create } from "@bufbuild/protobuf";
import {
  AIMessage,
  HumanMessage,
  ToolMessage,
  type BaseMessage,
} from "@langchain/core/messages";
import {
  END,
  MemorySaver,
  MessagesDeltaValue,
  Send,
  START,
  StateGraph,
  StateSchema,
} from "@langchain/langgraph";
import {
  AttemptContextSchema,
  TenantScopeSchema,
  WorkflowIdentitySchema,
  runWithAttemptContext,
  runWithExecutionContext,
  type CompleteExecutionCommand,
  type FinalizeStepCommand,
} from "@mongodb-js/agent-engine-runner-shared";
import type { AgentInput, RequestContext } from "@mongodb-js/agent-engine-sdk";
import { describe, expect, it, vi } from "vitest";

import { LangGraphBaseAgent } from "../src/agent.js";
import { PlatformCheckpointer } from "../src/platform_checkpointer.js";
import { stateSnapshotToChannelValues } from "../src/workflow_state.js";

const identity = create(WorkflowIdentitySchema, {
  tenantScope: create(TenantScopeSchema, {
    orgId: "org",
    projectId: "project",
    workspaceId: "workspace",
  }),
  sessionId: "session",
  executionId: "execution",
});

const DeltaMessagesState = new StateSchema({ messages: MessagesDeltaValue });

function clients() {
  const finalizeStep = vi.fn(async (_command: FinalizeStepCommand) => []);
  const completeExecution = vi.fn(
    async (_command: CompleteExecutionCommand) => undefined,
  );
  return {
    finalizeStep,
    completeExecution,
    factory: () => ({ finalizeStep, completeExecution }),
  };
}

function attempt(
  previousState?: CompleteExecutionCommand["state"],
  executionId = "execution",
) {
  return create(AttemptContextSchema, {
    attemptId: "attempt-1",
    fencingToken: 7n,
    replayMode: false,
    workflowIdentity: create(WorkflowIdentitySchema, {
      tenantScope: identity.tenantScope,
      sessionId: identity.sessionId,
      executionId,
    }),
    ...(previousState !== undefined && { previousState }),
  });
}

function request(): { ctx: RequestContext; input: AgentInput } {
  return {
    ctx: { sessionId: "session", workspaceId: "workspace" } as RequestContext,
    input: { payload: { message: "current" } },
  };
}

/** A graph shaped like a deep agent's: messages lives in a delta channel. */
function deltaMessagesAgent(
  saver: PlatformCheckpointer,
  seen: BaseMessage[][],
) {
  const graph = new StateGraph(DeltaMessagesState)
    .addNode("respond", (state) => {
      seen.push([...state.messages]);
      const current = [...state.messages]
        .reverse()
        .find((message) => message instanceof HumanMessage);
      if (current === undefined) throw new Error("missing current message");
      return {
        messages: [new AIMessage({ content: `reply:${current.content}` })],
      };
    })
    .addEdge(START, "respond")
    .addEdge("respond", END)
    .compile({ checkpointer: saver as never });
  return new LangGraphBaseAgent(graph as never);
}

async function inDurableAttempt<T>(
  context: ReturnType<typeof attempt>,
  fn: () => Promise<T>,
): Promise<T> {
  return runWithExecutionContext(
    {
      executionId: context.workflowIdentity?.executionId ?? "execution",
      wrapper: null,
      oeUrl: "http://oe",
    },
    () => runWithAttemptContext(context, fn),
  );
}

function publishedMessages(
  completeExecution: ReturnType<typeof clients>["completeExecution"],
): unknown[] {
  const state = completeExecution.mock.calls[0]?.[0].state;
  if (state === undefined) throw new Error("missing published state");
  return stateSnapshotToChannelValues(state)["messages"] as unknown[];
}

function lastFinalizedMessages(
  finalizeStep: ReturnType<typeof clients>["finalizeStep"],
): unknown[] {
  const withState = finalizeStep.mock.calls
    .map(([command]) => command.state)
    .filter((state) => state !== undefined);
  const state = withState.at(-1);
  if (state === undefined) throw new Error("missing finalized state");
  return stateSnapshotToChannelValues(state)["messages"] as unknown[];
}

function messageContents(messages: readonly unknown[]): unknown[] {
  return messages.map((message) => (message as BaseMessage).content);
}

describe("durable delta-channel state", () => {
  it("publishes the conversation of a graph that stores messages as deltas", async () => {
    const fake = clients();
    const saver = new PlatformCheckpointer({
      native: null,
      clientFactory: fake.factory,
    });
    const agent = deltaMessagesAgent(saver, []);
    const { ctx, input } = request();

    await inDurableAttempt(attempt(), () => agent.invoke(ctx, input));

    expect(messageContents(publishedMessages(fake.completeExecution))).toEqual([
      "current",
      "reply:current",
    ]);
    expect(messageContents(lastFinalizedMessages(fake.finalizeStep))).toEqual([
      "current",
      "reply:current",
    ]);
  });

  it("restores the earlier conversation when the next turn seeds published state", async () => {
    const fake = clients();
    const saver = new PlatformCheckpointer({
      native: null,
      clientFactory: fake.factory,
    });
    const seen: BaseMessage[][] = [];
    const agent = deltaMessagesAgent(saver, seen);
    const { ctx, input } = request();

    await inDurableAttempt(attempt(), () => agent.invoke(ctx, input));
    const published = fake.completeExecution.mock.calls[0]?.[0].state;
    if (published === undefined) throw new Error("missing published state");

    await inDurableAttempt(attempt(published, "second-execution"), () =>
      agent.invoke(ctx, { payload: { message: "follow-up" } }),
    );

    expect(messageContents(seen.at(-1) ?? [])).toEqual([
      "current",
      "reply:current",
      "follow-up",
    ]);
  });

  it("gives parallel tool results the same distinct ids on every run", async () => {
    // Deep agents run each tool call as its own Send task. Message ids must
    // come from the producing task, or a replay commits different state.
    async function messageIdsFromRun(delays: [number, number]) {
      const fake = clients();
      const saver = new PlatformCheckpointer({
        native: null,
        clientFactory: fake.factory,
      });
      const graph = new StateGraph(DeltaMessagesState)
        .addNode("tool", async (state: unknown) => {
          const { name, delay } = state as { name: string; delay: number };
          await new Promise((resolve) => setTimeout(resolve, delay));
          return {
            messages: [
              new ToolMessage({ content: name, tool_call_id: name, name }),
            ],
          };
        })
        .addConditionalEdges(START, () => [
          new Send("tool", { name: "a", delay: delays[0] }),
          new Send("tool", { name: "b", delay: delays[1] }),
        ])
        .addEdge("tool", END)
        .compile({ checkpointer: saver as never });
      const { ctx, input } = request();
      await inDurableAttempt(attempt(), () =>
        new LangGraphBaseAgent(graph as never).invoke(ctx, input),
      );
      return (publishedMessages(fake.completeExecution) as BaseMessage[]).map(
        (message) => [message.content, message.id] as const,
      );
    }

    const toolIds = (
      messages: readonly (readonly [unknown, string | undefined])[],
    ) => new Map(messages.filter(([content]) => content !== "current"));

    const firstSlow = toolIds(await messageIdsFromRun([40, 1]));
    const secondSlow = toolIds(await messageIdsFromRun([1, 40]));

    expect(firstSlow.size).toBe(2);
    expect(new Set(firstSlow.values()).size).toBe(2);
    expect(secondSlow).toEqual(firstSlow);
  });

  it("passes a write's task path to the scratch saver", async () => {
    const putWrites = vi.spyOn(MemorySaver.prototype, "putWrites");
    const saver = new PlatformCheckpointer({
      native: null,
      clientFactory: clients().factory,
    });
    await inDurableAttempt(attempt(), () =>
      saver.putWrites(
        { configurable: { thread_id: "t", checkpoint_id: "c" } },
        [["messages", []]],
        "task-id",
        "~__pregel_push,0",
      ),
    );
    expect((putWrites.mock.calls[0] as unknown[])[3]).toBe("~__pregel_push,0");
    putWrites.mockRestore();
  });
});

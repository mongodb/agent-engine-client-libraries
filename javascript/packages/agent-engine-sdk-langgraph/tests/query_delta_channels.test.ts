import { AIMessage, HumanMessage } from "@langchain/core/messages";
import {
  Command,
  DeltaChannel,
  END,
  MemorySaver,
  MessagesDeltaValue,
  START,
  StateGraph,
  StateSchema,
  type StateSnapshot,
  interrupt,
  messagesDeltaReducer,
} from "@langchain/langgraph";
import type { CheckpointPendingWrite } from "@langchain/langgraph-checkpoint";
import type { MongoDBSaver } from "@langchain/langgraph-checkpoint-mongodb";
import type { MongoClient } from "mongodb";
import { describe, expect, test } from "vitest";
import {
  CANCELLED_TURN_METADATA_KEY,
  commitCancelledTurnCheckpoint,
} from "../src/cancelled_turn.js";
import { LangGraphQueryPlugin } from "../src/query.js";

const MESSAGES_CHANNEL = "messages";

const State = new StateSchema({ messages: MessagesDeltaValue });
const SESSION = "delta-session";
const TURNS = 4;

function emptyCursor() {
  return {
    [Symbol.asyncIterator]: async function* () {},
    close: async () => {},
  };
}

function fakeClient(): MongoClient {
  return {
    db: () => ({ collection: () => ({ find: () => emptyCursor() }) }),
  } as unknown as MongoClient;
}

function clientYielding(docs: unknown[]): MongoClient {
  const cursor = () => ({
    [Symbol.asyncIterator]: async function* () {
      yield* docs;
    },
    close: async () => {},
  });
  return {
    db: () => ({ collection: () => ({ find: () => cursor() }) }),
  } as unknown as MongoClient;
}

async function findMarkerMetadata(saver: MemorySaver) {
  for await (const tuple of saver.list({
    configurable: { thread_id: SESSION },
  })) {
    if (
      (tuple.metadata as Record<string, unknown> | undefined)?.[
        CANCELLED_TURN_METADATA_KEY
      ] === true
    ) {
      const [type, bytes] = await saver.serde.dumpsTyped(tuple.metadata);
      return { type, metadata: bytes };
    }
  }
  throw new Error("no cancelled-turn marker found");
}

async function firstAppearanceTimestamps(
  history: AsyncIterable<StateSnapshot>,
  messageCount: number,
): Promise<string[]> {
  const earliest: string[] = new Array(messageCount).fill("");
  for await (const snapshot of history) {
    const createdAt = snapshot.createdAt ?? "";
    const held = (snapshot.values.messages ?? []) as unknown[];
    for (let index = 0; index < held.length; index++) {
      const current = earliest[index] ?? "";
      if (current === "" || createdAt < current) {
        earliest[index] = createdAt;
      }
    }
  }
  return earliest;
}

describe("LangGraphQueryPlugin with delta-channel messages", () => {
  test("returns every message LangGraph returns for the session state", async () => {
    const saver = new MemorySaver();
    const graph = new StateGraph(State)
      .addNode("reply", (state) => ({
        messages: [new AIMessage(`reply ${state.messages.length}`)],
      }))
      .addEdge(START, "reply")
      .addEdge("reply", END)
      .compile({ checkpointer: saver });
    const config = { configurable: { thread_id: SESSION } };
    for (let turn = 0; turn < TURNS; turn++) {
      await graph.invoke(
        { messages: [new HumanMessage(`turn ${turn}`)] },
        config,
      );
    }
    const expected = (await graph.getState(config)).values.messages;

    const plugin = new LangGraphQueryPlugin({
      saver: Object.assign(saver, {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
      }) as unknown as MongoDBSaver,
      client: fakeClient(),
      dbName: "unused",
    });
    const { messages } = await plugin.getMessagesForSession(SESSION);

    expect(expected).toHaveLength(TURNS * 2);
    expect(messages.map((message) => message.content)).toEqual(
      expected.map((message: { content: unknown }) => message.content),
    );
    expect(messages.map((message) => message.timestamp)).toEqual(
      await firstAppearanceTimestamps(
        graph.getStateHistory(config),
        expected.length,
      ),
    );
  });

  test("attributes message timestamps to their first appearance when the newest checkpoint is a cancelled-turn marker", async () => {
    const saver = new MemorySaver();
    const graph = new StateGraph(State)
      .addNode("reply", (state) => ({
        messages: [new AIMessage(`reply ${state.messages.length}`)],
      }))
      .addEdge(START, "reply")
      .addEdge("reply", END)
      .compile({ checkpointer: saver });
    const config = { configurable: { thread_id: SESSION } };
    for (let turn = 0; turn < TURNS; turn++) {
      await graph.invoke(
        { messages: [new HumanMessage(`turn ${turn}`)] },
        config,
      );
    }
    await commitCancelledTurnCheckpoint(saver as never, {
      threadId: SESSION,
      userMessage: "stopped turn",
      turnMessageId: null,
      nodeNames: ["reply"],
      deltaChannels: {
        messages: new DeltaChannel(messagesDeltaReducer as never),
      },
    });
    const expected = (await graph.getState(config)).values.messages;

    const plugin = new LangGraphQueryPlugin({
      saver: Object.assign(saver, {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
      }) as unknown as MongoDBSaver,
      client: fakeClient(),
      dbName: "unused",
    });
    const { messages } = await plugin.getMessagesForSession(SESSION);

    expect(expected).toHaveLength(TURNS * 2 + 1);
    expect(messages.map((message) => message.timestamp)).toEqual(
      await firstAppearanceTimestamps(
        graph.getStateHistory(config),
        expected.length,
      ),
    );
  });

  test("drops a cancelled turn's partial answer and marks its opener cancelled when a later turn follows the marker", async () => {
    const saver = new MemorySaver();
    const graph = new StateGraph(State)
      .addNode("reply", (state) => ({
        messages: [new AIMessage(`reply ${state.messages.length}`)],
      }))
      .addEdge(START, "reply")
      .addEdge("reply", END)
      .compile({ checkpointer: saver });
    const config = { configurable: { thread_id: SESSION } };
    for (let turn = 0; turn < 2; turn++) {
      await graph.invoke(
        { messages: [new HumanMessage(`turn ${turn}`)] },
        config,
      );
    }
    const tip = await saver.getTuple(config);
    if (tip === undefined) throw new Error("no checkpoint after two turns");
    await saver.putWrites(
      tip.config,
      [["messages", [new AIMessage("partial answer")]]],
      "orphaned-task",
    );
    const openerId = await commitCancelledTurnCheckpoint(saver as never, {
      threadId: SESSION,
      userMessage: "stopped turn",
      turnMessageId: null,
      nodeNames: ["reply"],
      deltaChannels: {
        messages: new DeltaChannel(messagesDeltaReducer as never),
      },
    });
    await graph.invoke({ messages: [new HumanMessage("after stop")] }, config);
    const expected = (await graph.getState(config)).values.messages;

    const markerMetadata = await findMarkerMetadata(saver);
    const plugin = new LangGraphQueryPlugin({
      saver: Object.assign(saver, {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
      }) as unknown as MongoDBSaver,
      client: clientYielding([markerMetadata]),
      dbName: "unused",
    });
    const { messages } = await plugin.getMessagesForSession(SESSION);

    expect(messages.map((message) => message.content)).toEqual(
      expected.map((message: { content: unknown }) => message.content),
    );
    expect(messages.map((message) => message.content)).not.toContain(
      "partial answer",
    );
    expect(
      messages.filter((message) => message.outcome === "cancelled"),
    ).toEqual([expect.objectContaining({ id: openerId })]);
  });

  test("includes messages from tasks that finished while a sibling task is interrupted, before and after resume", async () => {
    const saver = new MemorySaver();
    const graph = new StateGraph(State)
      .addNode("finishes", () => ({
        messages: [
          new AIMessage("finished sibling"),
          new AIMessage("finished sibling again"),
        ],
      }))
      .addNode("finishesToo", () => ({
        messages: [new AIMessage("finished too")],
      }))
      .addNode("pauses", () => {
        const answer = interrupt("approve?");
        return { messages: [new AIMessage(`approved: ${answer}`)] };
      })
      .addEdge(START, "finishes")
      .addEdge(START, "finishesToo")
      .addEdge(START, "pauses")
      .addEdge("finishes", END)
      .addEdge("finishesToo", END)
      .addEdge("pauses", END)
      .compile({ checkpointer: saver });
    const config = { configurable: { thread_id: SESSION } };
    const plugin = new LangGraphQueryPlugin({
      saver: Object.assign(saver, {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
      }) as unknown as MongoDBSaver,
      client: fakeClient(),
      dbName: "unused",
    });
    const contents = (list: Array<{ content: unknown }>) =>
      list.map((message) => message.content);

    await graph.invoke({ messages: [new HumanMessage("go")] }, config);
    const suspended = (await graph.getState(config)).values.messages;
    expect(contents(suspended)).toEqual(
      expect.arrayContaining([
        "finished sibling",
        "finished sibling again",
        "finished too",
      ]),
    );
    expect(contents(suspended).indexOf("finished sibling") + 1).toBe(
      contents(suspended).indexOf("finished sibling again"),
    );
    expect(
      contents((await plugin.getMessagesForSession(SESSION)).messages),
    ).toEqual(contents(suspended));

    await graph.invoke(new Command({ resume: "yes" }), config);
    const resumed = (await graph.getState(config)).values.messages;
    expect(contents(resumed)).toContain("approved: yes");
    expect(
      contents((await plugin.getMessagesForSession(SESSION)).messages),
    ).toEqual(contents(resumed));
  });

  test("replays sibling writes in task-id order even when the saver returns them in completion order", async () => {
    const rootConfig = {
      configurable: { thread_id: SESSION, checkpoint_ns: "" },
    };
    const tipConfig = {
      configurable: {
        thread_id: SESSION,
        checkpoint_ns: "",
        checkpoint_id: "tip",
      },
    };
    const arrivalOrder = [
      ["task-z", MESSAGES_CHANNEL, new AIMessage("from z")],
      ["task-a", MESSAGES_CHANNEL, new AIMessage("a one")],
      ["task-a", MESSAGES_CHANNEL, new AIMessage("a two")],
    ] as CheckpointPendingWrite[];
    const tipTuple = {
      config: tipConfig,
      checkpoint: {
        ts: "2026-01-01T00:00:02Z",
        channel_values: {},
        channel_versions: { messages: 2 },
      },
      parentConfig: rootConfig,
      pendingWrites: arrivalOrder,
    };
    const rootTuple = {
      config: rootConfig,
      checkpoint: {
        ts: "2026-01-01T00:00:01Z",
        channel_values: {},
        channel_versions: { messages: 1 },
      },
      pendingWrites: [],
    };
    const saver = {
      checkpointCollectionName: "checkpoints",
      checkpointWritesCollectionName: "checkpoint_writes",
      list: async function* () {
        yield tipTuple;
        yield rootTuple;
      },
      getTuple: async (config: unknown) =>
        JSON.stringify(config) === JSON.stringify(tipConfig)
          ? tipTuple
          : rootTuple,
      getDeltaChannelHistory: async () => ({ messages: { writes: [] } }),
    };
    const contents = (list: Array<{ content: unknown }>) =>
      list.map((message) => message.content);

    const plugin = new LangGraphQueryPlugin({
      saver: saver as unknown as MongoDBSaver,
      client: fakeClient(),
      dbName: "unused",
    });

    expect(
      contents((await plugin.getMessagesForSession(SESSION)).messages),
    ).toEqual(["a one", "a two", "from z"]);
  });

  test("includes the output of a resumed sibling while the other sibling is still interrupted", async () => {
    const saver = new MemorySaver();
    const approvalNode = (name: string) => () => {
      const answer = interrupt(`approve ${name}?`);
      return { messages: [new AIMessage(`${name}: ${answer}`)] };
    };
    const graph = new StateGraph(State)
      .addNode("a", approvalNode("a"))
      .addNode("b", approvalNode("b"))
      .addEdge(START, "a")
      .addEdge(START, "b")
      .addEdge("a", END)
      .addEdge("b", END)
      .compile({ checkpointer: saver });
    const config = { configurable: { thread_id: SESSION } };
    const plugin = new LangGraphQueryPlugin({
      saver: Object.assign(saver, {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
      }) as unknown as MongoDBSaver,
      client: fakeClient(),
      dbName: "unused",
    });

    await graph.invoke({ messages: [new HumanMessage("go")] }, config);
    const pending = (await graph.getState(config)).tasks;
    const interruptIdOfA = pending.find((task) => task.name === "a")
      ?.interrupts[0]?.id as string;
    await graph.invoke(
      new Command({ resume: { [interruptIdOfA]: "yes" } }),
      config,
    );

    const expected = (await graph.getState(config)).values.messages;
    const { messages } = await plugin.getMessagesForSession(SESSION);
    expect(messages.map((message) => message.content)).toContain("a: yes");
    expect(messages.map((message) => message.content)).toEqual(
      expected.map((message: { content: unknown }) => message.content),
    );
  });

  describe("with a stubbed saver", () => {
    const ROOT_CONFIG = {
      configurable: {
        thread_id: SESSION,
        checkpoint_ns: "",
        checkpoint_id: "root",
      },
    };
    const SUBGRAPH_CONFIG = {
      configurable: {
        thread_id: SESSION,
        checkpoint_ns: "subagent:1",
        checkpoint_id: "child",
      },
    };
    const SMALL_READ_BUDGET_MS = 50;

    function pluginWithStubSaver(
      tuples: unknown[],
      getTuple: (config: unknown) => Promise<unknown>,
    ): LangGraphQueryPlugin {
      const saver = {
        checkpointCollectionName: "checkpoints",
        checkpointWritesCollectionName: "checkpoint_writes",
        list: async function* () {
          yield* tuples;
        },
        getTuple,
      };
      return new LangGraphQueryPlugin({
        saver: saver as unknown as MongoDBSaver,
        client: fakeClient(),
        dbName: "unused",
        deltaRebuildBudgetMs: SMALL_READ_BUDGET_MS,
      });
    }

    test("rejects instead of returning an empty history when the chain walk never finishes", async () => {
      const plugin = pluginWithStubSaver(
        [
          {
            config: ROOT_CONFIG,
            checkpoint: {
              ts: "2026-01-01T00:00:00Z",
              channel_values: {},
              channel_versions: { messages: 1 },
            },
          },
        ],
        () => new Promise(() => {}),
      );

      await expect(plugin.getMessagesForSession(SESSION)).rejects.toThrow(
        "delta message rebuild timed out",
      );
    });

    test("does not walk the checkpoint chain for a thread with no messages channel", async () => {
      let getTupleCalls = 0;
      const plugin = pluginWithStubSaver(
        [
          {
            config: ROOT_CONFIG,
            checkpoint: {
              ts: "2026-01-01T00:00:00Z",
              channel_values: {},
              channel_versions: {},
            },
          },
        ],
        async () => {
          getTupleCalls++;
          return undefined;
        },
      );

      await plugin.getMessagesForSession(SESSION);

      expect(getTupleCalls).toBe(0);
    });

    test("starts the chain walk from the newest root checkpoint, not a newer subgraph checkpoint", async () => {
      const walkedFrom: unknown[] = [];
      const plugin = pluginWithStubSaver(
        [
          {
            config: SUBGRAPH_CONFIG,
            checkpoint: {
              ts: "2026-01-02T00:00:00Z",
              channel_values: {},
              channel_versions: { messages: 1 },
            },
          },
          {
            config: ROOT_CONFIG,
            checkpoint: {
              ts: "2026-01-01T00:00:00Z",
              channel_values: {},
              channel_versions: { messages: 1 },
            },
          },
        ],
        async (config) => {
          walkedFrom.push(config);
          return undefined;
        },
      );

      await plugin.getMessagesForSession(SESSION);

      expect(walkedFrom).toEqual([ROOT_CONFIG]);
    });
  });
});

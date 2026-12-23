import type { RunnableConfig } from "@langchain/core/runnables";
import { DeltaChannel, messagesDeltaReducer } from "@langchain/langgraph";
import type {
  CheckpointPendingWrite,
  CheckpointTuple,
} from "@langchain/langgraph-checkpoint";

const MESSAGES_CHANNEL = "messages";

/** The slice of the saver the walk needs. */
export interface DeltaMessagesSaver {
  getTuple(config: RunnableConfig): Promise<CheckpointTuple | undefined>;
  getDeltaChannelHistory(options: {
    config: RunnableConfig;
    channels: string[];
  }): Promise<
    Record<string, { writes: CheckpointPendingWrite[]; seed?: unknown }>
  >;
}

export interface DeltaMessages {
  messages: unknown[];
  /** Timestamp of the earliest checkpoint whose state held each message index. */
  firstAppearanceByIndex: Map<number, string>;
}

function newMessagesChannel(): DeltaChannel {
  return new DeltaChannel(messagesDeltaReducer as never);
}

function checkpointTs(tuple: CheckpointTuple): string {
  const ts = (tuple.checkpoint as { ts?: unknown }).ts;
  return ts === undefined || ts === null ? "" : String(ts);
}

function messageWrites(tuple: CheckpointTuple): CheckpointPendingWrite[] {
  return (tuple.pendingWrites ?? [])
    .filter((write) => write[1] === MESSAGES_CHANNEL)
    .sort((left, right) =>
      left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0,
    );
}

async function loadChainOldestFirst(
  saver: DeltaMessagesSaver,
  tip: RunnableConfig,
  maxCheckpoints: number,
): Promise<CheckpointTuple[]> {
  const chain: CheckpointTuple[] = [];
  let cursor: RunnableConfig | undefined = tip;
  while (cursor !== undefined && chain.length < maxCheckpoints) {
    const tuple = await saver.getTuple(cursor);
    if (tuple === undefined) break;
    chain.push(tuple);
    cursor = tuple.parentConfig;
  }
  return chain.reverse();
}

/**
 * Reconstruct the messages at `tip` and when each index first appeared.
 * Returns null when the thread has no `messages` channel at all.
 */
export async function loadDeltaMessages(
  saver: DeltaMessagesSaver,
  tip: RunnableConfig,
  maxCheckpoints: number,
): Promise<DeltaMessages | null> {
  const chain = await loadChainOldestFirst(saver, tip, maxCheckpoints);
  const oldest = chain[0];
  if (oldest === undefined) return null;

  const history = await saver.getDeltaChannelHistory({
    config: oldest.config,
    channels: [MESSAGES_CHANNEL],
  });
  const before = history[MESSAGES_CHANNEL];
  let channel = newMessagesChannel().fromCheckpoint(before?.seed as never);
  channel.replayWrites(before?.writes ?? []);

  const firstAppearanceByIndex = new Map<number, string>();
  const readMessages = () =>
    channel.isAvailable() ? (channel.get() as unknown[]) : null;
  const recordAppearances = (messages: unknown[] | null, ts: string) => {
    for (let index = 0; index < (messages?.length ?? 0); index++) {
      if (!firstAppearanceByIndex.has(index))
        firstAppearanceByIndex.set(index, ts);
    }
  };

  for (const tuple of chain) {
    const stored = (tuple.checkpoint.channel_values ?? {})[MESSAGES_CHANNEL];
    if (stored !== undefined) {
      channel = newMessagesChannel().fromCheckpoint(stored as never);
    }
    recordAppearances(readMessages(), checkpointTs(tuple));
    channel.replayWrites(messageWrites(tuple));
  }
  const tipTuple = chain[chain.length - 1] as CheckpointTuple;
  const messages = readMessages();
  recordAppearances(messages, checkpointTs(tipTuple));
  return messages === null ? null : { messages, firstAppearanceByIndex };
}

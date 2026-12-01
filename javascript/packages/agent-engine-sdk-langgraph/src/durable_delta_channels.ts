/**
 * Delta channels the durable publish path must reconstruct.
 *
 * A `DeltaChannel` keeps only a periodic snapshot in `channel_values` and
 * otherwise lives in the per-step writes, which LangGraph replays on read.
 * Deep agents declare their root `messages` field that way (deepagents
 * `DeltaValue`), so a state snapshot copied from `channel_values` carries no
 * conversation at all.
 */

import type { DeltaChannel } from "@langchain/langgraph";

/** The graph's delta channels, keyed by channel name. */
export type DeltaChannels = Record<string, DeltaChannel>;

/** The channels a compiled graph or an `Agent` wrapper around one holds. */
function compiledChannels(
  graph: unknown,
): Record<string, { lc_graph_name?: unknown }> {
  // `createAgent` and `createDeepAgent` return a wrapper around the compiled
  // graph, which holds the channels.
  const wrapped = (
    graph as {
      graph?: { channels?: Record<string, { lc_graph_name?: unknown }> };
    }
  ).graph;
  const source = wrapped ?? (graph as { channels?: Record<string, unknown> });
  return (source.channels ?? {}) as Record<string, { lc_graph_name?: unknown }>;
}

/** The graph's channels that checkpoints store only as deltas, by name. */
export function graphDeltaChannels(graph: unknown): DeltaChannels {
  return Object.fromEntries(
    Object.entries(compiledChannels(graph)).filter(
      // LangGraph's own structural test: `instanceof` misses a channel built by
      // a second copy of the package.
      ([, channel]) => channel?.lc_graph_name === "DeltaChannel",
    ),
  ) as Record<string, DeltaChannel>;
}

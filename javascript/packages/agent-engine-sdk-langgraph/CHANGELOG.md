# Changelog

All notable changes to this package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Re-export `inAgentSandbox()` from `@mongodb-js/agent-engine-runner-shared`, so
  an LLM builder can tell the agent sandbox from the tool sandbox.

### Fixed
- The session messages endpoint returns the full history of deep agent sessions. It
  previously returned an empty list for agents that store `messages` as a delta channel.

### Changed
- **Breaking:** the package now requires Node.js 24.22.3 or later. `engines.node`
  was `>=24`, so a consumer on an earlier 24.x installed it and ran the Brotli
  decoder from before the CVE-2026-111497 fix. npm reports the new floor as
  `EBADENGINE`: a warning by default, an install error under `engine-strict`.

### Fixed
- A delegated OAuth tool on a native checkpoint execution keeps its call and
  result in its own child checkpoint, bound to the tool-call ID (or to its
  position when the call has none). When the node runs again, after a later
  wait or on a replacement runner, the call returns the stored result, or
  reports its own recorded failure, instead of calling the provider again, and a changed tool or changed arguments fail
  before any provider call. Each call's consent wait is its own interrupt;
  parallel calls that need consent are asked one after another. If the child
  checkpoint cannot be read or saved, the turn fails instead of handing the
  model an error it could answer by calling the tool again.
- Cancelling a turn on a non-durable Deep Agent keeps the session's earlier
  conversation. The cancelled-turn checkpoint copied the thread's stored channel
  values, which omit a `DeltaChannel` between snapshots, so it carried only the
  stopped turn's message and the next turn started without history.
- Durable Deep Agent sessions no longer fail with `this attempt already has an
  in-flight activity` when parallel tool calls or subagents use the Tool Pod
  backend at the same time. Each operation replays from its own recorded
  position after a runner restart.
- Messages from durable agents built with `createAgent` or `createDeepAgent` keep
  the same IDs when a replacement attempt rebuilds them, including tool results
  from parallel calls of one model turn.
- A `timeout` of 0 on the Tool Pod `shell_execute` handler runs the command under
  the default timeout. It used to kill the command immediately.
- Durable sessions no longer fail at a human-in-the-loop pause inside a tool
  call with `durable direct interrupt requires a stable LangGraph task path`
  on `@langchain/langgraph` 1.5, which adds a boolean to the task path of
  `Send`-dispatched tasks. A fresh-input hook that returns a plain object
  tagged as a LangGraph `Command` is again rejected on LangGraph 1.4.21 and
  later. A pause that is pending while an agent is redeployed across the
  LangGraph 1.4 to 1.5 upgrade may not resume; the user restarts the turn.
- Durable LLM activities now replay deterministically: LangGraph runtime keys
  injected into the model call options (`executionInfo` — per-attempt
  checkpoint/task UUIDs and `nodeFirstAttemptTime` — plus `durability` and
  `control`) no longer reach the OE activity semantic input. Replaying a
  durable attempt whose suspension turn included LLM calls previously failed
  with `workflow is nondeterministic: activity ... changed` (deep Agent HITL
  recovery was the first scenario to hit this).
- Session summaries' `message_count` now reports the actual message count, matching the session messages endpoint. It previously reported the checkpoint count, which LangGraph writes once per graph super-step.

### Changed
- Session-history reads with a workspace scope now query only the scoped
  checkpoint key, so legacy bare-key histories are no longer returned. A
  workspace resolver returning `null` or `undefined` now fails closed;
  explicitly unscoped local runtimes continue to read bare-key checkpoints.
- Session-history messages for human-authored turns now report role `"user"` instead of `"human"`, matching the live invoke/stream `Message.role` vocabulary.

### Removed
- **Breaking:** `AppOptions` no longer accepts `databaseName` or
  `tracesCollectionName`. They only chose where the runner wrote traces to
  MongoDB, and the runner now sends traces only to the Orchestration Engine and
  an optional OTLP endpoint. The checkpointer database is unaffected.

### Added
- Connector tools from `agent.yaml` now register as remote AER tools in AER
  mode, with the same schemas, network, timeout, and delegated-auth metadata as
  the Tool Pod. Connector names are checked against author tools, MCP tools,
  and built-in tool names before registration.
- Deep Agent graphs now run on `durable_workflow` sessions. Deep Agent task
  delegation is adapter-owned rather than a compiled child graph, so `createAgentEngineDeepAgent`
  installs a `DurableDeepAgentMiddleware` that attributes subagent work to a deterministic
  child operation path (name + ToolCall id, preallocated per same-step batch), stamps the
  subagent's input and result messages with replay-stable ids, and rejects compiled
  subagents whose runnable carries its own checkpointer. The graph's checkpointer is
  wrapped to tolerate LangChain's internal Send routing while sharing the platform
  scratch state.
- Initial package scaffold (Step 1).
- `src/_stubs.ts` — temporary stand-ins for agent-engine-runner-shared Phase 9 + Phase 12 symbols.
- `App.resolveThreadId()` — agent-owned LangGraph checkpoint keys. The return value is used verbatim on fresh and resume invocations instead of the default `session_id:workspace_id` derivation.
- `CHECKPOINT_DB_NAME` — exact `MongoDBSaver` database override with no project scoping, for dual-runtime shared checkpoint stores.

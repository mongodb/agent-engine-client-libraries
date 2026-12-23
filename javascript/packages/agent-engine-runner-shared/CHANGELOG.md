# Changelog

All notable changes to this package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `inAgentSandbox()`: whether the process runs in the agent sandbox. An LLM
  builder can use it to skip its missing-key check there, since model calls run
  in the tool sandbox. It is false when `RUNNER_MODE` is unset.
- `isPlatformIntakeURL(url)`: whether an OTLP endpoint is the platform's intake,
  decided by comparing its host to the platform-stamped `OE_URL` host.
- `encodeToolFailure` and `decodeToolFailure`: a framework adapter can keep a
  tool call's failure in its own checkpoint and rethrow it later, in this
  process or another, with the same error type and fields.
- `SecureToolWrapper.recordPlatformFailure`: a framework adapter can end the
  turn for a failure in its own tool-call machinery, such as a checkpoint
  write, as a platform failure inside a tool call does.
- Local debug mode for TypeScript agents: when the operator's local-only debug
  mode stamps `MDBAE_LOCAL_MODE=true`, the runtime opens Node's built-in
  inspector on `127.0.0.1:${MDBAE_LOCAL_PORT:-5678}` without waiting for a
  client, matching the Python runner's debugpy hook.
- TypeScript connector execution and Tool Pod registration: the runner now
  materializes the validated connector bundle at startup, registers one
  bounded HTTP executor per connector, applies static or delegated auth, and
  closes pooled transports on shutdown. AER and the server tool mode use the
  same runtime views, collision preflight, and registration helper.
- TypeScript connector contract and authoring materializer: validates compiled
  connector catalogs, applies fail-closed exposure and endpoint/credential
  bindings, and exposes the shared AER and Tool Pod runtime views.

### Changed
- **Breaking:** the runner server no longer serves its workload port over
  plaintext by default. A boot that the platform stamps with
  `AGENTIC_WORKLOAD_MTLS_SERVING=1` serves mutual TLS from the mounted
  `TLS_*` material and fails to start without it. Any other boot fails to start
  unless the platform marks it a oneshot workload or it sets
  `AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING=1`. With
  `AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING=1` and no `TLS_*` variable, the
  server serves plaintext. With `AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING=1`
  and any `TLS_*` variable, it needs complete material and serves mutual TLS.
  Set `AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING=1` only for local development.
  The platform never sets it.
- **Breaking:** an `https` OTLP endpoint on the platform intake host (the host
  in `OE_URL`) now exports through the platform mTLS intake exporter: the
  runner presents its workload leaf and verifies the endpoint against the
  project CA. Any other `https` endpoint, such as a tenant-declared collector,
  keeps the stock exporter and the system trust store and receives no project
  material. The intake with no mounted TLS material disables OTLP export (one
  warning) instead of sending with no client certificate. `http` endpoints
  keep the stock exporter.
- The AER sends the per-turn execution token it receives on `/execute` back
  to its Orchestration Engine on every call, including heartbeats, callback
  redelivery, and the session-finish request. It never sends the token to any
  other host. A caller-supplied header or custom header with the reserved name
  is dropped, and a dispatch without a token behaves as before. A request
  that carries the token does not follow redirects; the 3xx is returned.
- **Breaking:** the package now requires Node.js 24.22.3 or later. `engines.node`
  was `>=24`, so a consumer on an earlier 24.x installed it and ran the Brotli
  decoder from before the CVE-2026-111497 fix. npm reports the new floor as
  `EBADENGINE`: a warning by default, an install error under `engine-strict`.
- Spans go to the platform trace endpoint (`POST /internal/traces`) whenever
  `OE_URL` is set. `0.11.13` is the first version that does this; earlier
  versions write spans straight to MongoDB.
- **Breaking:** the connector `tool.yaml` `auth` block no longer takes `type`.
  It names exactly one credential: `bearer: <secret>`, `basic: {username,
  password}`, `api_keys: [{env, location, name, prefix}]`, or
  `provider: <OAuth app>` with optional `scopes`, plus optional `headers`; omit
  the block for no credential. A block that still uses `type` or its fields
  fails validation with the same message as the Python runner. `AuthSchema`
  validates the new block, `BasicAuthSchema` and `BasicAuth` are exported, and
  `authHeaderName`,
  `authCredentialBindings` and `AuthType` are removed; read `auth.api_keys`.
- Remote MCP servers now use the MCP TypeScript SDK 2.x
  (`@modelcontextprotocol/client`). Each call negotiates the protocol
  automatically: it probes `server/discover` and falls back to the legacy
  `initialize` handshake, so servers on `2025-11-25` and older keep working
  while `2026-07-28` servers are reached directly. Tool result and schema field
  names are unchanged, and OAuth caches written by the previous SDK still load;
  stored tokens and client registrations now also round-trip the authorization
  server's `issuer` when it provides one.
- Workflow child operation paths gained the Python parity surface for framework
  adapters that dispatch dynamic children outside the graph topology:
  `preallocateChildOperationOrdinals` assigns ordinals to a complete same-step
  sibling batch up front, and `childOperationBoundaryScope` runs a callback with
  one appended child boundary (composing with any active operation-path
  resolver). A pending-batch holder on the attempt context backs the
  adapter's two-phase model-step/tool-step stamping.

### Removed
- **Breaking:** the runner sends spans only to the Orchestration Engine
  (`POST $OE_URL/internal/traces`) and, when `OTEL_EXPORTER_OTLP_*` is set, to
  that OTLP endpoint. It no longer writes spans to MongoDB or to a local JSONL
  file. A runner without `OE_URL` stores no traces unless an OTLP endpoint is
  configured, and logs one warning when neither is.
- **Breaking:** `AGENTIC_TRACE_EXPORTER` no longer has any effect. Setting it
  to `0` or `false` does not turn off the platform trace exporter.
- **Breaking:** `MongoDBSpanExporter`, `JSONLSpanExporter`, `getTracePath`,
  `attachMongoTracing`, and `platformTraceExporterEnabled` are removed, along
  with the `AGENTIC_TRACES_FILE` and `AGENTIC_TRACE_STORE_RETRY_INTERVAL_SECONDS`
  settings.
- **Breaking:** `SetupTracingArgs` no longer accepts `mongodbUri`,
  `mongodbDatabaseName`, or `mongodbCollectionName`, and `TenantRuntimeOptions`
  no longer accepts `databaseName` or `tracesCollectionName`.
  `TenantRuntimeOptions.mongodbUri` remains for framework SDKs.
- **Breaking:** `tracingStatus()` and the `/health` response's
  `details.tracing` no longer include `database_exporter`; they report only
  `platform_exporter`.

### Fixed
- Error reports now mask a URL whose password contains a `/` before an `@`, such as
  `https://user:pa/ss@host` or `https://user:pass/@host`. The credentials
  stayed in the reported text before.
- Agent spans now reach the customer trace export destination. The OTLP leg
  sent traces as OTLP/JSON, which the orchestration engine's trace intake
  rejects; it now sends OTLP/protobuf, matching the Python runner.
- The OAuth consent interrupt on a native checkpoint execution carries
  `kind: "oauth_authorization"`, so OE publishes its interrupt ID and the
  application answers it in `resume_map`; the answer can no longer satisfy a
  later wait. After the answer the tool asks OE for its token again at a fresh
  step, and a second consent requirement fails before the provider is called.
- AER and Tool Pod log records written outside agent or tool code now carry
  `executionId` when they belong to a known execution, so filtering logs by
  execution finds setup failures, cleanup, callback retries, guardrail
  warnings and stream handling. Partial stdout/stderr lines from concurrent
  executions are no longer merged or tagged with another execution's ID, and
  trace export failures no longer carry the ID of whichever execution first
  ended a span.
- Connector tools now capture the tenant environment for each Tool Pod
  invocation, so concurrent calls cannot exchange request-scoped secrets.
  Connector callables invoked outside a Tool Pod invocation now fail closed;
  wrap direct calls in `withConnectorEnvironment`.
- Uncaught exceptions and unhandled rejections in agent code now emit a
  filterable `level=ERROR` record. Ordinary stderr writes with no
  associated exception stay `WARNING`. The record is written even when the agent
  installed its own crash handler first, and recovering from a crash no longer
  makes a later graceful shutdown report failure.
- **Log shape change:** for uncaught exceptions the stack now arrives on the
  ERROR record's `fields.exc_traceback` plus Node's raw output, instead of
  per-line `WARNING` records. Unhandled rejections are unchanged.
- An unset or unrecognized `RUNNER_MODE` no longer drops the crash record from
  `/agent-logs`; it falls back to `aer`.
- Launcher installs logging before importing `AGENT_ENTRYPOINT` and emits
  `ERROR` (with traceback metadata) for import and entrypoint failures, so
  workspace logs no longer show those crashes as `INFO`.

### Changed
- **Behavioral change (fail closed):** Managed runtimes that require project-
  scoped storage now require `APP_ID` when resolving checkpoint workspace
  scope. A missing `APP_ID` throws instead of trusting the wire workspace or
  using a bare session key. Intentionally unscoped local runtimes retain the
  wire fallback and bare-key behavior.
- **Behavioral change (fail closed):** `withMetadataEnv` and `withMetadataEnvGen`
  (`src/server/metadata.ts`) now throw — before touching `process.env` — when a
  region overlaps a concurrent secret-bearing region: either another region
  already has secrets applied, or this region carries secrets while any region
  is active. Previously overlap was silent and could swap one request's secrets
  into another's. In-repo call sites (`/execute`,
  `/invoke_llm`, `/invoke_llm/stream`) are serialized by the ToolServer's
  per-instance execute gate and are unaffected; a downstream consumer calling
  these directly, or a second in-process call site, must be prepared to handle
  the error per request. Note `withMetadataEnvGen` holds its region open for
  the whole iteration.
- A region entered while another region is active now performs a *delete-only*
  restore: keys it added are removed, but overwritten values are no longer
  reverted, since its snapshot is tainted with the other region's
  request-scoped state. Regions entered on a quiet environment (the serialized
  production flow) keep the full snapshot restore.

### Removed
- Unreferenced query/stream response models — execution logs, node executions,
  cost dashboard, executions, and sessions — and the `logExecutionStart` and
  `extractPodUsage` helpers were removed from the public surface. The
  orchestration-engine query shapes were consumed only by the retired Python
  orchestration engine, which the Go engine replaced; the session-query shapes
  and both helpers had no maintained caller.

# Table of Contents

* [agent\_engine\_sdk\_memory.memory](#agent_engine_sdk_memory.memory)
  * [Memory](#agent_engine_sdk_memory.memory.Memory)
    * [\_\_init\_\_](#agent_engine_sdk_memory.memory.Memory.__init__)
    * [bind](#agent_engine_sdk_memory.memory.Memory.bind)
    * [close](#agent_engine_sdk_memory.memory.Memory.close)
    * [record\_turn](#agent_engine_sdk_memory.memory.Memory.record_turn)
    * [set\_run\_metadata](#agent_engine_sdk_memory.memory.Memory.set_run_metadata)
    * [save\_semantic](#agent_engine_sdk_memory.memory.Memory.save_semantic)
    * [search\_semantic](#agent_engine_sdk_memory.memory.Memory.search_semantic)
    * [get\_semantic](#agent_engine_sdk_memory.memory.Memory.get_semantic)
    * [withdraw\_semantic](#agent_engine_sdk_memory.memory.Memory.withdraw_semantic)
    * [withdraw\_procedural](#agent_engine_sdk_memory.memory.Memory.withdraw_procedural)
    * [get\_semantic\_history](#agent_engine_sdk_memory.memory.Memory.get_semantic_history)
    * [get\_procedural\_history](#agent_engine_sdk_memory.memory.Memory.get_procedural_history)
    * [save\_episode](#agent_engine_sdk_memory.memory.Memory.save_episode)
    * [search\_episodes](#agent_engine_sdk_memory.memory.Memory.search_episodes)
    * [list\_episodes](#agent_engine_sdk_memory.memory.Memory.list_episodes)
    * [save\_taxonomic](#agent_engine_sdk_memory.memory.Memory.save_taxonomic)
    * [search\_taxonomic](#agent_engine_sdk_memory.memory.Memory.search_taxonomic)
    * [get\_taxonomic\_term](#agent_engine_sdk_memory.memory.Memory.get_taxonomic_term)
    * [list\_domains](#agent_engine_sdk_memory.memory.Memory.list_domains)
    * [discover\_procedures](#agent_engine_sdk_memory.memory.Memory.discover_procedures)
    * [get\_procedure](#agent_engine_sdk_memory.memory.Memory.get_procedure)
    * [save\_procedure](#agent_engine_sdk_memory.memory.Memory.save_procedure)
    * [save](#agent_engine_sdk_memory.memory.Memory.save)
    * [retrieve](#agent_engine_sdk_memory.memory.Memory.retrieve)
    * [build\_context](#agent_engine_sdk_memory.memory.Memory.build_context)
    * [build\_context\_from\_sources](#agent_engine_sdk_memory.memory.Memory.build_context_from_sources)
    * [search](#agent_engine_sdk_memory.memory.Memory.search)
* [agent\_engine\_sdk\_memory.protocol](#agent_engine_sdk_memory.protocol)
  * [MemoryRequestContext](#agent_engine_sdk_memory.protocol.MemoryRequestContext)
  * [MemoryRuntime](#agent_engine_sdk_memory.protocol.MemoryRuntime)
  * [AmbientIdentityRuntime](#agent_engine_sdk_memory.protocol.AmbientIdentityRuntime)
  * [RunMetadataRuntime](#agent_engine_sdk_memory.protocol.RunMetadataRuntime)
  * [MemoryCrudClient](#agent_engine_sdk_memory.protocol.MemoryCrudClient)
    * [create\_custom](#agent_engine_sdk_memory.protocol.MemoryCrudClient.create_custom)
    * [retrieve\_custom](#agent_engine_sdk_memory.protocol.MemoryCrudClient.retrieve_custom)
* [agent\_engine\_sdk\_memory.errors](#agent_engine_sdk_memory.errors)
  * [MemoryIdentityError](#agent_engine_sdk_memory.errors.MemoryIdentityError)
  * [MemoryClientError](#agent_engine_sdk_memory.errors.MemoryClientError)
  * [MemoryNotSupportedError](#agent_engine_sdk_memory.errors.MemoryNotSupportedError)
  * [MemoryAPIError](#agent_engine_sdk_memory.errors.MemoryAPIError)
  * [MemoryAuthError](#agent_engine_sdk_memory.errors.MemoryAuthError)
  * [MemoryNotProvisionedError](#agent_engine_sdk_memory.errors.MemoryNotProvisionedError)
  * [MemoryBadRequestError](#agent_engine_sdk_memory.errors.MemoryBadRequestError)
  * [MemoryRouteNotFoundError](#agent_engine_sdk_memory.errors.MemoryRouteNotFoundError)
  * [MemoryServerError](#agent_engine_sdk_memory.errors.MemoryServerError)
  * [MemoryConnectionError](#agent_engine_sdk_memory.errors.MemoryConnectionError)
  * [MemorySearchWarning](#agent_engine_sdk_memory.errors.MemorySearchWarning)
* [agent\_engine\_sdk\_memory.models](#agent_engine_sdk_memory.models)
  * [WriteTurnResult](#agent_engine_sdk_memory.models.WriteTurnResult)
  * [CreateSemanticResult](#agent_engine_sdk_memory.models.CreateSemanticResult)
  * [BulkCreateSemanticResult](#agent_engine_sdk_memory.models.BulkCreateSemanticResult)
  * [CreateEpisodicResult](#agent_engine_sdk_memory.models.CreateEpisodicResult)
  * [CreateTaxonomicResult](#agent_engine_sdk_memory.models.CreateTaxonomicResult)
  * [CreateProceduralResult](#agent_engine_sdk_memory.models.CreateProceduralResult)
  * [CreateUserContextResult](#agent_engine_sdk_memory.models.CreateUserContextResult)
  * [CreateSnapshotResult](#agent_engine_sdk_memory.models.CreateSnapshotResult)
  * [PromoteSnapshotResult](#agent_engine_sdk_memory.models.PromoteSnapshotResult)
  * [DeleteResult](#agent_engine_sdk_memory.models.DeleteResult)
  * [InternalStateResult](#agent_engine_sdk_memory.models.InternalStateResult)
  * [ISGenerationResult](#agent_engine_sdk_memory.models.ISGenerationResult)
  * [MemorySource](#agent_engine_sdk_memory.models.MemorySource)
  * [SearchSource](#agent_engine_sdk_memory.models.SearchSource)
  * [RetrievalMode](#agent_engine_sdk_memory.models.RetrievalMode)
  * [FormatStyle](#agent_engine_sdk_memory.models.FormatStyle)
  * [SourceSpec](#agent_engine_sdk_memory.models.SourceSpec)
  * [MemoryChunk](#agent_engine_sdk_memory.models.MemoryChunk)
    * [org\_id](#agent_engine_sdk_memory.models.MemoryChunk.org_id)
  * [SourceOutcome](#agent_engine_sdk_memory.models.SourceOutcome)
  * [ContextMetadata](#agent_engine_sdk_memory.models.ContextMetadata)
  * [ContextResponse](#agent_engine_sdk_memory.models.ContextResponse)
  * [CustomMemorySaveResult](#agent_engine_sdk_memory.models.CustomMemorySaveResult)
  * [RetrievedCustomMemory](#agent_engine_sdk_memory.models.RetrievedCustomMemory)
  * [CustomMemoryRetrieveResult](#agent_engine_sdk_memory.models.CustomMemoryRetrieveResult)

Transport-free public Memory facade.

`Memory` is the surface platform users interact with. It delegates the six
high-level workflow operations to an injected `MemoryRuntime` and the CRUD
conveniences to an injected `MemoryCrudClient`. Identity is resolved per call
via `resolve_identity`; tenancy never appears in any public signature.

<a id="agent_engine_sdk_memory.memory.Memory"></a>

## Memory

```python
class Memory()
```

Public, transport-free memory facade.

<a id="agent_engine_sdk_memory.memory.Memory.__init__"></a>

#### \_\_init\_\_

```python
def __init__(*,
             runtime: MemoryRuntime | None = None,
             client: MemoryCrudClient | None = None,
             _bound_ctx: MemoryRequestContext | None = None,
             service_account_token: str | None = None,
             api_key: str | None = None,
             base_url: str | None = None,
             project_id: str | None = None) -> None
```

Construct a Memory facade.

Pass the inputs directly. Each one also falls back to an
``AGENTIC_MEMORY_*`` environment variable when the argument is omitted,
so an explicit argument always wins over the environment.

* ``service_account_token`` (``AGENTIC_MEMORY_SERVICE_ACCOUNT_TOKEN``)
  is auth — a service-account access token minted from a service
  account's client ID and secret at ``POST /api/v1/oauth/token`` (the
  README's hosted guide walks through it). It becomes a bearer token
  when set, and there is no auth header when it is absent.
* ``base_url`` (``AGENTIC_MEMORY_BASE_URL``) is the backend address.
* ``project_id`` (``AGENTIC_MEMORY_PROJECT_ID``) selects the route shape.
  Set it to use project-scoped routes
  (``/api/v1/projects/{id}/memory/*``). Leave it empty to use flat routes
  (``/api/v1/memory/*``). Auth does not select the route shape, so an
  authenticated caller with no ``project_id`` still uses flat routes.

``api_key`` (``AGENTIC_MEMORY_API_KEY``) is a deprecated alias for
``service_account_token``: still accepted, emits a
``DeprecationWarning``. Setting both the new and the legacy input — in
any mix of argument and environment variable — raises ``ValueError``.
A blank environment variable counts as unset (matching ``base_url`` and
``project_id``), so an empty-exported placeholder never conflicts with
an explicit argument. A blank argument still raises ``ValueError``.

``base_url`` resolves from the argument, then ``AGENTIC_MEMORY_BASE_URL``,
then the hosted default when an auth token is set. With neither a
resolvable URL nor an auth token, construction raises ``ValueError``.

Type-specific CRUD is available on hosted (Gateway/``project_id`` set) and
direct (OE/flat) HTTP modes. Per-backend gaps (including app-bound) are
documented in ``docs/capability-matrix.md`` and raise
``MemoryNotSupportedError`` when hit. Application code does not construct
app-bound mode; the platform supplies ``runtime`` / ``client`` injection
instead.

<a id="agent_engine_sdk_memory.memory.Memory.bind"></a>

#### bind

```python
def bind(ctx: MemoryRequestContext) -> Memory
```

Return a new Memory scoped to ``ctx`` without mutating this handle.

The bound handle shares this handle's transport; closing either one
closes the shared transport. Ownership propagates, so a bound handle of
a self-constructed (api-key) Memory still releases the transport on
close(), while a bound handle of an injected runtime leaves it to its
owner.

<a id="agent_engine_sdk_memory.memory.Memory.close"></a>

#### close

```python
def close() -> None
```

Release the underlying transport(s) when this handle owns them.

A runtime this Memory constructed — and, in direct mode, the CRUD
adapter alongside it — is closed; an injected or bound runtime belongs
to its provider and is left untouched.

<a id="agent_engine_sdk_memory.memory.Memory.record_turn"></a>

#### record\_turn

```python
def record_turn(*,
                role: str,
                content: str | None = None,
                session_id: str | None = None,
                tool_calls: list[dict[str, Any]] | None = None,
                tool_call_id: str | None = None,
                tool_name: str | None = None,
                is_error: bool = False,
                model_name: str | None = None,
                metadata: dict[str, Any] | None = None,
                idempotency_key: str | None = None,
                occurred_at: datetime | None = None) -> WriteTurnResult
```

Record a single conversation turn (write-accepted semantics).

**Arguments**:

- `occurred_at` - When the turn happened in the conversation, for turns
  recorded after the fact such as an imported history. Extraction
  reads it as the message date, so "last Friday" resolves against
  it. Defaults to the time of the write. A naive datetime is
  taken as UTC. A memory server released before this option
  ignores it and stores the turn under the time of the write.
- `metadata` - Arbitrary key-value metadata persisted on the turn and
  returned on retrieval in its own ``chunk.metadata["metadata"]``
  slot, kept apart from the platform's turn fields, so any key is
  safe to use. Matchable by the
  retrieval ``metadata_filter``, where the key is the qualified
  index path (``metadata.<name>``) because the filter addresses
  the stored document. Omitting it preserves prior behavior.
- `idempotency_key` - Deduplication key for the write. Auto-generated
  per call when omitted, which protects transport-level retries
  beneath this call only; callers that retry ``record_turn``
  itself must supply their own key for cross-call dedupe.


**Notes**:

  In app-bound mode the returned ``WriteTurnResult.id`` is ``""`` and
  ``turn_seq`` is ``0`` — the platform runtime fires the write
  asynchronously and returns no per-turn identifier or sequence number.

<a id="agent_engine_sdk_memory.memory.Memory.set_run_metadata"></a>

#### set\_run\_metadata

```python
def set_run_metadata(metadata: Mapping[str, Any]) -> None
```

Stamp ``metadata`` on every turn the platform records for this run.

Call it once, before the agent's first model or tool call. The user,
assistant and tool turns recorded for the run then carry it, and a run
that pauses for input keeps it when it continues. A later call
replaces the earlier value; an empty mapping clears it. Turns written
with ``record_turn`` are not affected: pass ``metadata`` there.

**Arguments**:

- `metadata` - Mapping of key to one string, number, boolean or date,
  or to one mapping of keys to such values. A ``datetime`` is
  stored as an RFC 3339 UTC string (a naive one is taken as
  UTC) and a ``date`` as an ISO 8601 date. A key the project
  declares with one dot is passed in nested form: for
  ``customer.tier``, pass ``{"customer": {"tier": "gold"}}``.


**Raises**:

- `ValueError` - If a key at either level is empty, starts with ``$``
  or contains ``.``, or a value is a list, ``None``, an empty
  mapping, a mapping inside a mapping or an integer beyond
  ±(2**53 - 1).
- `MemoryNotSupportedError` - Outside an agent run on the platform.
  Clients that write turns themselves pass ``metadata`` to
  ``record_turn``.

<a id="agent_engine_sdk_memory.memory.Memory.save_semantic"></a>

#### save\_semantic

```python
def save_semantic(*,
                  text: str,
                  label: str,
                  user_id: str | None = None,
                  source: str = "agent",
                  visibility: str = "private",
                  metadata: dict[str, Any] | None = None,
                  upsert: bool = True,
                  agent_id: str | None = None,
                  idempotency_key: str | None = None) -> CreateSemanticResult
```

Save a semantic memory (fact, customer profile).

**Arguments**:

- `visibility` - Access scope of the memory ("private" or "org").
- `metadata` - Optional caller-supplied metadata dictionary stored with
  the memory.
- `upsert` - When True (the default), consolidate against the lineage
  identified by the label. Once the operation succeeds,
  ``get_semantic(label=...)`` returns the current version under
  this label.
- `idempotency_key` - Reuse this key when retrying one logical write.


**Returns**:

  A durable operation reference. A queued result has no memory ID.
  Acceptance does not imply immediate retrieval visibility.


**Raises**:

- `MemoryIdentityError` - If ``user_id`` is not supplied and cannot be
  resolved from the bound context.
- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.search_semantic"></a>

#### search\_semantic

```python
def search_semantic(query: str,
                    user_id: str | None = None,
                    visibility: str | None = None,
                    top_k: int = 50,
                    include_history: bool = False,
                    *,
                    metadata_filter: dict[str, Any] | None = None,
                    include_unset: bool = False) -> list[MemoryChunk]
```

Search semantic memories.

**Arguments**:

- `visibility` - When supplied, the ambient (runtime-context) principal
  is not auto-substituted for ``user_id``; the caller must supply
  one explicitly if a user-scoped filter is needed.
- `include_history` - Defaults to ``False``, returning current versions
  only. Set ``True`` to also search retained predecessor versions
  within ``top_k``.
- `metadata_filter` - Return only memories whose metadata matches. Keys
  are fully qualified index paths, so an attribute declared as
  ``tier`` in the project's metadata partition configuration is
  filtered as ``{"metadata.tier": "gold"}``; nothing is prefixed
  for you. An undeclared or misspelled path raises
  ``MemoryBadRequestError``.
- `include_unset` - With ``metadata_filter``, also return memories that
  store no value for a filtered field.

<a id="agent_engine_sdk_memory.memory.Memory.get_semantic"></a>

#### get\_semantic

```python
def get_semantic(label: str,
                 user_id: str | None = None,
                 visibility: str | None = None) -> Any | None
```

Get a semantic memory by label.

**Raises**:

- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.withdraw_semantic"></a>

#### withdraw\_semantic

```python
def withdraw_semantic(memory_id: str,
                      *,
                      user_id: str | None = None,
                      if_visibility: str | None = None) -> dict[str, Any]
```

Retire a semantic lineage using this handle's resolved write identity.

The retained version response includes lineage, version and retirement
metadata. Missing references and failed preconditions raise an HTTP error.

<a id="agent_engine_sdk_memory.memory.Memory.withdraw_procedural"></a>

#### withdraw\_procedural

```python
def withdraw_procedural(memory_id: str,
                        *,
                        user_id: str | None = None,
                        if_visibility: str | None = None) -> dict[str, Any]
```

Retire a procedural lineage using this handle's resolved write identity.

The retained version response includes lineage, version and retirement
metadata. Missing references and failed preconditions raise an HTTP error.

<a id="agent_engine_sdk_memory.memory.Memory.get_semantic_history"></a>

#### get\_semantic\_history

```python
def get_semantic_history(memory_id: str,
                         *,
                         user_id: str | None = None,
                         visibility: str | None = None,
                         limit: int | None = None,
                         cursor: str | None = None) -> dict[str, Any] | None
```

Read predecessors of a current or withdrawn reference in the resolved scope.

Continue with next_cursor and the same reference and filters. A missing
or inaccessible reference returns None.

<a id="agent_engine_sdk_memory.memory.Memory.get_procedural_history"></a>

#### get\_procedural\_history

```python
def get_procedural_history(memory_id: str,
                           *,
                           user_id: str | None = None,
                           visibility: str | None = None,
                           limit: int | None = None,
                           cursor: str | None = None) -> dict[str, Any] | None
```

Read predecessors of a current or withdrawn reference in the resolved scope.

Continue with next_cursor and the same reference and filters. A missing
or inaccessible reference returns None.

<a id="agent_engine_sdk_memory.memory.Memory.save_episode"></a>

#### save\_episode

```python
def save_episode(*,
                 title: str,
                 content: str,
                 user_id: str | None = None,
                 summary: str | None = None,
                 session_id: str | None = None,
                 participants: list[str] | None = None,
                 tags: list[str] | None = None,
                 visibility: str = "private",
                 metadata: dict[str, Any] | None = None,
                 agent_id: str | None = None) -> CreateEpisodicResult
```

Save an episodic memory (conversation summary).

**Arguments**:

- `visibility` - Access scope of the memory ("private" or "org").
- `metadata` - Optional caller-supplied metadata dictionary stored with
  the episode.


**Raises**:

- `MemoryIdentityError` - If ``user_id`` or ``session_id`` is not
  supplied and cannot be resolved from the bound context.
- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.search_episodes"></a>

#### search\_episodes

```python
def search_episodes(query: str,
                    user_id: str | None = None,
                    visibility: str | None = None,
                    session_id: str | None = None,
                    top_k: int = 50,
                    *,
                    metadata_filter: dict[str, Any] | None = None,
                    include_unset: bool = False) -> list[MemoryChunk]
```

Search past episodes.

**Arguments**:

- `visibility` - When supplied, the ambient (runtime-context) principal
  is not auto-substituted for ``user_id``; the caller must supply
  one explicitly if a user-scoped filter is needed.
- `session_id` - Episodic memory is stored without a session, so a bound
  or ambient ``session_id`` is not inherited here. Pass one
  explicitly to filter to a single conversation.
- `metadata_filter` - Return only memories whose metadata matches. Keys
  are fully qualified index paths, so an attribute declared as
  ``tier`` in the project's metadata partition configuration is
  filtered as ``{"metadata.tier": "gold"}``; nothing is prefixed
  for you. An undeclared or misspelled path raises
  ``MemoryBadRequestError``.
- `include_unset` - With ``metadata_filter``, also return memories that
  store no value for a filtered field.

<a id="agent_engine_sdk_memory.memory.Memory.list_episodes"></a>

#### list\_episodes

```python
def list_episodes(user_id: str | None = None,
                  visibility: str | None = None,
                  session_id: str | None = None,
                  limit: int = 20) -> list[Any]
```

List episodic memories with optional filters.

**Raises**:

- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.save_taxonomic"></a>

#### save\_taxonomic

```python
def save_taxonomic(
        *,
        domain: str,
        term: str,
        definition: str,
        related_terms: list[str] | None = None,
        visibility: str = "org",
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None) -> CreateTaxonomicResult
```

Save a taxonomic term (knowledge-base entry).

**Arguments**:

- `visibility` - Access scope of the entry ("org" by default so the
  term is shared knowledge; "private" restricts it to the user).
- `metadata` - Arbitrary key-value metadata persisted on the entry and
  returned on retrieval; matchable by the retrieval
  ``metadata_filter``. Omitting it preserves prior behavior.


**Raises**:

- `MemoryIdentityError` - If ``user_id`` is not supplied and cannot be
  resolved from the bound context.
- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.search_taxonomic"></a>

#### search\_taxonomic

```python
def search_taxonomic(query: str,
                     user_id: str | None = None,
                     domain: str | None = None,
                     visibility: str | None = None,
                     top_k: int = 50) -> list[MemoryChunk]
```

Search the knowledge base.

**Arguments**:

- `visibility` - When supplied, the ambient (runtime-context) principal
  is not auto-substituted for ``user_id``; the caller must supply
  one explicitly if a user-scoped filter is needed.

<a id="agent_engine_sdk_memory.memory.Memory.get_taxonomic_term"></a>

#### get\_taxonomic\_term

```python
def get_taxonomic_term(domain: str,
                       term: str,
                       user_id: str | None = None,
                       visibility: str | None = None) -> Any | None
```

Get a specific knowledge-base term.

**Raises**:

- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.list_domains"></a>

#### list\_domains

```python
def list_domains(visibility: str | None = None) -> list[str]
```

List all knowledge-base domains.

**Raises**:

- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.discover_procedures"></a>

#### discover\_procedures

```python
def discover_procedures(query: str,
                        user_id: str | None = None,
                        *,
                        visibility: str | None = None,
                        tags: list[str] | None = None,
                        top_k: int = 10,
                        similarity_threshold: float = 0.0,
                        metadata_filter: dict[str, Any] | None = None,
                        include_history: bool = False,
                        include_unset: bool = False) -> list[dict[str, Any]]
```

Discover procedures matching a query without loading full content.

**Arguments**:

- `metadata_filter` - Field-level filter on procedural metadata. Keys are
  fully qualified index paths, so an attribute declared as ``tier``
  in the project's metadata partition configuration is filtered
  as ``{"metadata.tier": "gold"}``; nothing is prefixed for you.
  Keys here are not validated against the declared set -- an
  undeclared or misspelled path is not refused up front, and
  the search fails with ``MemoryServerError``.
- `include_history` - Defaults to ``False``, returning current versions
  only. Set ``True`` to also search retained predecessor versions
  within ``top_k``.
- `include_unset` - With ``metadata_filter``, also return procedures
  that store no value for a filtered field.

<a id="agent_engine_sdk_memory.memory.Memory.get_procedure"></a>

#### get\_procedure

```python
def get_procedure(procedure_name: str,
                  *,
                  user_id: str | None = None,
                  visibility: str | None = None,
                  include_deleted: bool = False) -> Any | None
```

Get a full procedural memory by procedure name.

Procedure names are unique per user within a project, so several users
can hold a procedure of the same name. Without a visibility (or with
``"private"``), this returns the caller's own procedure: ``user_id`` or
the bound user. With ``visibility="shared"`` or ``"org"``, it returns the
most recently updated procedure of that name from any user. Pass
``user_id`` to choose the owner, or list procedures to see all of them.

The name is matched within the first page of the most recently updated
procedures, so in a project with many procedures an older match may not
be found.

**Raises**:

- `MemoryNotSupportedError` - If this handle has no CRUD client configured.

<a id="agent_engine_sdk_memory.memory.Memory.save_procedure"></a>

#### save\_procedure

```python
def save_procedure(*,
                   procedure: str,
                   description: str,
                   content: str,
                   user_id: str | None = None,
                   steps: list[dict[str, Any]] | None = None,
                   resources: list[dict[str, Any]] | None = None,
                   allowed_tools: list[str] | None = None,
                   compatibility: str | None = None,
                   license: str | None = None,
                   trigger_conditions: list[str] | None = None,
                   tags: list[str] | None = None,
                   visibility: str = "private",
                   agent_id: str | None = None,
                   extraction_source: str | None = None,
                   source_format: str | None = None,
                   source_path: str | None = None,
                   metadata: dict[str, Any] | None = None,
                   update_existing: bool = False) -> CreateProceduralResult
```

Create or update a procedural memory.

**Arguments**:

- `visibility` - Access scope of the procedure ("private" or "org").
- `metadata` - Arbitrary key-value metadata persisted on the procedure
  and returned on retrieval; matchable by the retrieval
  ``metadata_filter``. Applies to both create and (in app-bound
  mode) ``update_existing``. Omitting it preserves prior behavior.
- `update_existing` - When True, update the procedure with the same name
  instead of creating a duplicate. Honored only in app-bound mode;
  the HTTP backends serve a create-only route, so Gateway and OE
  modes raise ``MemoryNotSupportedError``.


**Raises**:

- `MemoryIdentityError` - If ``user_id`` is not supplied and cannot be
  resolved from the bound context.
- `MemoryNotSupportedError` - If this handle has no CRUD client configured,
  or if ``update_existing`` is True against an HTTP backend.

<a id="agent_engine_sdk_memory.memory.Memory.save"></a>

#### save

```python
def save(memory_type: str,
         content: str,
         *,
         metadata: Mapping[str, Any] | None = None,
         contextual_metadata: dict[str, Any] | None = None,
         tags: Mapping[str, Any] | None = None) -> CustomMemorySaveResult
```

Save a memory of a declared custom type.

The platform stamps identity (org, project, user) and enforces the
type's declared metadata keys; this method validates only metadata
syntax client-side so mistakes fail fast with server-matching messages.

**Arguments**:

- `memory_type` - A custom type declared in the project's memory
  configuration. Built-in types (semantic, episodic, taxonomic,
  procedural) are rejected — use their dedicated methods.
- `content` - The content to store and embed.
- `metadata` - Declared metadata keys with scalar values. Dotted keys
  ("profile.location") and one-level nested mappings are
  equivalent.
- `contextual_metadata` - Arbitrary additional context; stored as-is,
  never filterable.
- `tags` - Deprecated name of ``metadata``. It emits a
  ``DeprecationWarning`` and is sent to the platform unchanged.


**Raises**:

- `MemoryClientError` - If the type name is built-in/empty, a metadata
  key fails syntax checks, or ``metadata`` and ``tags`` are both
  passed (a ``ValueError`` subclass).
- `MemoryNotSupportedError` - If this handle has no CRUD client, or the
  platform does not support custom memory types or their
  ``metadata`` field.

<a id="agent_engine_sdk_memory.memory.Memory.retrieve"></a>

#### retrieve

```python
def retrieve(
        memory_type: str,
        query: str,
        *,
        metadata_filter: Mapping[str, Any] | None = None,
        top_k: int = 10,
        tags: Mapping[str, Any] | None = None) -> CustomMemoryRetrieveResult
```

Retrieve memories of a declared custom type by semantic query.

Filters are exact-match equality on declared metadata keys; result
ordering may improve between releases and is not contractual.

**Arguments**:

- `memory_type` - A custom type declared in the project's memory
  configuration; one type per call.
- `query` - Query text for semantic search.
- `metadata_filter` - Equality filters on declared metadata keys. Keys
  are full paths, so a key declared as ``tier`` is filtered
  as ``{"metadata.tier": "gold"}``; nothing is prefixed for you.
- `top_k` - Maximum number of results (server enforces 1-100).
- `tags` - Deprecated form of ``metadata_filter`` whose keys carry no
  ``metadata.`` prefix. It emits a ``DeprecationWarning`` and is
  sent to the platform unchanged.


**Raises**:

- `MemoryClientError` - If the type name is built-in/empty, a filter
  key fails syntax checks, or ``metadata_filter`` and ``tags``
  are both passed (a ``ValueError`` subclass).
- `MemoryNotSupportedError` - If this handle has no CRUD client, or the
  platform does not support custom memory types or their
  ``metadata_filter`` field.

<a id="agent_engine_sdk_memory.memory.Memory.build_context"></a>

#### build\_context

```python
def build_context(query: str,
                  user_id: str | None = None,
                  session_id: str | None = None,
                  visibility: str | None = None,
                  metadata_filter: dict[str, Any] | None = None,
                  enabled_sources: set[str] | None = None,
                  *,
                  thread_id: str | None = None,
                  max_tokens: int | None = None,
                  format_style: FormatStyle | str | None = None,
                  include_memories: bool = False,
                  include_unset: bool = False) -> ContextResponse
```

Build a unified memory context across memory types.

Omitted ``enabled_sources`` defaults to ``episodic`` and
``semantic``; pass ``{"stm", "episodic", "semantic"}`` to include
recent ``record_turn`` content.

``thread_id`` is a deprecated alias for ``session_id``; when both are
provided, a non-blank ``session_id`` wins.

**Arguments**:

- `enabled_sources` - Memory sources to include. ``None`` uses the
  server default (episodic, semantic).
- `metadata_filter` - One field-level filter applied to the ``stm``,
  ``episodic``, ``semantic`` and ``procedural`` sources.
  ``taxonomic`` terms are shared across the project and are
  returned unfiltered. Keys are fully qualified index paths, so
  an attribute declared as ``tier`` in the project's metadata
  partition configuration is filtered as
- ```{"metadata.tier"` - "gold"}``; nothing is prefixed for you.
  When ``stm`` is enabled, an undeclared or misspelled path
  raises ``MemoryBadRequestError``. Without ``stm`` the keys are
  *not* validated against the declared set -- a bad path is not
  refused up front, and the call fails with
  ``MemoryServerError``. Use ``build_context_from_sources``
  when you want a bad key refused with a message that names it.
- `include_unset` - With ``metadata_filter``, also return memories that
  store no value for a filtered field.
- `visibility` - When supplied, the ambient (runtime-context) principal
  is not auto-substituted for ``user_id``; the caller must supply
  one explicitly if a user-scoped filter is needed.
- `max_tokens` - Optional gross context-construction budget. Omitted
  (``None``) preserves prior behavior. Non-positive, non-integer,
  non-finite, and bool values raise ``ValueError`` before runtime
  delegation. After retrieval and ranking, the server subtracts a
  500-token formatting reserve, then greedily selects whole memory
  chunks that fit in the remainder. Positive values at or below 500
  leave no budget for memories. Values above 500 can still
  yield empty context when no chunk fits. ``metadata.token_count``
  reports formatted output only and excludes the reserve.
- `format_style` - Output format for the assembled context:
  ``"openai"`` (a chat-message list that keeps STM turn roles),
  ``"claude"`` (an XML string), or ``"jinja2"`` (a markdown
  string). Unknown values raise ``ValueError`` before any request
  is made. Omitted (``None``), the server infers the format from
  its configured model. Caveat: the server currently re-infers
  from its configured model when the explicit value matches its
  default model type, so an explicit ``"openai"`` is honored
  verbatim only on servers with an OpenAI-family model
  configured; ``"claude"`` and ``"jinja2"`` are always honored.
- `include_memories` - When ``True``, the response's
  ``selected_memories`` carries the post-budget ``MemoryChunk``
  list instead of a formatted context, and ``formatted_context``
  is ``None``. Use it to format the memories yourself.

<a id="agent_engine_sdk_memory.memory.Memory.build_context_from_sources"></a>

#### build\_context\_from\_sources

```python
def build_context_from_sources(
        query: str,
        sources: Sequence[SourceSpec],
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        visibility: str | None = None,
        rerank: bool = False,
        thread_id: str | None = None,
        max_tokens: int | None = None,
        format_style: FormatStyle | str | None = None,
        include_memories: bool = False,
        collapse_duplicate_content: bool = True) -> ContextResponse
```

Build a memory context from an explicit, per-source-configured source set.

Unlike :meth:`build_context`, each source in ``sources`` declares its own
retrieval mode, metadata filter, and candidate count. Results are merged
and de-duplicated across sources, optionally reordered by a relevance
rerank, then formatted and budgeted like :meth:`build_context`.
``metadata.ranking_strategy`` and ``metadata.source_outcomes`` report how
the final order was produced and how each source fared.

``thread_id`` is a deprecated alias for ``session_id``; when both are
provided, a non-blank ``session_id`` wins. ``session_id`` is only needed
when the ``stm`` source is requested.

**Arguments**:

- `sources` - One :class:`SourceSpec` per memory source to search. Must be
  non-empty, and each source may appear at most once.
- `rerank` - When ``True``, reorder merged results by a relevance rerank
  if the service is available.
- `max_tokens` - Optional gross context-construction budget; see
  :meth:`build_context`.
- `format_style` - Output format for the assembled context; see
  :meth:`build_context`.
- `include_memories` - When ``True``, the response's
  ``selected_memories`` carries the post-budget ``MemoryChunk``
  list instead of a formatted context; see :meth:`build_context`.
- `collapse_duplicate_content` - When ``True`` (default), collapse a
  memory that restates one from another source — same raw
  messages cited, nearly the same text — when merging results.
  Nothing is collapsed inside one source. Set ``False`` to
  receive every candidate
  each source contributed, up to its ``top_k``; a document
  surfacing from both the vector and text legs is still returned
  once either way. ``max_tokens`` still applies after merging, so
  disabling this may require a larger budget to see every row.


**Raises**:

- `ValueError` - If ``sources`` is empty or lists a source more than once,
  or if ``max_tokens`` is non-positive.
- `MemoryIdentityError` - If a ``stm`` source is requested but no non-blank
  ``session_id`` resolves from the argument or execution context.

<a id="agent_engine_sdk_memory.memory.Memory.search"></a>

#### search

```python
def search(query: str,
           *,
           sources: SearchSource | str | Sequence[SearchSource | str]
           | None = None,
           top_k: int = 10,
           user_id: str | None = None,
           visibility: str | None = None,
           session_id: str | None = None,
           domain: str | None = None,
           tags: list[str] | None = None,
           similarity_threshold: float = 0.0,
           metadata_filter: dict[str, Any] | None = None,
           include_unset: bool = False) -> list[MemoryChunk]
```

Search one or more memory sources and return a single ranked list.

``sources`` defaults to ``[semantic, episodic]``, the two ranked
similarity sources. It accepts a single source (``"semantic"`` or
``SearchSource.SEMANTIC``) or a sequence of them. Requesting a source the
current backend does not serve raises ``MemoryNotSupportedError``; see
``docs/capability-matrix.md`` for current per-backend gaps.
Per-source arguments are forwarded only to the sources that use them:
``session_id`` (episodic), ``domain`` (taxonomic), and ``tags`` /
``similarity_threshold`` (procedural). Results are merged, sorted by
``similarity_score`` (descending, unscored last) and truncated to
``top_k``.

``metadata_filter`` applies to the semantic, episodic and procedural
sources. Taxonomic terms are shared across the project and carry no
metadata keys, so a filter together with the taxonomic source raises
``ValueError`` before any request is made. Keys are fully qualified
index paths -- an attribute declared as ``tier`` is filtered as
``{"metadata.tier": "gold"}``, and nothing is prefixed for you. On the
semantic and episodic sources an undeclared or misspelled path raises
``MemoryBadRequestError``; on the procedural source it is not refused
up front, and the search fails with ``MemoryServerError``.
``include_unset`` also returns memories that store no value for a
filtered field.

When several sources are requested and one of them fails with a
non-retryable server error (HTTP 500, 501 or 505 to 599), the other sources'
results are still returned and a ``MemorySearchWarning`` naming the failed
source is emitted. A retryable 502, 503 or 504, a malformed response body,
every other error, and a server error on every requested source still
raise.

**Raises**:

- `ValueError` - If ``metadata_filter`` is given and the taxonomic source
  is requested.
- `MemoryNotSupportedError` - If a requested source is unavailable in this
  mode. See ``docs/capability-matrix.md`` for current gaps.
- `MemoryServerError` - If every requested source fails on the server, or
  any source returns a retryable or malformed response.

Seam primitives: the immutable request context and the runtime Protocol.

<a id="agent_engine_sdk_memory.protocol.MemoryRequestContext"></a>

## MemoryRequestContext

```python
class MemoryRequestContext(BaseModel)
```

Immutable identity context carried across a memory call.

<a id="agent_engine_sdk_memory.protocol.MemoryRuntime"></a>

## MemoryRuntime

```python
@runtime_checkable
class MemoryRuntime(Protocol)
```

Transport seam every memory backend implements.

Identity is passed as resolved keyword arguments; tenancy is internal to
each runtime.

<a id="agent_engine_sdk_memory.protocol.AmbientIdentityRuntime"></a>

## AmbientIdentityRuntime

```python
@runtime_checkable
class AmbientIdentityRuntime(Protocol)
```

Optional capability: a runtime that can supply per-call ambient identity.

Not all runtimes carry ambient identity — only app-bound runtimes running
inside the platform stack have access to per-request contextvars. This is a
separate Protocol (not merged into ``MemoryRuntime``) so the facade can
detect the capability without requiring every runtime to implement it.

<a id="agent_engine_sdk_memory.protocol.RunMetadataRuntime"></a>

## RunMetadataRuntime

```python
@runtime_checkable
class RunMetadataRuntime(Protocol)
```

Optional capability: a runtime that records an agent run's turns itself.

Only the app-bound runtime writes turns on the agent's behalf, so only it
can stamp metadata on them. A separate Protocol for the same reason as
``AmbientIdentityRuntime``.

<a id="agent_engine_sdk_memory.protocol.MemoryCrudClient"></a>

## MemoryCrudClient

```python
@runtime_checkable
class MemoryCrudClient(Protocol)
```

CRUD seam the facade's type-specific conveniences delegate to.

Like ``MemoryRuntime``, tenancy is internal to each implementation: the
method shapes mirror ``MemoryClient`` with ``org_id``/``project_id``
stripped, so the raw HTTP client never satisfies this Protocol — each
transport wires in an adapter that supplies tenancy itself.

<a id="agent_engine_sdk_memory.protocol.MemoryCrudClient.create_custom"></a>

#### create\_custom

```python
def create_custom(
        *,
        memory_type: str,
        content: str,
        metadata: Mapping[str, Any] | None = None,
        contextual_metadata: dict[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None) -> CustomMemorySaveResult
```

Save a custom-type memory. Identity is stamped by the platform.

<a id="agent_engine_sdk_memory.protocol.MemoryCrudClient.retrieve_custom"></a>

#### retrieve\_custom

```python
def retrieve_custom(
        *,
        memory_type: str,
        query: str,
        metadata_filter: Mapping[str, Any] | None = None,
        top_k: int = 10,
        tags: Mapping[str, Any] | None = None) -> CustomMemoryRetrieveResult
```

Retrieve custom-type memories. Identity is stamped by the platform.

Exceptions raised by the memory seam.

<a id="agent_engine_sdk_memory.errors.MemoryIdentityError"></a>

## MemoryIdentityError

```python
class MemoryIdentityError(ValueError)
```

Raised when a required identity dimension cannot be resolved.

<a id="agent_engine_sdk_memory.errors.MemoryClientError"></a>

## MemoryClientError

```python
class MemoryClientError(ValueError)
```

Base for pre-HTTP client/usage errors (no status code or response body).

Subclasses ``ValueError`` so callers that guard client-side validation with
a plain ``except ValueError`` keep working.

<a id="agent_engine_sdk_memory.errors.MemoryNotSupportedError"></a>

## MemoryNotSupportedError

```python
class MemoryNotSupportedError(MemoryClientError)
```

Raised when an operation is unavailable in the active transport mode.

This is a client-side capability check raised before any HTTP request is
attempted, so it carries no status code or response body.

<a id="agent_engine_sdk_memory.errors.MemoryAPIError"></a>

## MemoryAPIError

```python
class MemoryAPIError(Exception)
```

Base for typed transport errors from the HTTP memory transports.

<a id="agent_engine_sdk_memory.errors.MemoryAuthError"></a>

## MemoryAuthError

```python
class MemoryAuthError(MemoryAPIError)
```

Raised for 401 / 403 responses.

<a id="agent_engine_sdk_memory.errors.MemoryNotProvisionedError"></a>

## MemoryNotProvisionedError

```python
class MemoryNotProvisionedError(MemoryAPIError)
```

Raised when the project's memory runtime is not yet reachable.

<a id="agent_engine_sdk_memory.errors.MemoryBadRequestError"></a>

## MemoryBadRequestError

```python
class MemoryBadRequestError(MemoryAPIError)
```

Raised for 4xx responses other than auth / not-provisioned.

<a id="agent_engine_sdk_memory.errors.MemoryRouteNotFoundError"></a>

## MemoryRouteNotFoundError

```python
class MemoryRouteNotFoundError(MemoryBadRequestError)
```

Raised when a core-loop request 404s, hinting a route-shape mismatch.

The SDK selects the route shape from ``project_id`` presence (set =>
project-scoped Gateway routes; empty => flat OE routes). A 404 on a core-loop
POST most often means that shape does not match the backend the ``base_url``
points at, so this carries a directional, actionable hint rather than the
opaque 404. It subclasses ``MemoryBadRequestError`` so existing 4xx handling
still catches it.

<a id="agent_engine_sdk_memory.errors.MemoryServerError"></a>

## MemoryServerError

```python
class MemoryServerError(MemoryAPIError)
```

Raised for 5xx responses, and for success responses whose body is
unparseable or has an unexpected shape.

<a id="agent_engine_sdk_memory.errors.MemoryConnectionError"></a>

## MemoryConnectionError

```python
class MemoryConnectionError(MemoryAPIError)
```

Raised when the transport fails to reach the memory backend (connect/timeout).

<a id="agent_engine_sdk_memory.errors.MemorySearchWarning"></a>

## MemorySearchWarning

```python
class MemorySearchWarning(UserWarning)
```

Emitted when ``Memory.search`` leaves out a source that failed on the server.

Canonical Pydantic models for Memory API.

These models define the request/response types for the Memory Server HTTP API
and are used by both MemoryClient and the server routes.

Single source of truth for Memory API types.

<a id="agent_engine_sdk_memory.models.WriteTurnResult"></a>

## WriteTurnResult

```python
class WriteTurnResult(BaseModel)
```

Result of writing a conversation turn.

<a id="agent_engine_sdk_memory.models.CreateSemanticResult"></a>

## CreateSemanticResult

```python
class CreateSemanticResult(BaseModel)
```

Result of creating a semantic memory.

<a id="agent_engine_sdk_memory.models.BulkCreateSemanticResult"></a>

## BulkCreateSemanticResult

```python
class BulkCreateSemanticResult(BaseModel)
```

Result of bulk creating semantic memories.

<a id="agent_engine_sdk_memory.models.CreateEpisodicResult"></a>

## CreateEpisodicResult

```python
class CreateEpisodicResult(BaseModel)
```

Result of creating an episodic memory.

<a id="agent_engine_sdk_memory.models.CreateTaxonomicResult"></a>

## CreateTaxonomicResult

```python
class CreateTaxonomicResult(BaseModel)
```

Result of creating a taxonomic memory.

<a id="agent_engine_sdk_memory.models.CreateProceduralResult"></a>

## CreateProceduralResult

```python
class CreateProceduralResult(BaseModel)
```

Result of creating a procedural memory.

<a id="agent_engine_sdk_memory.models.CreateUserContextResult"></a>

## CreateUserContextResult

```python
class CreateUserContextResult(BaseModel)
```

Result of creating a user context memory.

<a id="agent_engine_sdk_memory.models.CreateSnapshotResult"></a>

## CreateSnapshotResult

```python
class CreateSnapshotResult(BaseModel)
```

Result of creating a snapshot memory.

<a id="agent_engine_sdk_memory.models.PromoteSnapshotResult"></a>

## PromoteSnapshotResult

```python
class PromoteSnapshotResult(BaseModel)
```

Result of promoting STM to snapshot.

<a id="agent_engine_sdk_memory.models.DeleteResult"></a>

## DeleteResult

```python
class DeleteResult(BaseModel)
```

Result of a delete operation.

<a id="agent_engine_sdk_memory.models.InternalStateResult"></a>

## InternalStateResult

```python
class InternalStateResult(BaseModel)
```

Result of updating internal state.

Returns key information for verification:
- session_id: Which session was updated
- version: New version number (increments on each update)
- token_count: Token count of the new content
- content_hash: SHA256[:16] for integrity verification

<a id="agent_engine_sdk_memory.models.ISGenerationResult"></a>

## ISGenerationResult

```python
class ISGenerationResult(BaseModel)
```

Result of automatic IS generation via generate_is_from_turn().

Tracks whether the update happened, was skipped, or coalesced.

<a id="agent_engine_sdk_memory.models.MemorySource"></a>

## MemorySource

```python
class MemorySource(str, Enum)
```

Source type for memory chunks.

<a id="agent_engine_sdk_memory.models.SearchSource"></a>

## SearchSource

```python
class SearchSource(str, Enum)
```

A memory source that ``Memory.search`` can query.

Mirrors ``MemorySource`` minus ``STM`` (short-term turns are not a search
target). Callers may pass either the enum or its string value.

<a id="agent_engine_sdk_memory.models.RetrievalMode"></a>

## RetrievalMode

```python
class RetrievalMode(str, Enum)
```

How a single source is searched in per-source context building.

``TEXT`` is lexical (``$search``), ``SEMANTIC`` is vector (``$vectorSearch``),
and ``HYBRID`` fuses both. Callers may pass either the enum or its string
value.

<a id="agent_engine_sdk_memory.models.FormatStyle"></a>

## FormatStyle

```python
class FormatStyle(str, Enum)
```

Output format for built context.

Mirrors the server's format styles: ``OPENAI`` is a chat-message list that
keeps STM turn roles, ``CLAUDE`` an XML string, and ``JINJA2`` a markdown
string. Callers may pass either the enum or its string value.

<a id="agent_engine_sdk_memory.models.SourceSpec"></a>

## SourceSpec

```python
class SourceSpec(BaseModel)
```

Per-source retrieval configuration for ``Memory.build_context_from_sources``.

Each enabled source declares its own retrieval mode, metadata filter, and
candidate count, unlike ``build_context`` where one filter and one mode apply
to every source.

A ``metadata_filter`` key is the *fully qualified index path*, not the bare
attribute name from the project config. An attribute declared as ``tier`` is
indexed at ``metadata.tier``, and that is what the filter must say -- nothing
is prefixed for you::

    # project config declares metadata partition keys: tier, score
    SourceSpec(
        source="semantic",
        mode="hybrid",
        metadata_filter={"metadata.tier": "gold", "metadata.score": {"$gt": 0.8}},
    )

Unlike ``build_context``'s single filter, these keys are validated: an
undeclared or misspelled path raises ``MemoryBadRequestError`` listing the
declared paths, so a typo fails at the call instead of silently narrowing the
result set.

<a id="agent_engine_sdk_memory.models.MemoryChunk"></a>

## MemoryChunk

```python
class MemoryChunk(BaseModel)
```

Unified representation of memory from any source (STM, episodic, semantic).

This model provides a common interface for memory chunks retrieved from
different memory types, enabling uniform processing in the retrieval pipeline.

<a id="agent_engine_sdk_memory.models.MemoryChunk.org_id"></a>

#### org\_id

```python
@property
def org_id() -> str | None
```

Get org_id from metadata if available.

<a id="agent_engine_sdk_memory.models.SourceOutcome"></a>

## SourceOutcome

```python
class SourceOutcome(TypedDict)
```

One entry of ``ContextMetadata.source_outcomes`` — what happened for a
single source on the per-source context path.

The wire shape the server emits (per-source builder serializes its internal
``SourceOutcome`` dataclass to this dict). Enum-valued fields arrive as their
string values. ``error`` is ``None`` unless the source failed; a
``requested_mode``/``effective_mode`` mismatch flags a source that ran in a
degraded mode. ``retryable`` is true only for a first-use lazy index
build — retry shortly rather than treat the empty contribution as
"no memories". Absent from older servers, so treat a missing key as false.

<a id="agent_engine_sdk_memory.models.ContextMetadata"></a>

## ContextMetadata

```python
class ContextMetadata(BaseModel)
```

Metadata about the context building process.

Provides information about token usage, memory counts, and timing.

<a id="agent_engine_sdk_memory.models.ContextResponse"></a>

## ContextResponse

```python
class ContextResponse(BaseModel)
```

Final response model for context building.

Contains the formatted context, or the selected memories when the request set
``include_memories``, and metadata about the retrieval process.

<a id="agent_engine_sdk_memory.models.CustomMemorySaveResult"></a>

## CustomMemorySaveResult

```python
class CustomMemorySaveResult(BaseModel)
```

Result of saving a custom-type memory.

<a id="agent_engine_sdk_memory.models.RetrievedCustomMemory"></a>

## RetrievedCustomMemory

```python
class RetrievedCustomMemory(BaseModel)
```

One retrieved custom-type memory.

<a id="agent_engine_sdk_memory.models.CustomMemoryRetrieveResult"></a>

## CustomMemoryRetrieveResult

```python
class CustomMemoryRetrieveResult(BaseModel)
```

Result of retrieving custom-type memories.

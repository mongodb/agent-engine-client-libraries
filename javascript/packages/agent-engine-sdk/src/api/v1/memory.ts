/**
 * Canonical types for the Memory Server HTTP API.
 *
 * Single source of truth for result shapes returned by the memory server.
 * Consumed by MemoryClient and by framework SDK adapters (e.g. sdk-langgraph).
 */

import { z } from "zod";
import { DateFromStringSchema } from "../../models.js";

// =============================================================================
// Result models
//
// All response schemas use `z.looseObject` so unknown fields added by the
// server are preserved on the parsed result, rather than silently dropped.
// Request/config schemas (ContextConfigSchema) use strict object semantics.
// =============================================================================

export const WriteTurnResultSchema = z.looseObject({
  id: z.string(),
  session_id: z.string(),
  turn_seq: z.number(),
  acknowledged: z.boolean(),
});
export type WriteTurnResult = z.infer<typeof WriteTurnResultSchema>;

export const CreateSemanticResultSchema = z.looseObject({
  id: z.string().nullable(),
  operation_id: z.string().nullable().optional(),
  operation_status: z.string().nullable().optional(),
  label: z.string(),
  has_embedding: z.boolean(),
  acknowledged: z.boolean(),
});
export type CreateSemanticResult = z.infer<typeof CreateSemanticResultSchema>;

export const BulkCreateSemanticResultSchema = z.looseObject({
  created_count: z.number(),
  skipped_count: z.number(),
  created_ids: z.array(z.string()),
  skipped_labels: z.array(z.string()),
  has_embeddings: z.boolean(),
  acknowledged: z.boolean(),
  accepted_operations: z.array(CreateSemanticResultSchema).default([]),
  idempotency_key: z.string().nullable().optional(),
});
export type BulkCreateSemanticResult = z.infer<
  typeof BulkCreateSemanticResultSchema
>;

export const MemoryWithdrawalResultSchema = z.looseObject({
  _id: z.string(),
  memory_lineage_id: z.string(),
  version: z.number().int(),
  is_latest: z.literal(false),
  lineage_status: z.literal("withdrawn"),
  withdrawn_at: z.string(),
});
export type MemoryWithdrawalResult = z.infer<
  typeof MemoryWithdrawalResultSchema
>;

export const ReplacementDecisionSchema = z.looseObject({
  method: z.string(),
  action: z.string(),
  reason: z.string(),
  changed_at: z.string(),
  previous_version_id: z.string(),
  version_id: z.string(),
});
export type ReplacementDecision = z.infer<typeof ReplacementDecisionSchema>;

export const SemanticHistoryPageSchema = z.looseObject({
  entries: z.array(
    z.looseObject({
      id: z.string(),
      memory_lineage_id: z.string(),
      version: z.number().int(),
      is_latest: z.boolean(),
      consolidation_decision: ReplacementDecisionSchema.nullish(),
    }),
  ),
  count: z.number().int().nonnegative(),
  next_cursor: z.string().nullable(),
  withdrawal: z
    .object({
      lineage_status: z.literal("withdrawn"),
      withdrawn_at: z.string().nullable(),
    })
    .nullable()
    .optional(),
  replacement_decision: ReplacementDecisionSchema.nullish(),
});
export type SemanticHistoryPage = z.infer<typeof SemanticHistoryPageSchema>;

export const ProceduralHistoryPageSchema = SemanticHistoryPageSchema;
export type ProceduralHistoryPage = z.infer<typeof ProceduralHistoryPageSchema>;

export const CreateEpisodicResultSchema = z.looseObject({
  id: z.string(),
  title: z.string(),
  has_embedding: z.boolean(),
  acknowledged: z.boolean(),
});
export type CreateEpisodicResult = z.infer<typeof CreateEpisodicResultSchema>;

export const CreateTaxonomicResultSchema = z.looseObject({
  id: z.string(),
  domain: z.string(),
  term: z.string(),
  has_embedding: z.boolean(),
  acknowledged: z.boolean(),
});
export type CreateTaxonomicResult = z.infer<typeof CreateTaxonomicResultSchema>;

export const CreateProceduralResultSchema = z.looseObject({
  id: z.string(),
  procedure: z.string(),
  has_embedding: z.boolean(),
  acknowledged: z.boolean(),
});
export type CreateProceduralResult = z.infer<
  typeof CreateProceduralResultSchema
>;

export const CreateUserContextResultSchema = z.looseObject({
  id: z.string(),
  context_key: z.string(),
  acknowledged: z.boolean(),
});
export type CreateUserContextResult = z.infer<
  typeof CreateUserContextResultSchema
>;

export const CreateSnapshotResultSchema = z.looseObject({
  id: z.string(),
  session_id: z.string(),
  message_count: z.number(),
  has_embedding: z.boolean(),
  embedding_strategy: z.string().optional(),
  snapshot_reason: z.string(),
  acknowledged: z.boolean(),
});
export type CreateSnapshotResult = z.infer<typeof CreateSnapshotResultSchema>;

export const PromoteSnapshotResultSchema = z.looseObject({
  snapshot_id: z.string().optional(),
  session_id: z.string(),
  promoted_count: z.number(),
  reason: z.string(),
  has_embedding: z.boolean().default(false),
  acknowledged: z.boolean(),
});
export type PromoteSnapshotResult = z.infer<typeof PromoteSnapshotResultSchema>;

export const DeleteResultSchema = z.looseObject({
  deleted_count: z.number(),
  acknowledged: z.boolean(),
});
export type DeleteResult = z.infer<typeof DeleteResultSchema>;

export const InternalStateResultSchema = z.looseObject({
  session_id: z.string(),
  version: z.number(),
  token_count: z.number(),
  content_hash: z.string(),
  previous_version: z.number().optional(),
  was_noop: z.boolean(),
  acknowledged: z.boolean(),
});
export type InternalStateResult = z.infer<typeof InternalStateResultSchema>;

export const ISGenerationResultSchema = z.looseObject({
  updated: z.boolean(),
  version: z.number().optional(),
  token_count: z.number().optional(),
  content_hash: z.string().optional(),
  previous_version: z.number().optional(),
  was_noop: z.boolean(),
  coalesced: z.boolean(),
  skipped_reason: z.string().optional(),
  next_update_at: z.string().optional(),
  model_id: z.string().optional(),
  events_hash: z.string().optional(),
});
export type ISGenerationResult = z.infer<typeof ISGenerationResultSchema>;

export const TagScalarSchema = z.union([z.string(), z.number(), z.boolean()]);
export type TagScalar = z.infer<typeof TagScalarSchema>;

// A platform release that predates the metadata rename answers with `tags`
// only, and callers written for it read `tags`, so each name fills the other.
function mirrorMetadataAndTags(value: unknown): unknown {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return value;
  }
  const body = value as Record<string, unknown>;
  if (body.metadata !== undefined && body.tags === undefined) {
    return { ...body, tags: body.metadata };
  }
  if (body.tags !== undefined && body.metadata === undefined) {
    return { ...body, metadata: body.tags };
  }
  return value;
}

// Deliberate deviation from the module's looseObject convention: these
// custom-type schemas stay strict so the server's internal similarity ranking
// `score` never leaks into the public result shape. The trade-off is that
// future additive server fields are dropped rather than preserved.
export const CustomMemorySaveResultSchema = z.preprocess(
  mirrorMetadataAndTags,
  z.object({
    id: z.string(),
    type: z.string(),
    metadata: z.record(z.string(), TagScalarSchema),
    /** @deprecated Use `metadata`; it holds the same values. */
    tags: z.record(z.string(), TagScalarSchema),
    has_embedding: z.boolean(),
  }),
);
export type CustomMemorySaveResult = z.infer<
  typeof CustomMemorySaveResultSchema
>;

export const RetrievedCustomMemorySchema = z.preprocess(
  mirrorMetadataAndTags,
  z.object({
    id: z.string(),
    type: z.string(),
    content: z.string(),
    metadata: z.record(z.string(), TagScalarSchema),
    /** @deprecated Use `metadata`; it holds the same values. */
    tags: z.record(z.string(), TagScalarSchema),
    contextual_metadata: z.record(z.string(), z.unknown()).nullish(),
    user_id: z.string().nullish(),
    agent_id: z.string().nullish(),
  }),
);
export type RetrievedCustomMemory = z.infer<typeof RetrievedCustomMemorySchema>;

export const CustomMemoryRetrieveResultSchema = z.object({
  results: z.array(RetrievedCustomMemorySchema),
  count: z.number(),
});
export type CustomMemoryRetrieveResult = z.infer<
  typeof CustomMemoryRetrieveResultSchema
>;

// =============================================================================
// Retrieval enums
// =============================================================================

export const MemorySourceSchema = z.enum([
  "stm",
  "episodic",
  "semantic",
  "taxonomic",
  "procedural",
]);
export type MemorySource = z.infer<typeof MemorySourceSchema>;
export const MemorySource = {
  STM: "stm" as const,
  EPISODIC: "episodic" as const,
  SEMANTIC: "semantic" as const,
  TAXONOMIC: "taxonomic" as const,
  PROCEDURAL: "procedural" as const,
} as const;

export const FormatStyleSchema = z.enum(["openai", "claude", "jinja2"]);
export type FormatStyle = z.infer<typeof FormatStyleSchema>;
export const FormatStyle = {
  OPENAI: "openai" as const,
  CLAUDE: "claude" as const,
  JINJA2: "jinja2" as const,
} as const;

export const ModelTypeSchema = z.enum([
  "openai",
  "claude",
  "anthropic",
  "gemini",
  "generic",
]);
export type ModelType = z.infer<typeof ModelTypeSchema>;
export const ModelType = {
  OPENAI: "openai" as const,
  CLAUDE: "claude" as const,
  ANTHROPIC: "anthropic" as const,
  GEMINI: "gemini" as const,
  GENERIC: "generic" as const,
} as const;

// =============================================================================
// Retrieval models
// =============================================================================

/** Unified representation of a retrieved memory chunk across all memory types. */
export const MemoryChunkSchema = z.looseObject({
  id: z.string(),
  content: z.string(),
  source: MemorySourceSchema,
  timestamp: DateFromStringSchema,
  embedding: z.array(z.number()).optional(),
  similarity_score: z.number().optional(),
  metadata: z.record(z.string(), z.unknown()).optional(),
});
export type MemoryChunk = z.infer<typeof MemoryChunkSchema>;

const lowerCaseStrings = (v: unknown): unknown =>
  typeof v === "string" ? v.toLowerCase() : v;
const dedupSources = (arr: MemorySource[]): MemorySource[] =>
  Array.from(new Set(arr));

/** Configuration for context building requests. */
export const ContextConfigSchema = z
  .object({
    max_tokens: z.number().int().min(1).default(16000),
    token_buffer: z.number().int().min(0).default(500),
    format_style: z
      .preprocess(lowerCaseStrings, FormatStyleSchema)
      .default(FormatStyle.OPENAI),
    model_type: z
      .preprocess(lowerCaseStrings, ModelTypeSchema)
      .default(ModelType.OPENAI),
    similarity_threshold: z.number().min(0).max(1).default(0),
    ranking_weights: z.record(z.string(), z.number()).default({}),
    enabled_sources: z
      .array(MemorySourceSchema)
      .transform(dedupSources)
      .default([MemorySource.EPISODIC, MemorySource.SEMANTIC]),
    include_memories: z.boolean().default(false),
  })
  .refine((data) => data.enabled_sources.length > 0, {
    message: "enabled_sources cannot be empty",
    path: ["enabled_sources"],
  });
export type ContextConfig = z.infer<typeof ContextConfigSchema>;

/** Metadata about a context build response (token counts, per-source counts, timing). */
export const ContextMetadataSchema = z.looseObject({
  token_count: z.number().int().min(0).default(0),
  memory_counts: z.record(z.string(), z.number()).default({}),
  timing: z.record(z.string(), z.number()).default({}),
});
export type ContextMetadata = z.infer<typeof ContextMetadataSchema>;

/**
 * Response from a context build request: the formatted context, or with
 * `include_memories` the selected memories in its place, plus retrieval metadata.
 */
export const ContextResponseSchema = z
  .looseObject({
    // `null` when include_memories=true: the server returns the selected memories
    // instead of formatting them.
    formatted_context: z
      .union([z.string(), z.array(z.record(z.string(), z.unknown()))])
      .nullish(),
    metadata: ContextMetadataSchema,
    // `null` unless include_memories=true.
    selected_memories: z.array(MemoryChunkSchema).nullish(),
  })
  .refine(
    (response) =>
      response.formatted_context != null || response.selected_memories != null,
    {
      message: "context response needs formatted_context or selected_memories",
    },
  );
export type ContextResponse = z.infer<typeof ContextResponseSchema>;

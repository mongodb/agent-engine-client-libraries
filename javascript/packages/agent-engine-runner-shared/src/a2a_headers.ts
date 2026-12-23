/**
 * `headers` without the platform-internal `a2a-` entries. The prefix is
 * matched case-insensitively, as the Orchestration Engine matches it.
 *
 * Kept out of the package index so it does not become public API.
 */
export function withoutA2AHeaders(
  headers: Record<string, string>,
): Record<string, string> {
  return Object.fromEntries(
    Object.entries(headers).filter(
      ([key]) => !key.toLowerCase().startsWith("a2a-"),
    ),
  );
}

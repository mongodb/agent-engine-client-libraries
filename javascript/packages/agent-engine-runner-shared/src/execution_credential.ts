import { AsyncLocalStorage } from "node:async_hooks";
import { inspect } from "node:util";

/**
 * The OE reads this exact name (orchestration-engine internal/auth
 * HeaderExecutionToken). Reserved: callers and tenants may never set it.
 */
export const EXECUTION_TOKEN_HEADER = "X-Agent-Engine-Execution-Token";
const RESERVED_HEADER_KEY = EXECUTION_TOKEN_HEADER.toLowerCase();

// Invariant: origin matching must agree with the Python runner, case for case,
// on shared-test-fixtures/execution_token_origin_cases.json.
function originOf(url: string | URL): string | null {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
  if (!parsed.hostname) return null;
  const scheme = parsed.protocol.slice(0, -1);
  const port = parsed.port || (scheme === "https" ? "443" : "80");
  return `${scheme}://${parsed.hostname}:${port}`;
}

/** A turn's token plus the OE origins it may be presented to. */
export class ExecutionCredential {
  // Invariant: the token stays an ES private field, which JSON.stringify,
  // pino, and util.inspect never read.
  readonly #token: string;
  readonly trustedOrigins: ReadonlySet<string>;

  private constructor(token: string, trustedOrigins: ReadonlySet<string>) {
    this.#token = token;
    this.trustedOrigins = trustedOrigins;
  }

  /**
   * Build the credential for a dispatch, or null when there is nothing to
   * send. `oeUrls` must already be trusted: the resolved service URL and the
   * validated owner URL. An older OE, `agentengine dev up`, and stage `off`
   * send no token, and the runner then behaves exactly as before.
   */
  static forOe(
    token: string | null | undefined,
    ...oeUrls: (string | null | undefined)[]
  ): ExecutionCredential | null {
    if (!token) return null;
    const origins = new Set<string>();
    for (const url of oeUrls) {
      const origin = url ? originOf(url) : null;
      if (origin !== null) origins.add(origin);
    }
    if (origins.size === 0) return null;
    return new ExecutionCredential(token, origins);
  }

  get token(): string {
    return this.#token;
  }

  trusts(url: string | URL): boolean {
    const origin = originOf(url);
    return origin !== null && this.trustedOrigins.has(origin);
  }

  toJSON(): Record<string, unknown> {
    return { token: "<redacted>", trustedOrigins: [...this.trustedOrigins] };
  }

  [inspect.custom](): string {
    return `ExecutionCredential(token=<redacted>, trustedOrigins=${JSON.stringify([...this.trustedOrigins].sort())})`;
  }
}

const storage = new AsyncLocalStorage<ExecutionCredential | null>();

/** Framework-internal. The credential bound to the current async frame. */
export function getExecutionCredential(): ExecutionCredential | null {
  return storage.getStore() ?? null;
}

/**
 * Framework-internal. Run `fn` with `credential` bound.
 *
 * Work that runs outside the turn's frame — a response `finish` listener, a
 * heartbeat timer, a callback redelivery — captures the credential when it is
 * created and re-binds it here around its send. Null still binds, so such
 * work never inherits an unrelated caller's credential.
 */
export function runWithExecutionCredential<T>(
  credential: ExecutionCredential | null,
  fn: () => T,
): T {
  return storage.run(credential, fn);
}

/**
 * Set the reserved header on an outbound request, or make sure it is absent.
 *
 * A value already on the request is always removed first: whatever set it is
 * not the runner's credential holder, and leaving it would let a tool, MCP
 * server, or LLM URL receive (or forge) the credential.
 */
export function applyExecutionCredential(
  headers: Record<string, string>,
  url: string | URL,
): void {
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() === RESERVED_HEADER_KEY) delete headers[key];
  }
  const credential = getExecutionCredential();
  if (credential?.trusts(url)) {
    headers[EXECUTION_TOKEN_HEADER] = credential.token;
  }
}

/** Drop a caller-supplied header that uses the reserved name, in any case. */
export function stripReservedCustomHeaders(
  headers: Record<string, string>,
): Record<string, string> {
  return Object.fromEntries(
    Object.entries(headers).filter(
      ([key]) => key.toLowerCase() !== RESERVED_HEADER_KEY,
    ),
  );
}

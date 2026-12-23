/** Reader and reconciler for `mcp-tools.lock.json`; schema: `client-libraries/agentengine-cli/internal/mcplock/types.go`. */

import * as fs from "node:fs";
import * as nodePath from "node:path";

import type { RuntimeMCPConfig } from "./agent_config.js";
import {
  MCPConfigError,
  bindMcpTools,
  discoverMcpTools,
  normalizeMcpToolAnnotations,
  type MCPToolBinding,
} from "./mcp_tools.js";

export const LOCK_FILE_NAME = "mcp-tools.lock.json";
export const LOCK_VERSION = 1;
export const MAX_LOCK_BYTES = 1024 * 1024;

/** Raised when the lock is missing, unreadable, or disagrees with `agent.yaml`. */
export class McpLockError extends MCPConfigError {
  constructor(message: string) {
    super(message);
    this.name = "McpLockError";
  }
}

export interface McpLockTool {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
  readonly annotations?: Record<string, unknown>;
}

export interface McpLockServer {
  readonly name: string;
  readonly url: string;
  readonly resource: string;
  readonly tools: readonly McpLockTool[];
}

export interface McpLock {
  readonly servers: ReadonlyMap<string, McpLockServer>;
}

function invalid(detail: string): McpLockError {
  return new McpLockError(`${LOCK_FILE_NAME} is invalid: ${detail}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requiredString(value: unknown, field: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw invalid(`${field} must be a non-empty string`);
  }
  return value;
}

function optionalString(value: unknown, field: string): string {
  if (value === undefined || value === null) return "";
  if (typeof value !== "string") throw invalid(`${field} must be a string`);
  return value;
}

function parseTool(serverName: string, raw: unknown): McpLockTool {
  if (!isRecord(raw)) {
    throw invalid(`server '${serverName}' has a tool that is not an object`);
  }
  const name = requiredString(raw["name"], `server '${serverName}' tool name`);
  const where = `server '${serverName}' tool '${name}'`;
  const schema = raw["input_schema"];
  if (!isRecord(schema)) {
    throw invalid(`${where} input_schema must be an object`);
  }
  const rawAnnotations = raw["annotations"];
  if (
    rawAnnotations !== undefined &&
    rawAnnotations !== null &&
    !isRecord(rawAnnotations)
  ) {
    throw invalid(`${where} annotations must be an object`);
  }
  const annotations = normalizeMcpToolAnnotations(rawAnnotations);
  return {
    name,
    description: optionalString(raw["description"], `${where} description`),
    inputSchema: schema,
    ...(annotations !== undefined && { annotations }),
  };
}

function parseServer(raw: unknown): McpLockServer {
  if (!isRecord(raw)) throw invalid("a server entry is not an object");
  const name = requiredString(raw["name"], "server name");
  const url = requiredString(raw["url"], `server '${name}' url`);
  const parsed = URL.canParse(url) ? new URL(url) : null;
  if (
    parsed === null ||
    (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
    !parsed.hostname
  ) {
    throw invalid(`server '${name}' url must be an absolute http(s) URL`);
  }
  const rawTools = raw["tools"];
  if (!Array.isArray(rawTools)) {
    throw invalid(`server '${name}' tools must be a list`);
  }
  const tools = rawTools.map((tool) => parseTool(name, tool));
  if (new Set(tools.map((tool) => tool.name)).size !== tools.length) {
    throw invalid(`server '${name}' lists a tool more than once`);
  }
  return {
    name,
    url,
    resource: optionalString(raw["resource"], `server '${name}' resource`),
    tools,
  };
}

function shortJson(value: unknown): string {
  const text = JSON.stringify(value) ?? "undefined";
  return text.length <= 32 ? text : `${typeof value} value`;
}

export function parseMcpLock(text: string): McpLock {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    // V8's message quotes a snippet of the file, so none of it is repeated.
    throw invalid("not valid JSON");
  }
  if (!isRecord(data)) throw invalid("top level must be an object");
  if (data["version"] !== LOCK_VERSION) {
    throw invalid(
      `unsupported version ${shortJson(data["version"])}, expected ${LOCK_VERSION}`,
    );
  }
  const rawServers = data["servers"];
  if (!Array.isArray(rawServers)) throw invalid("servers must be a list");
  const servers = new Map<string, McpLockServer>();
  for (const raw of rawServers) {
    const server = parseServer(raw);
    if (servers.has(server.name)) {
      throw invalid(`server '${server.name}' appears more than once`);
    }
    servers.set(server.name, server);
  }
  return { servers };
}

/**
 * Read the lock beside `agentYamlPath`; `null` when there is none.
 */
export function loadMcpLock(agentYamlPath: string | null): McpLock | null {
  if (agentYamlPath === null) return null;
  const path = nodePath.join(nodePath.dirname(agentYamlPath), LOCK_FILE_NAME);
  let fd: number;
  try {
    // O_NOFOLLOW rejects a symlink; O_NONBLOCK keeps a FIFO from blocking the open.
    fd = fs.openSync(
      path,
      fs.constants.O_RDONLY |
        fs.constants.O_NOFOLLOW |
        (fs.constants.O_NONBLOCK ?? 0),
    );
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return null;
    throw invalid(`cannot read ${path} (not a readable regular file: ${code})`);
  }
  let raw: Buffer;
  try {
    const info = fs.fstatSync(fd);
    if (!info.isFile()) throw invalid(`${path} is not a regular file`);
    if (info.size > MAX_LOCK_BYTES) {
      throw invalid(`${path} is larger than ${MAX_LOCK_BYTES} bytes`);
    }
    raw = Buffer.alloc(MAX_LOCK_BYTES + 1);
    const read = fs.readSync(fd, raw, 0, raw.length, 0);
    raw = raw.subarray(0, read);
  } catch (err) {
    if (err instanceof McpLockError) throw err;
    throw invalid(
      `cannot read ${path} (${(err as NodeJS.ErrnoException).code ?? "read error"})`,
    );
  } finally {
    fs.closeSync(fd);
  }
  if (raw.length > MAX_LOCK_BYTES) {
    throw invalid(`${path} is larger than ${MAX_LOCK_BYTES} bytes`);
  }
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(raw);
  } catch {
    throw invalid(`${path} is not valid UTF-8`);
  }
  return parseMcpLock(text);
}

/**
 * Throw `McpLockError` unless `lock` agrees with `agent.yaml`.
 *
 * Every server with no `url` needs a lock entry; every lock entry needs a
 * configured server, the same `url` when one is configured, and exactly the
 * server's `allowed_tools` when those are set. Runtimes run it before binding
 * tools and the Tool Pod at startup, so both refuse the same lock.
 */
export function checkMcpLock(
  config: RuntimeMCPConfig,
  lock: McpLock | null,
): void {
  const servers = Object.entries(config.servers);
  const brokerBound = servers
    .filter(([, server]) => server.url === null)
    .map(([name]) => name);
  const locked: ReadonlyMap<string, McpLockServer> = lock?.servers ?? new Map();

  if (brokerBound.length > 0 && lock === null) {
    throw new McpLockError(
      `${LOCK_FILE_NAME} is required for the OAuth app servers ` +
        `${[...brokerBound].sort().join(", ")} and was not found next to agent.yaml; ` +
        "run `agentengine agent mcp lock`",
    );
  }
  for (const name of brokerBound) {
    if (!locked.has(name)) {
      throw new McpLockError(
        `${LOCK_FILE_NAME} has no entry for server '${name}'`,
      );
    }
  }
  for (const name of [...locked.keys()].sort()) {
    if (!Object.hasOwn(config.servers, name)) {
      throw new McpLockError(
        `${LOCK_FILE_NAME} lists server '${name}' that agent.yaml does not configure`,
      );
    }
  }
  for (const [name, entry] of locked) {
    const configuredUrl = config.servers[name]?.url ?? null;
    if (configuredUrl !== null && entry.url !== configuredUrl) {
      throw new McpLockError(
        `${LOCK_FILE_NAME} url for server '${name}' does not match agent.yaml; ` +
          "run `agentengine agent mcp lock`",
      );
    }
    const allowed = config.servers[name]?.allowed_tools ?? null;
    if (allowed === null) continue;
    const lockedNames = new Set(entry.tools.map((tool) => tool.name));
    const allowedSet = new Set(allowed);
    const differing = [
      ...[...lockedNames].filter((tool) => !allowedSet.has(tool)),
      ...[...allowedSet].filter((tool) => !lockedNames.has(tool)),
    ].sort();
    if (differing.length > 0) {
      throw new McpLockError(
        `${LOCK_FILE_NAME} tools for server '${name}' disagree with allowed_tools: ` +
          differing.join(", "),
      );
    }
  }
}

/**
 * Build the tool bindings for every configured server, in config order.
 *
 * A server with no `url` requires its lock entry and takes the lock's url. A
 * server with a `url` uses its lock entry only when the entry's url equals it,
 * and lists the server through `discover` when no entry is recorded.
 */
export async function reconcileMcpTools(
  config: RuntimeMCPConfig,
  lock: McpLock | null,
  discover: (
    config: RuntimeMCPConfig,
  ) => Promise<MCPToolBinding[]> = discoverMcpTools,
): Promise<MCPToolBinding[]> {
  checkMcpLock(config, lock);
  const servers = Object.entries(config.servers);
  const locked: ReadonlyMap<string, McpLockServer> = lock?.servers ?? new Map();

  const unlocked = servers.filter(
    ([name, server]) => server.url !== null && !locked.has(name),
  );
  const listed = new Map<string, MCPToolBinding[]>();
  if (unlocked.length > 0) {
    const listConfig: RuntimeMCPConfig = {
      ...config,
      servers: Object.fromEntries(unlocked),
    };
    for (const binding of await discover(listConfig)) {
      const group = listed.get(binding.serverName) ?? [];
      group.push(binding);
      listed.set(binding.serverName, group);
    }
  }

  const bindings: MCPToolBinding[] = [];
  const usedNames = new Map<string, string>();
  for (const [name, serverConfig] of servers) {
    const entry = locked.get(name);
    if (entry === undefined) {
      for (const binding of listed.get(name) ?? []) {
        claim(usedNames, binding);
        bindings.push(binding);
      }
      continue;
    }
    const boundConfig =
      serverConfig.url !== null
        ? serverConfig
        : { ...serverConfig, url: entry.url };
    bindings.push(
      ...bindMcpTools(
        name,
        boundConfig,
        entry.tools.map((tool) => ({
          name: tool.name,
          description: tool.description,
          inputSchema: tool.inputSchema,
          ...(tool.annotations !== undefined && {
            annotations: tool.annotations,
          }),
        })),
        usedNames,
      ),
    );
  }
  return bindings;
}

function claim(usedNames: Map<string, string>, binding: MCPToolBinding): void {
  const previous = usedNames.get(binding.sdkToolName);
  if (previous !== undefined) {
    throw new MCPConfigError(
      `mcp tool name collision for '${binding.sdkToolName}': ${previous} and ${binding.serverName}.${binding.toolName}`,
    );
  }
  usedNames.set(
    binding.sdkToolName,
    `${binding.serverName}.${binding.toolName}`,
  );
}

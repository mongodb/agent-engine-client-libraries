/**
 * Base server class for Runner SDK components.
 *
 * Provides common Fastify setup, health/root/metrics endpoints, and
 * startup/shutdown lifecycle hooks shared by all runtime modes.
 *
 * Mirrors Python's `BaseServer` (FastAPI/uvicorn → Fastify).
 */

import type https from "node:https";
import fastify, { type FastifyInstance } from "fastify";
import cors from "@fastify/cors";
import { ZodError } from "zod";
import type {
  AgentInput,
  BaseAgent,
  BaseExecutionCallback,
  RequestContext,
} from "@mongodb-js/agent-engine-sdk";
import { runWithLogCorrelation } from "../log_correlation.js";
import { getLogger } from "../logger.js";
import {
  redactToolErrorText,
  requestNamedCredentialValues,
} from "../tool_api_error.js";
import { servingTLSMaterial, tlsConfiguredInEnv } from "../tls_client.js";
import { Metrics } from "../metrics.js";
import { HealthStatus, type HealthResponse } from "../models.js";
import { tracingStatus } from "../tracing/index.js";
import type { RuntimeAgentConfig } from "../agent_config.js";
import type { TurnMemoryWriter } from "../memory_writer.js";
import { resolveCorsPolicy } from "./cors.js";
import { registerAuthHook } from "./auth.js";
import { DrainRegistry, registerDrainRoute } from "./drain.js";
import { registerCallInterruptRoute } from "./callInterrupt.js";
import { getRequestExecutionId } from "./request_execution.js";
import { markStartupComplete } from "../startup_state.js";

const logger = getLogger("agent_engine_runner_shared.server.base");

/** Set by the Orchestration Engine when it delivers the workload-identity leaf. */
const WORKLOAD_MTLS_SERVING_ENV = "AGENTIC_WORKLOAD_MTLS_SERVING";

/** Set on oneshot fctr workloads, whose kubelet HTTP probes need the plaintext port. */
const WORKLOAD_ONESHOT_ENV = "AGENTIC_WORKLOAD_ONESHOT";

/** Set by a local development stack on its runners, which hold no TLS material. */
const WORKLOAD_ALLOW_PLAINTEXT_SERVING_ENV =
  "AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING";

export function servingHTTPSOptions(): https.ServerOptions | undefined {
  if (process.env[WORKLOAD_MTLS_SERVING_ENV] !== "1") {
    if (process.env[WORKLOAD_ONESHOT_ENV] === "1") {
      return undefined;
    }
    if (process.env[WORKLOAD_ALLOW_PLAINTEXT_SERVING_ENV] !== "1") {
      throw new Error(
        "AGENTIC_WORKLOAD_MTLS_SERVING is not 1 and " +
          "AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING is not 1: refusing to " +
          "serve the workload port over plaintext. Upgrade the project's " +
          "Orchestration Engine to an mTLS-capable release before running " +
          "this runner SDK (or run via `agentengine dev up` for local " +
          "development).",
      );
    }
    if (!tlsConfiguredInEnv()) {
      return undefined;
    }
  }
  const paths = servingTLSMaterial();
  return {
    cert: paths.cert,
    key: paths.key,
    ca: paths.ca,
    requestCert: true,
    rejectUnauthorized: true,
  };
}

export const DEFAULT_PORTS: Record<string, number> = {
  aer: 8001,
  tool: 8002,
  "memory-server": 8081,
};

/** Tool function signature — receives the full arguments Record, may return a Promise. */
export type ServerToolFn = (args: Record<string, unknown>) => unknown;

/** Minimal graph builder interface. */
export interface GraphBuilderLike {
  getAgent?(opts?: { callbacks?: BaseExecutionCallback[] }): BaseAgent;
  /**
   * Resolves once any async setup kicked off during construction (e.g. MCP
   * tool discovery) has finished registering tools. `TenantRuntime.runAsync()`
   * awaits this before binding the server, so no request can land before
   * setup completes. Optional — builders with no async setup can omit it.
   */
  ready?(): Promise<void>;
  /**
   * Build the agent graph before first use when explicitly requested. The
   * TypeScript agent sandbox does not call this synchronous hook during standby warming
   * because doing so would block the Node event loop and server health.
   */
  warmUp?(): void;
  /**
   * Build the graph for one invocation. Present only on an App that opted into
   * per-execution builds; its absence is how every global agent keeps the
   * cached build path.
   */
  buildGraph?(agentInput?: AgentInput, ctx?: RequestContext): Promise<unknown>;
  /** Whether this builder builds its graph per invocation. */
  usesPerInvocationBuild?(): boolean;
}

/**
 * Minimal runtime interface that server classes depend on.
 */
export interface ITenantRuntime {
  readonly appName: string;
  readonly appVersion?: string;
  readonly orgId: string | null;
  /**
   * Optional so pre-existing hand-written implementations (custom runtimes,
   * test doubles) keep typechecking across the SDK bump that introduced it.
   * The capability-advertise path treats absent and null alike by skipping.
   */
  readonly projectId?: string | null;
  /** Native-checkpoint turn writer, present only when Memory is enabled. */
  readonly memoryWriter?: TurnMemoryWriter | null;
  /** Graph builder instance — null if not set at startup. */
  readonly graphBuilder: GraphBuilderLike | null;
  /** Raw tool functions registered via `app.tool()`, keyed by name. */
  readonly tools: Record<string, ServerToolFn>;
  /** Tool metadata (description, is_local, etc.), keyed by name. */
  readonly toolDefinitions: Record<string, Record<string, unknown>>;
  /** Parsed `agent.yaml` configuration. */
  getAgentConfig(): RuntimeAgentConfig;
  /** Resolved MongoDB URI: constructor option > `MONGODB_URI` env var > null. */
  getMongodbUri(): string | null;
  /** Get a `BaseAgent` instance, optionally wired with execution callbacks. */
  getAgent(opts?: {
    callbacks?: BaseExecutionCallback[];
    graph?: unknown;
  }): BaseAgent;
  /**
   * Ask the registered App to build a graph for this invocation. Resolves to
   * `undefined` when the App declares no per-execution build, which is every
   * global agent and tells the caller to use the cached path unchanged.
   *
   * Optional so a runtime that predates per-execution builds keeps working.
   */
  buildGraph?(
    agentInput?: AgentInput,
    ctx?: RequestContext,
  ): Promise<unknown | undefined>;
  /** Whether the registered App builds its graph per invocation. */
  usesPerInvocationBuild?(): boolean;
  /** Explicit pre-build via the graph builder's `warmUp()`, if it has one. */
  warmUpAgent?(): void;
}

/**
 * Abstract base server for all Runner SDK runtime modes.
 *
 * Subclasses implement:
 * - `modeName` — 'aer' | 'tool' | 'memory-server'
 * - `registerRoutes(app)` — mode-specific Fastify routes
 * - `onStartup` / `onShutdown` — optional lifecycle hooks
 * - `getHealthDetails` — optional extra fields for /health
 */
export abstract class BaseServer {
  protected readonly runtime: ITenantRuntime;
  protected app: FastifyInstance | null = null;
  private _drainRegistry?: DrainRegistry;

  constructor(runtime: ITenantRuntime) {
    this.runtime = runtime;
  }

  /**
   * Execution-scoped drain state for POST /drain; work routes register
   * against it so a cancelled execution's in-flight work can be stopped.
   * Lazily created on the prototype so tests that skip the constructor
   * (`Object.create`) still get a working registry.
   */
  get drainRegistry(): DrainRegistry {
    return (this._drainRegistry ??= new DrainRegistry());
  }

  abstract get modeName(): string;

  get defaultPort(): number {
    return DEFAULT_PORTS[this.modeName] ?? 8000;
  }

  abstract registerRoutes(app: FastifyInstance): void;

  async onStartup(): Promise<void> {}
  async onShutdown(): Promise<void> {}

  getHealthDetails(): Record<string, unknown> {
    return {};
  }

  createApp(): FastifyInstance {
    const corsPolicy = resolveCorsPolicy(process.env["CORS_ALLOWED_ORIGINS"]);
    const httpsOptions = servingHTTPSOptions();
    const app = (
      httpsOptions
        ? fastify({ logger: false, https: httpsOptions })
        : fastify({ logger: false })
    ) as FastifyInstance;

    void app.register(cors, {
      origin: corsPolicy.origin,
      credentials: corsPolicy.credentials,
      methods: ["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"],
    });

    registerAuthHook(app, this.modeName);

    app.addHook("onReady", async () => {
      logger.info(`Starting ${this.modeName} server...`);
      await this.onStartup();
      logger.info(`${this.modeName} server started`);
    });

    app.addHook("onClose", async () => {
      logger.info(`Shutting down ${this.modeName} server...`);
      await this.onShutdown();
      logger.info(`${this.modeName} server stopped`);
    });

    this.registerCommonRoutes(app);
    this.registerRoutes(app);

    // Map request-validation failures to client errors. FastAPI/Pydantic
    // returns 422 for a malformed body; without this, a ZodError thrown by a
    // route's `Schema.parse(request.body)` becomes a generic 500, which OE and
    // other callers may retry as a transient infra failure rather than reject
    // as a bad payload. Non-Zod errors keep their explicit `statusCode`
    // (e.g. the 400/504 set by the AER execute path) or default to 500.
    app.setErrorHandler((error, request, reply) => {
      if (error instanceof ZodError) {
        return reply
          .status(422)
          .send({ error: "Validation failed", detail: error.issues });
      }
      const err = error as {
        statusCode?: number;
        message?: string;
        name?: string;
        stack?: string;
      };
      const statusCode = err.statusCode ?? 500;
      const message = err.message ?? "Internal Server Error";
      if (statusCode >= 500) {
        // Graph builder and provider errors can carry credentials.
        const credentials = requestNamedCredentialValues();
        const redact = (text: string): string =>
          redactToolErrorText(text, credentials);
        const logged = new Error(redact(message));
        logged.name = err.name ?? logged.name;
        logged.stack = err.stack && redact(err.stack);
        runWithLogCorrelation(getRequestExecutionId(request), () =>
          logger.error({ err: logged }, `Unhandled error: ${logged.message}`),
        );
      }
      return reply.status(statusCode).send({ error: message });
    });

    this.app = app;
    return app;
  }

  /**
   * Gracefully close the underlying Fastify server, draining in-flight
   * requests and running `onClose` hooks. No-op if the app was never created.
   */
  async close(): Promise<void> {
    if (this.app) {
      await this.app.close();
    }
  }

  protected registerCommonRoutes(app: FastifyInstance): void {
    registerDrainRoute(app, this.drainRegistry);
    registerCallInterruptRoute(app, this.drainRegistry);

    app.get("/health", async (): Promise<HealthResponse> => {
      // Probes check the HTTP status code (2xx = pass), not the body, so a
      // `degraded` status surfaces the state for observability without
      // triggering a pod restart — e.g. trace exports to the OE failing while
      // the pod keeps serving traffic.
      const tracing = tracingStatus();
      const status =
        tracing.platform_exporter === "degraded"
          ? HealthStatus.DEGRADED
          : HealthStatus.HEALTHY;
      return {
        status,
        component: this.runtime.appName,
        mode: this.modeName,
        version: "1.0.0",
        details: { ...this.getHealthDetails(), tracing },
      };
    });

    app.get(
      "/",
      async (): Promise<Record<string, string>> => ({
        service: this.runtime.appName,
        mode: this.modeName,
        status: "running",
      }),
    );

    app.get(
      "/metrics",
      async (): Promise<Record<string, unknown>> => ({
        status: "ok",
        component: this.modeName,
        metrics: Metrics.getAll(),
        timestamp: new Date().toISOString(),
      }),
    );
  }

  async run(host = "0.0.0.0", port?: number): Promise<void> {
    const listenPort = port ?? this.defaultPort;
    const app = this.createApp();
    logger.info(`Starting ${this.modeName} server on ${host}:${listenPort}`);
    await app.listen({ host, port: listenPort });
    markStartupComplete();
  }
}

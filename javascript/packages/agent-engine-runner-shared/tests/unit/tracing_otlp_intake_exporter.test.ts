import { describe, test, expect, afterEach, beforeEach, vi } from "vitest";
import type { ReadableSpan } from "@opentelemetry/sdk-trace-base";
import { ProtobufTraceSerializer } from "@opentelemetry/otlp-transformer";
import type { IExportTraceServiceResponse } from "@opentelemetry/otlp-transformer";

const mocks = vi.hoisted(() => ({
  logger: {
    info: vi.fn(),
    error: vi.fn(),
    warn: vi.fn(),
    debug: vi.fn(),
    trace: vi.fn(),
    fatal: vi.fn(),
    log: vi.fn(),
  },
}));

vi.mock("../../src/logger.js", () => ({
  getLogger: () => mocks.logger,
  setupLogging: vi.fn(),
}));

import { OtlpIntakeSpanExporter } from "../../src/tracing/exporters.js";
import { closeAllTLSAgents } from "../../src/tls_client.js";

const encoder = new TextEncoder();

function fakeSerializer(
  deserialize?: (bytes: Uint8Array) => IExportTraceServiceResponse,
): ISerializerLike {
  return {
    serializeRequest: (spans: ReadableSpan[]) =>
      encoder.encode(JSON.stringify(spans.map((s) => s.spanContext().spanId))),
    deserializeResponse: deserialize ?? (() => ({})),
  };
}

interface ISerializerLike {
  serializeRequest: (spans: ReadableSpan[]) => Uint8Array;
  deserializeResponse: (bytes: Uint8Array) => unknown;
}

function clearTLSAndOTLPEnv(): void {
  for (const key of [
    "TLS_CERT_PATH",
    "TLS_KEY_PATH",
    "TLS_CA_CERT_PATH",
    "TLS_CERT_PEM",
    "TLS_KEY_PEM",
    "TLS_CA_CERT_PEM",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
  ]) {
    delete process.env[key];
  }
}

const PEM = "-----BEGIN CERTIFICATE-----\nMOCK\n-----END CERTIFICATE-----\n";

describe("OtlpIntakeSpanExporter", () => {
  beforeEach(() => {
    closeAllTLSAgents();
  });

  afterEach(() => {
    clearTLSAndOTLPEnv();
    vi.restoreAllMocks();
  });

  test("construction fails closed on an https endpoint without mounted material", () => {
    expect(
      () => new OtlpIntakeSpanExporter("https://oe:4319/v1/traces"),
    ).toThrow(/fail-closed/);
  });

  test("export presents the mounted material and reports success on 200", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 200 }),
      ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    const posted = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(posted.code).toBe(0);
    const init = fetchImpl.mock.calls[0][1] as RequestInit;
    expect(init.headers).toMatchObject({
      "content-type": "application/x-protobuf",
    });
    expect(init.dispatcher).toBeDefined();
  });

  test("sends the OTLP export headers configured in the environment", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;
    process.env["OTEL_EXPORTER_OTLP_HEADERS"] = "x-api-key=generic,x-scope=all";
    process.env["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = "x-api-key=traces%20key";

    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 200 }),
      ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });

    const init = fetchImpl.mock.calls[0][1] as RequestInit;
    expect(init.headers).toMatchObject({
      "x-api-key": "traces key",
      "x-scope": "all",
      "content-type": "application/x-protobuf",
    });
  });

  test("a traces-specific header overrides a generic one differing only in case", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;
    process.env["OTEL_EXPORTER_OTLP_HEADERS"] = "X-Api-Key=old";
    process.env["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = "x-api-key=new";

    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 200 }),
      ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });

    const init = fetchImpl.mock.calls[0][1] as RequestInit;
    const headers = init.headers as Record<string, string>;
    const apiKeyNames = Object.keys(headers).filter(
      (name) => name.toLowerCase() === "x-api-key",
    );
    expect(apiKeyNames).toHaveLength(1);
    expect(headers[apiKeyNames[0]]).toBe("new");
  });

  test("construction fails closed on an unparseable export header list", () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;
    process.env["OTEL_EXPORTER_OTLP_HEADERS"] = "x-api-key";

    expect(
      () => new OtlpIntakeSpanExporter("https://oe:4319/v1/traces"),
    ).toThrow(/key=value/);
  });

  test("export reports failure when the intake refuses the batch", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 401 }),
      ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(1);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  test.each([429, 502, 503, 504])(
    "retries retryable status %i then succeeds",
    async (status) => {
      process.env["TLS_CERT_PEM"] = PEM;
      process.env["TLS_KEY_PEM"] = PEM;
      process.env["TLS_CA_CERT_PEM"] = PEM;

      let calls = 0;
      const fetchImpl = vi.fn(async () => {
        calls += 1;
        return calls === 1 ? fakeResponse(status) : fakeResponse(200);
      });
      const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
        fetchImpl: fetchImpl as unknown as typeof fetch,
        serializer: fakeSerializer(),
        sleep: () => Promise.resolve(),
      });

      const result = await new Promise<ExportResultLike>((resolve) => {
        exporter.export([makeSpan()], resolve);
      });
      expect(result.code).toBe(0);
      expect(calls).toBe(2);
    },
  );

  test("retries a transport error then succeeds", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    let calls = 0;
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      if (calls === 1) throw new Error("connection reset");
      return fakeResponse(200);
    });
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(),
      sleep: () => Promise.resolve(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(0);
    expect(calls).toBe(2);
  });

  test("honors a Retry-After header", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    let calls = 0;
    const sleeps: number[] = [];
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      return calls === 1
        ? fakeResponse(503, { headers: { "Retry-After": "2" } })
        : fakeResponse(200);
    });
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(),
      sleep: (millis) => {
        sleeps.push(millis);
        return Promise.resolve();
      },
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(0);
    expect(sleeps).toEqual([2000]);
  });

  test("cancels the response body of a refused batch", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const cancel = vi.fn().mockResolvedValue(undefined);
    const fetchImpl = vi.fn(async () =>
      fakeResponse(400, { body: { cancel } }),
    ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(1);
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  test("reports spans the intake rejected in partial_success", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi.fn(async () =>
      fakeResponse(200, { bytes: new Uint8Array([1]) }),
    );
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(() => ({
        partialSuccess: { rejectedSpans: 2 },
      })),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(0);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    expect(exporter.droppedSpans).toBe(2);
  });

  test("scrubs credentials out of a transport error before logging", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi.fn(async () => {
      throw new TypeError(
        "Request cannot be constructed from a URL that includes credentials: " +
          "https://collector:hunter2@oe:4319/v1/traces?api_key=secret-key",
      );
    }) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
      now: () => 0,
      exportTimeoutMillis: 100,
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(1);
    expect(fetchImpl).toHaveBeenCalledTimes(1);

    const logged = JSON.stringify(mocks.logger.error.mock.calls);
    expect(logged).not.toContain("hunter2");
    expect(logged).not.toContain("secret-key");
    expect(logged).toContain("https://<redacted>:<redacted>@oe:4319/v1/traces");
    expect(logged).toContain("api_key=<redacted>");
  });

  test("drops the echoed value of a header-shape transport error", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;
    process.env["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] =
      "x-api-key=part1%0Apart2";

    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      serializer: fakeSerializer(),
      now: () => 0,
      exportTimeoutMillis: 100,
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(1);

    const logged = JSON.stringify(mocks.logger.error.mock.calls);
    expect(logged).toContain("x-api-key");
    expect(logged).not.toContain("part1");
    expect(logged).not.toContain("part2");
  });

  test("passes redirect: error so a 307/308 cannot move the batch", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 200 }),
      ) as unknown as typeof fetch;
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl,
      serializer: fakeSerializer(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(0);
    const init = fetchImpl.mock.calls[0][1] as RequestInit;
    expect(init.redirect).toBe("error");
  });

  test("scrubs the partial_success error message before logging", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    const fetchImpl = vi.fn(async () =>
      fakeResponse(200, { bytes: new Uint8Array([1]) }),
    );
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(() => ({
        partialSuccess: { rejectedSpans: 1, errorMessage: "api_key=secret" },
      })),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(0);

    const logged = JSON.stringify(mocks.logger.warn.mock.calls);
    expect(logged).toContain("api_key=<redacted>");
    expect(logged).not.toContain("secret");
  });

  test("splits a batch the intake answers 413 and delivers both halves", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    let calls = 0;
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      return calls === 1 ? fakeResponse(413) : fakeResponse(200);
    });
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(),
      sleep: () => Promise.resolve(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export(
        [makeSpan("0000000000000001"), makeSpan("0000000000000002")],
        resolve,
      );
    });
    expect(result.code).toBe(0);
    expect(calls).toBe(3);
    expect(exporter.droppedSpans).toBe(0);

    const decoder = new TextDecoder();
    const firstHalf = JSON.parse(
      decoder.decode(
        (fetchImpl.mock.calls[1][1] as RequestInit).body as Uint8Array,
      ),
    );
    const secondHalf = JSON.parse(
      decoder.decode(
        (fetchImpl.mock.calls[2][1] as RequestInit).body as Uint8Array,
      ),
    );
    expect(firstHalf).toEqual(["0000000000000001"]);
    expect(secondHalf).toEqual(["0000000000000002"]);
  });

  test("drops a single-span batch the intake answers 413 without looping", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    let calls = 0;
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      return fakeResponse(413);
    });
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: fakeSerializer(),
      sleep: () => Promise.resolve(),
    });

    const result = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(result.code).toBe(1);
    expect(calls).toBe(1);
    expect(exporter.droppedSpans).toBe(1);
  });

  test("counts partial_success rejections numerically through the real protobuf decoder", async () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;

    let calls = 0;
    const fetchImpl = vi.fn(async () => {
      calls += 1;
      return fakeResponse(200, {
        bytes: partialSuccessResponse(calls === 1 ? 2 : 3),
      });
    });
    const exporter = new OtlpIntakeSpanExporter("https://oe:4319/v1/traces", {
      fetchImpl: fetchImpl as unknown as typeof fetch,
      serializer: ProtobufTraceSerializer,
    });

    const first = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    const second = await new Promise<ExportResultLike>((resolve) => {
      exporter.export([makeSpan()], resolve);
    });
    expect(first.code).toBe(0);
    expect(second.code).toBe(0);
    expect(calls).toBe(2);
    expect(exporter.droppedSpans).toBe(5);
  });
});

function fakeResponse(
  status: number,
  init: {
    headers?: Record<string, string>;
    body?: { cancel: () => Promise<void> };
    bytes?: Uint8Array;
  } = {},
): Response {
  const headers = new Map(
    Object.entries(init.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]),
  );
  return {
    status,
    headers: { get: (key: string) => headers.get(key.toLowerCase()) ?? null },
    body: init.body,
    arrayBuffer: async () =>
      init.bytes
        ? init.bytes.buffer.slice(
            init.bytes.byteOffset,
            init.bytes.byteOffset + init.bytes.byteLength,
          )
        : new ArrayBuffer(0),
  } as unknown as Response;
}

function partialSuccessResponse(rejectedSpans: number): Uint8Array {
  return new Uint8Array([0x0a, 0x02, 0x08, rejectedSpans]);
}

interface ExportResultLike {
  code: number;
}

function makeSpan(spanId = "0000000000000001"): ReadableSpan {
  const span = {
    name: "test-span",
    spanContext: () => ({
      traceId: "12345678123456781234567812345678",
      spanId,
      traceFlags: 0,
      traceState: undefined,
      isRemote: false,
    }),
    startTime: [1, 0],
    endTime: [2, 0],
    kind: 0,
    status: { code: 1 },
    attributes: {},
    resource: { attributes: { "service.name": "test_service" } },
    instrumentationScope: { name: "test-scope" },
    links: [],
    events: [],
  } as unknown as ReadableSpan;
  return span;
}

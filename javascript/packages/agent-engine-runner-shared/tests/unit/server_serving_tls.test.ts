import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { FastifyInstance } from "fastify";
import type { ConnectionOptions } from "node:tls";
import { connect as tlsConnect } from "node:tls";

import { RuntimeAgentConfig } from "../../src/agent_config.js";
import { BaseServer, type ITenantRuntime } from "../../src/server/base.js";

class TestServer extends BaseServer {
  get modeName(): string {
    return "test";
  }

  registerRoutes(app: FastifyInstance): void {
    app.get("/healthz", async () => ({ status: "ok" }));
  }
}

const runtime = {
  appName: "test",
  orgId: null,
  graphBuilder: null,
  tools: {},
  toolDefinitions: {},
  getAgentConfig: () => new RuntimeAgentConfig(),
  getMongodbUri: () => null,
  getAgent: () => {
    throw new Error("not used");
  },
} as ITenantRuntime;

interface TlsMaterial {
  certPath: string;
  keyPath: string;
  caPath: string;
}

/** Mint a self-signed CA and a CA-signed leaf with openssl, laid out like
 * the operator's CSI mount. Both sides of the test handshake use leaves of
 * this CA, as the per-project CA signs the OE leaf and the workload leaves.
 * Each call mints a fresh CA and shares nothing across calls, so a second
 * call in another directory yields a fully unrelated CA for the negative
 * handshake case. */
function generateMaterial(directory: string): TlsMaterial {
  const caKeyPath = join(directory, "ca.key");
  const caPath = join(directory, "ca.crt");
  execFileSync(
    "openssl",
    [
      "req",
      "-x509",
      "-newkey",
      "rsa:2048",
      "-nodes",
      "-keyout",
      caKeyPath,
      "-out",
      caPath,
      "-days",
      "1",
      "-subj",
      "/CN=test-project-ca",
      "-addext",
      "basicConstraints=critical,CA:TRUE",
    ],
    { env: { PATH: process.env.PATH }, stdio: "ignore" },
  );
  const leafKeyPath = join(directory, "tls.key");
  const leafPath = join(directory, "tls.crt");
  execFileSync(
    "openssl",
    [
      "req",
      "-newkey",
      "rsa:2048",
      "-nodes",
      "-keyout",
      leafKeyPath,
      "-out",
      join(directory, "leaf.csr"),
      "-subj",
      "/CN=aer.example.test",
    ],
    { env: { PATH: process.env.PATH }, stdio: "ignore" },
  );
  execFileSync(
    "openssl",
    [
      "x509",
      "-req",
      "-in",
      join(directory, "leaf.csr"),
      "-CA",
      caPath,
      "-CAkey",
      caKeyPath,
      "-CAcreateserial",
      "-out",
      leafPath,
      "-days",
      "1",
      "-extfile",
      "/dev/stdin",
    ],
    {
      env: { PATH: process.env.PATH },
      stdio: "ignore",
      input:
        "subjectAltName=DNS:aer.example.test\nextendedKeyUsage=serverAuth,clientAuth\n",
    },
  );
  return { certPath: leafPath, keyPath: leafKeyPath, caPath };
}

async function startServer(): Promise<{ server: TestServer; port: number }> {
  const server = new TestServer(runtime);
  const app = server.createApp();
  await app.listen({ host: "127.0.0.1", port: 0 });
  const address = app.server.address();
  if (!address || typeof address === "string") {
    throw new Error("Server did not report an address");
  }
  return { server, port: address.port };
}

/** GET /healthz over TLS; resolves the peer-certificate authorized verdict
 * or null when the handshake or connection was refused. */
function probe(
  port: number,
  caPem: string,
  material?: TlsMaterial,
): Promise<string | null> {
  return new Promise((resolve) => {
    const options: ConnectionOptions = {
      host: "127.0.0.1",
      port,
      ca: caPem,
      servername: "aer.example.test",
      ...(material
        ? {
            cert: readFileSync(material.certPath),
            key: readFileSync(material.keyPath),
          }
        : {}),
    };
    const socket = tlsConnect(options, () => {
      socket.write(
        `GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n`,
      );
    });
    let body = "";
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => {
      body += chunk;
    });
    socket.on("close", () =>
      resolve(body.match(/HTTP\/1\.1 (\d+)/)?.[1] ?? null),
    );
    socket.on("error", () => resolve(null));
  });
}

describe("BaseServer serving TLS", () => {
  afterEach(() => {
    for (const key of [
      "TLS_CERT_PATH",
      "TLS_KEY_PATH",
      "TLS_CA_CERT_PATH",
      "TLS_CERT_PEM",
      "TLS_KEY_PEM",
      "TLS_CA_CERT_PEM",
      "AGENTIC_WORKLOAD_MTLS_SERVING",
    ]) {
      delete process.env[key];
    }
    vi.restoreAllMocks();
  });

  it("rejects a peer without a client certificate when material is mounted", async () => {
    const directory = mkdtempSync(join(tmpdir(), "server-tls-"));
    const material = generateMaterial(directory);
    process.env["TLS_CERT_PATH"] = material.certPath;
    process.env["TLS_KEY_PATH"] = material.keyPath;
    process.env["TLS_CA_CERT_PATH"] = material.caPath;
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";

    const { server, port } = await startServer();
    try {
      const status = await probe(port, readFileSync(material.caPath, "utf8"));
      // The listener demands a client certificate chaining to the project
      // CA; a peer with none gets no answer.
      expect(status).toBeNull();
    } finally {
      await server.close();
    }
  });

  it("serves a peer presenting the project-CA leaf", async () => {
    const directory = mkdtempSync(join(tmpdir(), "server-tls-"));
    const material = generateMaterial(directory);
    process.env["TLS_CERT_PATH"] = material.certPath;
    process.env["TLS_KEY_PATH"] = material.keyPath;
    process.env["TLS_CA_CERT_PATH"] = material.caPath;
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";

    const { server, port } = await startServer();
    try {
      const status = await probe(
        port,
        readFileSync(material.caPath, "utf8"),
        material,
      );
      expect(status).toBe("200");
    } finally {
      await server.close();
    }
  });

  it("rejects a peer whose client leaf chains to a different CA", async () => {
    const directory = mkdtempSync(join(tmpdir(), "server-tls-"));
    const material = generateMaterial(directory);
    process.env["TLS_CERT_PATH"] = material.certPath;
    process.env["TLS_KEY_PATH"] = material.keyPath;
    process.env["TLS_CA_CERT_PATH"] = material.caPath;
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";

    // A second, independent CA mints the client's leaf. The client still
    // trusts the server's project CA, so the server's own leaf verifies and
    // the client-certificate chain check is the only thing that can reject
    // the handshake. The foreign leaf is well-formed and carries the
    // clientAuth EKU, so a listener that accepted any well-formed client
    // leaf instead of one the project CA signed would fail this case.
    const foreignDirectory = mkdtempSync(join(tmpdir(), "server-tls-foreign-"));
    const foreign = generateMaterial(foreignDirectory);

    const { server, port } = await startServer();
    try {
      const status = await probe(
        port,
        readFileSync(material.caPath, "utf8"),
        foreign,
      );
      // A leaf the project CA did not sign gets no answer.
      expect(status).toBeNull();
    } finally {
      await server.close();
    }
  });

  it("fails the boot when no material is mounted", () => {
    // An empty PEM variable reads as unset, so a SecretKeyRef that injects
    // "" fails the boot instead of enabling TLS.
    process.env["TLS_CERT_PEM"] = "";
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    const server = new TestServer(runtime);
    expect(() => server.createApp()).toThrow(/no TLS material is mounted/);
  });
});

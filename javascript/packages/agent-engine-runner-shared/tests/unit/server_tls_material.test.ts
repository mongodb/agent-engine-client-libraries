import { describe, test, expect, afterEach } from "vitest";

import { servingTLSMaterial } from "../../src/tls_client.js";
import { servingHTTPSOptions } from "../../src/server/base.js";

const PEM = "-----BEGIN CERTIFICATE-----\nMOCK\n-----END CERTIFICATE-----\n";

const TLS_VARS = [
  "TLS_CERT_PATH",
  "TLS_KEY_PATH",
  "TLS_CA_CERT_PATH",
  "TLS_CERT_PEM",
  "TLS_KEY_PEM",
  "TLS_CA_CERT_PEM",
  "AGENTIC_WORKLOAD_MTLS_SERVING",
  "AGENTIC_WORKLOAD_ONESHOT",
  "AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING",
] as const;

function clearTLSVars(): void {
  for (const key of TLS_VARS) delete process.env[key];
}

describe("servingTLSMaterial", () => {
  afterEach(clearTLSVars);

  test("throws when no material is mounted: the boot fails closed", () => {
    expect(() => servingTLSMaterial()).toThrow(/no TLS material is mounted/);
  });

  test("throws on a partial mount", () => {
    process.env["TLS_CERT_PEM"] = PEM;
    expect(() => servingTLSMaterial()).toThrow(
      /Partial or empty TLS configuration/,
    );
  });

  test("throws when the configured mount files are empty", async () => {
    // A broken mount must fail closed, not read as "no TLS at all": falling
    // back to plaintext would look like a legacy image to the OE.
    const { mkdtemp, writeFile } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const dir = await mkdtemp(join(tmpdir(), "tls-empty-"));
    await writeFile(join(dir, "tls.crt"), "");
    await writeFile(join(dir, "tls.key"), "");
    await writeFile(join(dir, "ca.crt"), "");
    process.env["TLS_CERT_PATH"] = join(dir, "tls.crt");
    process.env["TLS_KEY_PATH"] = join(dir, "tls.key");
    process.env["TLS_CA_CERT_PATH"] = join(dir, "ca.crt");
    expect(() => servingTLSMaterial()).toThrow(
      /Partial or empty TLS configuration/,
    );
  });

  test("returns the PEM content in VM mode", () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["TLS_KEY_PEM"] = PEM;
    process.env["TLS_CA_CERT_PEM"] = PEM;
    expect(servingTLSMaterial()).toEqual({ cert: PEM, key: PEM, ca: PEM });
  });

  test("prefers the file mounts when set", async () => {
    const { mkdtemp, writeFile } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const dir = await mkdtemp(join(tmpdir(), "tls-"));
    await writeFile(join(dir, "tls.crt"), PEM);
    await writeFile(join(dir, "tls.key"), PEM);
    await writeFile(join(dir, "ca.crt"), PEM);
    process.env["TLS_CERT_PATH"] = join(dir, "tls.crt");
    process.env["TLS_KEY_PATH"] = join(dir, "tls.key");
    process.env["TLS_CA_CERT_PATH"] = join(dir, "ca.crt");
    expect(servingTLSMaterial()).toEqual({
      cert: PEM,
      key: PEM,
      ca: PEM,
    });
  });
});

describe("servingHTTPSOptions", () => {
  afterEach(clearTLSVars);

  async function mountMaterial(): Promise<void> {
    const { mkdtemp, writeFile } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const dir = await mkdtemp(join(tmpdir(), "tls-"));
    await writeFile(join(dir, "tls.crt"), PEM);
    await writeFile(join(dir, "tls.key"), PEM);
    await writeFile(join(dir, "ca.crt"), PEM);
    process.env["TLS_CERT_PATH"] = join(dir, "tls.crt");
    process.env["TLS_KEY_PATH"] = join(dir, "tls.key");
    process.env["TLS_CA_CERT_PATH"] = join(dir, "ca.crt");
  }

  test("serves mutual TLS when the OE stamped the boot", async () => {
    await mountMaterial();
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    expect(servingHTTPSOptions()).toMatchObject({
      cert: PEM,
      key: PEM,
      ca: PEM,
      requestCert: true,
      rejectUnauthorized: true,
    });
  });

  test("serves plaintext when the workload is oneshot and the boot is unstamped", () => {
    process.env["AGENTIC_WORKLOAD_ONESHOT"] = "1";
    expect(servingHTTPSOptions()).toBeUndefined();
  });

  test("serves mutual TLS when a stamped boot also carries the oneshot marker", async () => {
    await mountMaterial();
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    process.env["AGENTIC_WORKLOAD_ONESHOT"] = "1";
    expect(servingHTTPSOptions()).toMatchObject({
      requestCert: true,
      rejectUnauthorized: true,
    });
  });

  test("fails closed when a stamped boot also carries the oneshot marker and no material", () => {
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    process.env["AGENTIC_WORKLOAD_ONESHOT"] = "1";
    expect(() => servingHTTPSOptions()).toThrow(/no TLS material is mounted/);
  });

  test("serves mutual TLS when a stamped boot also carries the plaintext marker", async () => {
    await mountMaterial();
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "1";
    expect(servingHTTPSOptions()).toMatchObject({
      requestCert: true,
      rejectUnauthorized: true,
    });
  });

  test("fails closed when a stamped boot also carries the plaintext marker and no material", () => {
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "1";
    expect(() => servingHTTPSOptions()).toThrow(/no TLS material is mounted/);
  });

  test("serves plaintext when only the plaintext marker is set and no material is mounted", () => {
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "1";
    expect(servingHTTPSOptions()).toBeUndefined();
  });

  test("fails closed when the plaintext marker meets a partial mount", () => {
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "1";
    process.env["TLS_CERT_PEM"] = PEM;
    expect(() => servingHTTPSOptions()).toThrow(
      /Partial or empty TLS configuration/,
    );
  });

  test("serves mutual TLS when the plaintext marker meets a full mount", async () => {
    await mountMaterial();
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "1";
    expect(servingHTTPSOptions()).toMatchObject({
      cert: PEM,
      requestCert: true,
      rejectUnauthorized: true,
    });
  });

  test("refuses a plaintext marker value other than 1", () => {
    process.env["AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING"] = "true";
    expect(() => servingHTTPSOptions()).toThrow(
      /AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING/,
    );
  });

  test("fails the boot when it has neither the stamp nor the plaintext marker", async () => {
    await mountMaterial();
    expect(() => servingHTTPSOptions()).toThrow(
      /AGENTIC_WORKLOAD_MTLS_SERVING is not 1 and AGENTIC_WORKLOAD_ALLOW_PLAINTEXT_SERVING is not 1.*Upgrade the project's Orchestration Engine/,
    );
  });

  test("fails the boot when it has neither marker and nothing is mounted", () => {
    expect(() => servingHTTPSOptions()).toThrow(
      /refusing to serve the workload port over plaintext/,
    );
  });

  test("fails the boot without reading a partial mount when the boot is unstamped", () => {
    // The stamp is checked before the mount is read, so a broken mount
    // cannot change the error.
    process.env["TLS_CERT_PEM"] = PEM;
    expect(() => servingHTTPSOptions()).toThrow(
      /AGENTIC_WORKLOAD_MTLS_SERVING/,
    );
  });

  test("fails closed when the stamp has no material to serve under", () => {
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    expect(() => servingHTTPSOptions()).toThrow(/no TLS material is mounted/);
  });

  test("fails closed when the stamp has partial material", () => {
    process.env["TLS_CERT_PEM"] = PEM;
    process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
    expect(() => servingHTTPSOptions()).toThrow(
      /Partial or empty TLS configuration/,
    );
  });
});

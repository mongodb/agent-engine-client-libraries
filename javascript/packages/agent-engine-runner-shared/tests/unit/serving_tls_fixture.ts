import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export interface ServingMaterial {
  certPath: string;
  keyPath: string;
  caPath: string;
}

let material: ServingMaterial | null = null;

/**
 * Mint a project CA and leaf once per process, mount them, and stamp the
 * boot, so a test that creates the server app exercises the stamped boot a
 * deployed runner gets. A boot without them now throws.
 */
export function mountServingMaterial(): ServingMaterial {
  if (material) {
    return material;
  }
  const directory = mkdtempSync(join(tmpdir(), "runner-serving-tls-"));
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
  material = { certPath: leafPath, keyPath: leafKeyPath, caPath };
  process.env["AGENTIC_WORKLOAD_MTLS_SERVING"] = "1";
  process.env["TLS_CERT_PATH"] = material.certPath;
  process.env["TLS_KEY_PATH"] = material.keyPath;
  process.env["TLS_CA_CERT_PATH"] = material.caPath;
  return material;
}

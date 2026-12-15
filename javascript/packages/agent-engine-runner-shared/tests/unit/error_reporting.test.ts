/**
 * Tests for error_reporting redaction + subprocess summarization.
 *
 * Mirrors Python's tests/unit/test_error_reporting.py. Only the pure helpers
 * are exercised (no live Sentry): `redactText`, `beforeSend`,
 * `summarizeSubprocessFailure`, `subprocessOutputTail` — matching the Python
 * file, whose tests likewise never init the SDK.
 */

import { afterEach, expect, test } from "vitest";

import {
  beforeSend,
  redactText,
  setHomeDirForTest,
  subprocessOutputTail,
  summarizeSubprocessFailure,
} from "../../src/error_reporting.js";

afterEach(() => {
  // Restore the real home dir after tests that override it.
  setHomeDirForTest(process.env["HOME"] ?? "");
});

test("redactText scrubs common secret patterns", () => {
  const home = "/tmp/example-home";
  setHomeDirForTest(home);
  const redacted = redactText(
    `token=abc123 password:shhh mongodb+srv://user:pass@example.mongodb.net/app ${home}/project`,
  );

  expect(redacted).not.toContain("abc123");
  expect(redacted).not.toContain("shhh");
  expect(redacted).toContain("token=<redacted>");
  expect(redacted).toContain("password:<redacted>");
  expect(redacted).toContain(
    "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app",
  );
  expect(redacted).not.toContain(home);
});

test("redactText scrubs private keys, Atlas service-account secrets and API keys", () => {
  const pem = [
    "-----BEGIN RSA PRIVATE KEY-----",
    "MIIEowIBAAKCAQEA7exampleprivatekeymaterial",
    "-----END RSA PRIVATE KEY-----",
  ].join("\n");
  const redacted = redactText(
    `upstream failed: key=sk-proj-abcdefghijklmnopqrstuvwxyz012345 sa=mdb_sa_sk_fake-not-a-real-secret\n${pem}\ndone`,
  );

  expect(redacted).not.toContain("abcdefghijklmnopqrstuvwxyz012345");
  expect(redacted).not.toContain("fake-not-a-real-secret");
  expect(redacted).not.toContain("exampleprivatekeymaterial");
  expect(redacted).toContain("sa=mdb_sa_sk_<redacted>");
  expect(redacted).toContain("upstream failed:");
  expect(redacted).toContain("<redacted>\ndone");
});

test("redactText scrubs a private key given as a key=value secret", () => {
  const redacted = redactText(
    "secret=-----BEGIN RSA PRIVATE KEY-----\nMIIEexamplekeybody\n-----END RSA PRIVATE KEY----- done",
  );

  expect(redacted).not.toContain("MIIEexamplekeybody");
  expect(redacted).toContain("done");
});

test("redactText scrubs a quoted JSON secret value and keeps it quoted", () => {
  expect(redactText('provider failed: {"password":"opaque-value"}')).toBe(
    'provider failed: {"password":"<redacted>"}',
  );
});

test("redactText leaves short sk- words and unterminated PEM headers alone", () => {
  expect(redactText("task-runner failed: sk-short")).toBe(
    "task-runner failed: sk-short",
  );
  const unterminated = "-----BEGIN PRIVATE KEY----- truncated";
  expect(redactText(unterminated)).toBe(unterminated);
});

test("redactText stays linear on repeated unterminated PEM headers", () => {
  const text = "-----BEGIN PRIVATE KEY-----".repeat(50_000);
  const started = performance.now();
  expect(redactText(text)).toBe(text);
  expect(performance.now() - started).toBeLessThan(1_000);
});

test("redactText fails closed when URL userinfo sits behind a slash", () => {
  for (const text of [
    "https://user:123/secret@oe:4319/v1/traces",
    'export failed for "https://user:123/secret@oe:4319/v1/traces"',
  ]) {
    const redacted = redactText(text);
    expect(redacted).not.toContain("user");
    expect(redacted).not.toContain("123");
    expect(redacted).not.toContain("secret");
    expect(redacted).toContain("<redacted-url>");
  }
});

test("redactText fails closed when a slash ends the password right before an at sign", () => {
  for (const text of [
    "https://user:pass/@host",
    'export failed for "https://user:pa/ss/@host/v1/traces"',
  ]) {
    const redacted = redactText(text);
    expect(redacted).not.toContain("user");
    expect(redacted).not.toContain("pass");
    expect(redacted).not.toContain("pa/ss");
    expect(redacted).toContain("<redacted-url>");
  }
});

test("redactText masks only the userinfo when a scoped path follows real userinfo", () => {
  expect(redactText("GET https://u:p@registry.npmjs.org/@types/node")).toBe(
    "GET https://<redacted>:<redacted>@registry.npmjs.org/@types/node",
  );
});

test("redactText masks whole a credential-shaped at sign after a numeric-port path", () => {
  expect(redactText("fetch https://host:8443/files/report@2x.png failed")).toBe(
    "fetch <redacted-url> failed",
  );
});

test("redactText keeps URLs whose path segment starts with an at sign", () => {
  for (const text of [
    "GET https://registry.npmjs.org/@types/node failed",
    "see https://host/@user/profile",
    "see https://host:8443/@user/profile",
  ]) {
    expect(redactText(text)).toBe(text);
  }
});

test("redactText stays linear on credential-free URL tokens", () => {
  for (const text of [
    "x://" + ":".repeat(20_000) + "/" + "a".repeat(20_000),
    "a://:/".repeat(20_000),
  ]) {
    const started = performance.now();
    expect(redactText(text)).toBe(text);
    expect(performance.now() - started).toBeLessThan(1_000);
  }
});

test("redactText masks every at sign in a password, not just the first", () => {
  expect(redactText("https://user:pass@word@host/path")).toBe(
    "https://<redacted>:<redacted>@host/path",
  );
});

test("redactText masks userinfo with an empty username", () => {
  for (const [text, want] of [
    ["redis://:pw@cache:6379/0", "redis://<redacted>:<redacted>@cache:6379/0"],
    ["https://:pass@host/x", "https://<redacted>:<redacted>@host/x"],
  ] as const) {
    expect(redactText(text)).toBe(want);
  }
});

test("redactText masks an embedded URL's userinfo behind a port path", () => {
  expect(redactText("https://proxy:8443/@x?next=https://user:pass/@host")).toBe(
    "<redacted-url>",
  );
});

test("redactText keeps a port path token whose nested URL has no userinfo", () => {
  const text = "GET https://proxy:8443/@x?next=https://example.com/a failed";
  expect(redactText(text)).toBe(text);
});

test("redactText stays linear on a dot-joined scheme run and nested port tokens", () => {
  const dotRun = "scheme://" + "a.".repeat(32_000);
  let started = performance.now();
  expect(redactText(dotRun)).toBe(dotRun);
  expect(performance.now() - started).toBeLessThan(1_000);

  started = performance.now();
  expect(redactText("https://a:1/@".repeat(5_000))).toBe("<redacted-url>");
  expect(performance.now() - started).toBeLessThan(1_000);
});

test("redactText scrubs a bare-token URL credential (no user:pass pair)", () => {
  const redacted = redactText(
    "clone failed: https://ghp_abcdef123456@github.com/org/repo",
  );

  expect(redacted).not.toContain("ghp_abcdef123456");
  expect(redacted).toContain("github.com/org/repo");
});

test("redactText masks userinfo whose user name carries an at sign", () => {
  expect(
    redactText("https://john@example.com:s3cret@git.example.com/repo.git"),
  ).toBe("https://<redacted>:<redacted>@git.example.com/repo.git");
});

test("redactText keeps a host:port pair and an empty password unchanged", () => {
  expect(redactText("https://user:@host")).toBe(
    "https://<redacted>:<redacted>@host",
  );
  expect(redactText("https://host:8443/@user/profile")).toBe(
    "https://host:8443/@user/profile",
  );
});

test("redactText stays linear on a long at-sign run", () => {
  const atRun = "x https://" + "@".repeat(64_000) + "/x y";
  const started = performance.now();
  expect(redactText(atRun)).toBe(atRun);
  expect(performance.now() - started).toBeLessThan(1_000);
});

test("summarizeSubprocessFailure prefers the meaningful output line", () => {
  const exc = {
    command: ["uv", "sync", "--no-dev"],
    exitCode: 1,
    stdout:
      "Resolved 12 packages\n" +
      "  × No solution found when resolving dependencies:\n" +
      "  ╰─▶ Because missing-package was not found in the package registry\n",
  };

  expect(summarizeSubprocessFailure(exc)).toBe(
    "uv sync failed: Because missing-package was not found in the package registry",
  );
});

test("subprocessOutputTail keeps recent output", () => {
  const exc = {
    command: ["uv", "pip", "install"],
    exitCode: 1,
    stdout: "first line\nsecond line\nthird line",
  };

  expect(subprocessOutputTail(exc)).toBe("first line\nsecond line\nthird line");
});

test("beforeSend redacts exception values recursively", () => {
  const event = {
    request: {
      url: "https://user:pass@example.com/path?token=abc123",
      headers: { Authorization: "Bearer abc.def" },
    },
    user: { email: "mongodb+srv://user:pass@example.mongodb.net/app" },
    tags: { dsn: "mongodb+srv://user:pass@example.mongodb.net/app" },
    modules: { pkg: "/tmp/home/project" },
    exception: {
      values: [
        {
          value: "token=abc123 at /tmp/home/project",
          stacktrace: {
            frames: [
              {
                filename: "/tmp/home/project/app.py",
                vars: { Authorization: "Bearer abc.def" },
              },
            ],
          },
        },
      ],
    },
  };

  setHomeDirForTest("/tmp/home");
  // `any`: the redacted event is an arbitrary, deeply-nested Sentry payload
  // (exception.values[0].stacktrace.frames[0].vars...) that the assertions
  // index positionally. Typing every intermediate shape here would add noise
  // without buying safety in a test that deliberately reaches into the guts.
  const redacted = beforeSend(
    event as unknown as Record<string, unknown>,
  ) as unknown as Record<
    string,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    any
  >;

  const excValue = redacted["exception"].values[0].value as string;
  const frame = redacted["exception"].values[0].stacktrace.frames[0];
  expect(redacted["request"].url).toBe(
    "https://<redacted>:<redacted>@example.com/path?token=<redacted>",
  );
  expect(redacted["request"].headers.Authorization).toBe("Bearer <redacted>");
  expect(redacted["user"].email).toBe(
    "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app",
  );
  expect(redacted["tags"].dsn).toBe(
    "mongodb+srv://<redacted>:<redacted>@example.mongodb.net/app",
  );
  expect(redacted["modules"].pkg).toBe("<home>/project");
  expect(excValue).not.toContain("abc123");
  expect(excValue).toContain("<home>");
  expect(frame.filename).toBe("<home>/project/app.py");
  expect(frame.vars.Authorization).toBe("Bearer <redacted>");
});

test("redactText tolerates a missing home dir", () => {
  setHomeDirForTest("");
  expect(redactText("token=abc123 /tmp/project")).toBe(
    "token=<redacted> /tmp/project",
  );
});

test("beforeSend tolerates a self-referential extra without overflowing", () => {
  setHomeDirForTest("/tmp/home");
  const cyclic: Record<string, unknown> = { secret: "token=abc123" };
  cyclic["self"] = cyclic; // self-reference

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let redacted: any;
  expect(() => {
    redacted = beforeSend({ extra: cyclic } as unknown as Record<
      string,
      unknown
    >);
  }).not.toThrow();

  // The string is still redacted, and the cycle is replaced with a sentinel
  // rather than driving infinite recursion.
  expect(redacted.extra.secret).toBe("token=<redacted>");
  expect(redacted.extra.self).toBe("[Circular]");
});

test("beforeSend caps pathologically deep extra structures", () => {
  setHomeDirForTest("");
  // Build a chain deeper than MAX_REDACT_DEPTH (12).
  let deep: Record<string, unknown> = { leaf: "token=abc123" };
  for (let i = 0; i < 30; i++) deep = { nested: deep };

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let redacted: any;
  expect(() => {
    redacted = beforeSend({ extra: deep } as unknown as Record<
      string,
      unknown
    >);
  }).not.toThrow();

  // Walk down to the depth cutoff and confirm it terminates in the sentinel.
  let node = redacted.extra;
  let hops = 0;
  while (node && typeof node === "object" && "nested" in node && hops < 40) {
    node = node.nested;
    hops++;
  }
  expect(node).toBe("[MaxDepth]");
});

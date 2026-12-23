import { afterEach, describe, expect, test, vi } from "vitest";

import {
  getRuntimeMode,
  inAgentSandbox,
  RuntimeMode,
} from "../../src/utils.js";

describe("getRuntimeMode", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  test.each([
    ["aer", RuntimeMode.AER],
    ["tool", RuntimeMode.TOOL],
  ])("resolves RUNNER_MODE=%s", (raw, expected) => {
    vi.stubEnv("RUNNER_MODE", raw);
    expect(getRuntimeMode()).toBe(expected);
  });

  test("rejects the removed tool_function mode", () => {
    vi.stubEnv("RUNNER_MODE", "tool_function");
    expect(() => getRuntimeMode()).toThrow(/Valid values: aer, tool/);
  });
});

describe("inAgentSandbox", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  test("is true in the agent sandbox", () => {
    vi.stubEnv("RUNNER_MODE", "aer");
    expect(inAgentSandbox()).toBe(true);
  });

  test("is false in the tool sandbox", () => {
    vi.stubEnv("RUNNER_MODE", "tool");
    expect(inAgentSandbox()).toBe(false);
  });

  // A plain local run has no RUNNER_MODE; it must not count as the agent
  // sandbox, or an LLM builder would skip its missing-key check there.
  test.each([
    ["unset", undefined],
    ["unknown", "tool_function"],
  ])("is false when RUNNER_MODE is %s", (_label, raw) => {
    vi.stubEnv("RUNNER_MODE", raw);
    expect(inAgentSandbox()).toBe(false);
  });
});

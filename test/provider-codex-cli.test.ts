/**
 * Tests for the Codex CLI provider.
 *
 * The provider shells out to `codex exec`, so these tests mock child_process
 * and verify the subprocess contract: prompt over stdin, isolated temp working
 * directory, final output via --output-last-message, and JSON schema handoff
 * for tool-call-shaped requests.
 */

import { EventEmitter } from "node:events";
import { readFile, writeFile } from "node:fs/promises";
import { Writable } from "node:stream";
import { describe, it, expect, afterEach, vi } from "vitest";
import type { LLMTool } from "../src/utils/provider.js";

const spawnMock = vi.hoisted(() => vi.fn());

vi.mock("node:child_process", () => ({
  spawn: (...args: unknown[]) => spawnMock(...args),
}));

const {
  CodexCliProvider,
  buildCodexExecArgs,
  buildCodexPrompt,
  toCodexOutputSchema,
} = await import("../src/providers/codex-cli.js");
const { getProvider } = await import("../src/utils/provider.js");

interface SpawnCapture {
  bin: string;
  args: string[];
  prompt: string;
}

interface MockSpawnOptions {
  output?: string;
  code?: number;
  stderr?: string;
  inspect?: (capture: SpawnCapture) => Promise<void> | void;
}

function outputPathFrom(args: string[]): string {
  return args[args.indexOf("--output-last-message") + 1];
}

function mockCodexSpawn(options: MockSpawnOptions = {}): void {
  spawnMock.mockImplementation((bin: string, args: string[]) => {
    const child = new EventEmitter() as EventEmitter & {
      stdout: EventEmitter;
      stderr: EventEmitter;
      stdin: Writable;
      kill: ReturnType<typeof vi.fn>;
    };
    let prompt = "";
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = vi.fn();
    child.stdin = new Writable({
      write(chunk, _encoding, callback) {
        prompt += chunk.toString();
        callback();
      },
      final(callback) {
        finishMockProcess(child, { bin, args, prompt }, options);
        callback();
      },
    });
    return child;
  });
}

function finishMockProcess(
  child: EventEmitter & { stderr: EventEmitter },
  capture: SpawnCapture,
  options: MockSpawnOptions,
): void {
  setImmediate(async () => {
    await options.inspect?.(capture);
    if (options.stderr) child.stderr.emit("data", options.stderr);
    if ((options.code ?? 0) === 0) {
      await writeFile(outputPathFrom(capture.args), options.output ?? "ok", "utf8");
    }
    child.emit("close", options.code ?? 0);
  });
}

const TOOL: LLMTool = {
  name: "extract_concepts",
  description: "Extract concepts",
  input_schema: {
    type: "object",
    properties: {
      concepts: { type: "array", items: { type: "object" } },
    },
    required: ["concepts"],
  },
};

afterEach(() => {
  spawnMock.mockReset();
  delete process.env.LLMWIKI_PROVIDER;
  delete process.env.LLMWIKI_MODEL;
});

describe("CodexCliProvider helpers", () => {
  it("builds a prompt with system and role-labelled messages", () => {
    const prompt = buildCodexPrompt("system text", [{ role: "user", content: "hello" }]);
    expect(prompt).toContain("system text");
    expect(prompt).toContain("USER MESSAGE:\nhello");
    expect(prompt).toContain("Respond with only the requested content");
  });

  it("builds codex exec args with isolation, output file, model, and schema", () => {
    const args = buildCodexExecArgs(
      { dir: "/tmp/run", outputPath: "/tmp/run/out.txt", schemaPath: "/tmp/run/schema.json" },
      "gpt-test",
      "read-only",
    );
    expect(args).toContain("--ephemeral");
    expect(args).toContain("--skip-git-repo-check");
    expect(args).toContain("--ignore-rules");
    expect(args).toContain("gpt-test");
    expect(args).toContain("/tmp/run/schema.json");
    expect(args.at(-1)).toBe("-");
  });

  it("adds strict object schema fields recursively", () => {
    const schema = toCodexOutputSchema(TOOL.input_schema);
    const concepts = (schema.properties as Record<string, unknown>).concepts as Record<string, unknown>;
    const item = concepts.items as Record<string, unknown>;
    expect(schema.additionalProperties).toBe(false);
    expect(schema.required).toEqual(["concepts"]);
    expect(item.additionalProperties).toBe(false);
    expect(item.required).toEqual([]);
  });
});

describe("CodexCliProvider generation", () => {
  it("runs codex exec and reads the final output file", async () => {
    let captured: SpawnCapture | undefined;
    mockCodexSpawn({ output: "final answer\n", inspect: (c) => { captured = c; } });
    const provider = new CodexCliProvider("gpt-test", { bin: "codex-test" });

    const result = await provider.complete("sys", [{ role: "user", content: "hi" }], 100);

    expect(result).toBe("final answer");
    expect(spawnMock).toHaveBeenCalledOnce();
    expect(captured?.bin).toBe("codex-test");
    expect(captured?.args).toContain("-C");
    expect(captured?.prompt).toContain("USER MESSAGE:\nhi");
  });

  it("uses JSON schema output for toolCall and returns canonical JSON", async () => {
    let schemaText = "";
    mockCodexSpawn({
      output: "{\n  \"concepts\": []\n}",
      inspect: async (capture) => {
        const schemaPath = capture.args[capture.args.indexOf("--output-schema") + 1];
        schemaText = await readFile(schemaPath, "utf8");
      },
    });
    const provider = new CodexCliProvider(undefined, { bin: "codex-test" });

    const result = await provider.toolCall("sys", [{ role: "user", content: "hi" }], [TOOL], 100);

    expect(result).toBe(JSON.stringify({ concepts: [] }));
    expect(JSON.parse(schemaText)).toEqual(toCodexOutputSchema(TOOL.input_schema));
  });

  it("emits the final answer once for stream()", async () => {
    const chunks: string[] = [];
    mockCodexSpawn({ output: "streamed" });
    const provider = new CodexCliProvider(undefined, { bin: "codex-test" });

    const result = await provider.stream("sys", [{ role: "user", content: "hi" }], 100, (t) => chunks.push(t));

    expect(result).toBe("streamed");
    expect(chunks).toEqual(["streamed"]);
  });

  it("surfaces codex exec stderr on failure", async () => {
    mockCodexSpawn({ code: 1, stderr: "not logged in" });
    const provider = new CodexCliProvider(undefined, { bin: "codex-test" });

    await expect(provider.complete("sys", [{ role: "user", content: "hi" }], 100))
      .rejects.toThrow("not logged in");
  });
});

describe("CodexCliProvider embeddings and factory", () => {
  it("throws a helpful embedding message", async () => {
    const provider = new CodexCliProvider();
    await expect(provider.embed("hello")).rejects.toThrow("does not support embeddings");
  });

  it("resolves from getProvider without an API key", () => {
    process.env.LLMWIKI_PROVIDER = "codex-cli";
    const provider = getProvider();
    expect(provider).toBeInstanceOf(CodexCliProvider);
  });

  it("passes LLMWIKI_MODEL through to the provider", () => {
    process.env.LLMWIKI_PROVIDER = "codex-cli";
    process.env.LLMWIKI_MODEL = "gpt-test";
    expect(Reflect.get(getProvider(), "model")).toBe("gpt-test");
  });
});

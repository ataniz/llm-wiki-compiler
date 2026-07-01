/**
 * Codex CLI LLM provider implementation.
 *
 * This backend treats `codex exec` as the model transport. It authenticates
 * through the user's local Codex CLI login (ChatGPT/OAuth or API-key mode
 * already configured in CODEX_HOME), so llmwiki does not read an OpenAI API key.
 * Each request runs in an isolated temporary working directory and reads the
 * final answer from `--output-last-message` instead of scraping human-oriented
 * stdout.
 */

import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { LLMMessage, LLMProvider, LLMTool } from "../utils/provider.js";

/** Default per-request timeout: Codex can take longer than direct chat APIs. */
const DEFAULT_CODEX_TIMEOUT_MS = 30 * 60 * 1000;
const DEFAULT_CODEX_BIN = "codex";
const DEFAULT_CODEX_SANDBOX = "read-only";

const OUTPUT_ONLY_DIRECTIVE =
  "Respond with only the requested content. Do not include preamble, commentary, or sign-off.";

/** Options for constructing a Codex CLI provider. */
interface CodexCliOptions {
  bin?: string;
  codexHome?: string;
  sandbox?: string;
  timeoutMs?: number;
}

/** Runtime files for a single Codex invocation. */
interface CodexRunFiles {
  dir: string;
  outputPath: string;
  schemaPath?: string;
}

/** Result of a spawned Codex subprocess. */
interface ProcessResult {
  code: number | null;
  stdout: string;
  stderr: string;
}

/** Read a non-empty environment variable or return undefined. */
function optionalEnv(name: string): string | undefined {
  const value = process.env[name]?.trim();
  return value ? value : undefined;
}

/** Parse a positive timeout override from the environment. */
function timeoutEnv(name: string): number | undefined {
  const raw = optionalEnv(name);
  if (!raw) return undefined;
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

/** Resolve Codex CLI provider options from environment variables. */
function resolveCodexCliOptions(): CodexCliOptions {
  return {
    bin: optionalEnv("LLMWIKI_CODEX_BIN"),
    codexHome: optionalEnv("LLMWIKI_CODEX_HOME"),
    sandbox: optionalEnv("LLMWIKI_CODEX_SANDBOX"),
    timeoutMs: timeoutEnv("LLMWIKI_CODEX_TIMEOUT_MS"),
  };
}

/** Build the prompt Codex receives over stdin. */
export function buildCodexPrompt(system: string, messages: LLMMessage[]): string {
  const renderedMessages = messages
    .map((message) => `${message.role.toUpperCase()} MESSAGE:\n${message.content}`)
    .join("\n\n");
  return `${system}\n\n${OUTPUT_ONLY_DIRECTIVE}\n\n${renderedMessages}`;
}

/** Convert a tool request into a structured-output prompt. */
function buildToolPrompt(system: string, messages: LLMMessage[], tool: LLMTool): string {
  return [
    buildCodexPrompt(system, messages),
    "",
    `Return a JSON object for the "${tool.name}" result.`,
    `Tool description: ${tool.description}`,
    "The final response must match the provided JSON schema exactly.",
  ].join("\n");
}

/** Return true when a JSON-schema fragment represents an object. */
function isObjectSchema(value: Record<string, unknown>): boolean {
  return value.type === "object" || Boolean(value.properties);
}

/** Codex structured output requires object schemas to reject extra keys. */
export function toCodexOutputSchema(schema: Record<string, unknown>): Record<string, unknown> {
  const next: Record<string, unknown> = { ...schema };
  if (isObjectSchema(next)) {
    next.additionalProperties = false;
    next.properties = mapSchemaRecord(next.properties);
    next.required = Object.keys((next.properties as Record<string, unknown>) ?? {});
  }
  if (next.items && typeof next.items === "object" && !Array.isArray(next.items)) {
    next.items = toCodexOutputSchema(next.items as Record<string, unknown>);
  }
  return next;
}

/** Recursively normalize named child schemas. */
function mapSchemaRecord(value: unknown): unknown {
  if (!value || typeof value !== "object" || Array.isArray(value)) return value;
  return Object.fromEntries(
    Object.entries(value).map(([key, child]) => [
      key,
      child && typeof child === "object" && !Array.isArray(child)
        ? toCodexOutputSchema(child as Record<string, unknown>)
        : child,
    ]),
  );
}

/** Build `codex exec` arguments for a single isolated request. */
export function buildCodexExecArgs(files: CodexRunFiles, model: string | undefined, sandbox: string): string[] {
  const args = [
    "exec",
    "--ephemeral",
    "--skip-git-repo-check",
    "--sandbox",
    sandbox,
    "--ignore-rules",
    "-C",
    files.dir,
    "--output-last-message",
    files.outputPath,
  ];
  if (model) args.push("--model", model);
  if (files.schemaPath) args.push("--output-schema", files.schemaPath);
  args.push("-");
  return args;
}

/** Environment for the spawned Codex process. */
function buildProcessEnv(codexHome: string | undefined): NodeJS.ProcessEnv {
  const env = { ...process.env };
  if (codexHome) env.CODEX_HOME = codexHome;
  return env;
}

/** Create temporary files used by one Codex run. */
async function createRunFiles(schema?: Record<string, unknown>): Promise<CodexRunFiles> {
  const dir = await mkdtemp(path.join(tmpdir(), "llmwiki-codex-"));
  const files: CodexRunFiles = { dir, outputPath: path.join(dir, "last-message.txt") };
  if (schema) {
    files.schemaPath = path.join(dir, "schema.json");
    await writeFile(files.schemaPath, JSON.stringify(schema, null, 2), "utf8");
  }
  return files;
}

/** Spawn Codex, feed the prompt over stdin, and collect diagnostics. */
async function spawnCodex(
  bin: string,
  args: string[],
  prompt: string,
  env: NodeJS.ProcessEnv,
  timeoutMs: number,
): Promise<ProcessResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { env, stdio: ["pipe", "pipe", "pipe"] });
    const timer = setTimeout(() => child.kill("SIGTERM"), timeoutMs);
    let stdout = "";
    let stderr = "";
    child.stdout?.on("data", (chunk) => { stdout += chunk.toString(); });
    child.stderr?.on("data", (chunk) => { stderr += chunk.toString(); });
    child.on("error", (error) => { clearTimeout(timer); reject(error); });
    child.on("close", (code) => { clearTimeout(timer); resolve({ code, stdout, stderr }); });
    child.stdin?.end(prompt);
  });
}

/** Throw a compact error for a failed Codex subprocess. */
function assertProcessSuccess(result: ProcessResult): void {
  if (result.code === 0) return;
  const detail = (result.stderr || result.stdout || `exit code ${result.code}`).trim();
  throw new Error(`codex exec failed: ${detail}`);
}

/** Parse and re-stringify structured output so callers receive canonical JSON. */
function normalizeJsonOutput(text: string): string {
  return JSON.stringify(JSON.parse(text));
}

/** Codex CLI-backed LLM provider using the local Codex login. */
export class CodexCliProvider implements LLMProvider {
  private readonly model?: string;
  private readonly options: Required<Omit<CodexCliOptions, "codexHome">> & Pick<CodexCliOptions, "codexHome">;

  constructor(model?: string, options: CodexCliOptions = resolveCodexCliOptions()) {
    this.model = model?.trim() || undefined;
    this.options = {
      bin: options.bin ?? DEFAULT_CODEX_BIN,
      codexHome: options.codexHome,
      sandbox: options.sandbox ?? DEFAULT_CODEX_SANDBOX,
      timeoutMs: options.timeoutMs ?? DEFAULT_CODEX_TIMEOUT_MS,
    };
  }

  /** Send a single non-streaming request through `codex exec`. */
  async complete(system: string, messages: LLMMessage[], _maxTokens: number): Promise<string> {
    return this.runCodex(buildCodexPrompt(system, messages));
  }

  /** Codex CLI does not expose token streaming here; emit the final answer once. */
  async stream(
    system: string,
    messages: LLMMessage[],
    maxTokens: number,
    onToken?: (text: string) => void,
  ): Promise<string> {
    const text = await this.complete(system, messages, maxTokens);
    onToken?.(text);
    return text;
  }

  /** Use Codex structured output for llmwiki's tool-call-shaped requests. */
  async toolCall(
    system: string,
    messages: LLMMessage[],
    tools: LLMTool[],
    _maxTokens: number,
  ): Promise<string> {
    const tool = tools[0];
    if (!tool) throw new Error("Codex CLI provider requires at least one tool schema.");
    const output = await this.runCodex(buildToolPrompt(system, messages, tool), toCodexOutputSchema(tool.input_schema));
    return normalizeJsonOutput(output);
  }

  /** Codex CLI has no embeddings endpoint; compile treats embedding failures as non-fatal. */
  async embed(_text: string): Promise<number[]> {
    throw new Error(
      "Codex CLI provider does not support embeddings.\n" +
      "  Compile still works; query falls back when semantic search is unavailable.",
    );
  }

  /** Codex CLI has no batch embeddings endpoint. */
  async embedBatch(_texts: string[]): Promise<number[][]> {
    await this.embed("");
    return [];
  }

  /** Run Codex and return the final answer file contents. */
  private async runCodex(prompt: string, schema?: Record<string, unknown>): Promise<string> {
    const files = await createRunFiles(schema);
    try {
      const args = buildCodexExecArgs(files, this.model, this.options.sandbox);
      const env = buildProcessEnv(this.options.codexHome);
      const result = await spawnCodex(this.options.bin, args, prompt, env, this.options.timeoutMs);
      assertProcessSuccess(result);
      return (await readFile(files.outputPath, "utf8")).trimEnd();
    } finally {
      await rm(files.dir, { recursive: true, force: true });
    }
  }
}

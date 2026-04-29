import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdir, readFile, readdir, stat, writeFile, appendFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

export type RunStatus = "queued" | "running" | "succeeded" | "failed" | "timeout";

export type TerminalConfig = {
  symbol: string;
  startDate: string;
  endDate: string;
  interval: string;
  initialCapital: number;
  commissionPerOrder: number;
  slippageBps: number;
  liquidateOnFinish: boolean;
  theme: "dark" | "light";
};

export type RunRecord = {
  id: string;
  status: RunStatus;
  createdAt: string;
  updatedAt: string;
  startedAt?: string;
  finishedAt?: string;
  config: TerminalConfig;
  error?: string;
  exitCode?: number | null;
};

export class TerminalHttpError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "TerminalHttpError";
    this.status = status;
  }
}

const here = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(here, "../../../..");
const RUNNER_PATH = path.join(REPO_ROOT, "tools", "maif_terminal_runner.py");
const RUNS_ROOT = process.env.MAIF_RUNS_DIR
  ? path.resolve(process.env.MAIF_RUNS_DIR)
  : path.join(REPO_ROOT, ".maif-runs");

const MAX_CODE_CHARS = 24_000;
const MAX_LOG_CHARS = 80_000;
const RUN_TIMEOUT_MS = Number(process.env.MAIF_RUN_TIMEOUT_MS || 300_000);
const TERMINAL_ACCESS_KEY = process.env.MAIF_TERMINAL_KEY || "";
const TERMINAL_ENABLED = process.env.MAIF_TERMINAL_ENABLED !== "false";

const ARTIFACTS = [
  { key: "bar", label: "Bar Backtest", filename: "scorecard_bartest.png" },
  { key: "monteCarlo", label: "Monte Carlo", filename: "scorecard_montecarlo.png" },
  { key: "eventDriven", label: "Event Driven", filename: "scorecard_eventdriven.png" },
  { key: "scorecard", label: "Scorecard", filename: "scorecard_scorecard.png" },
] as const;

type GlobalQueue = typeof globalThis & {
  __maifRunQueue?: Promise<void>;
};

function nowIso() {
  return new Date().toISOString();
}

function runDir(id: string) {
  assertRunId(id);
  return path.join(RUNS_ROOT, id);
}

function assertRunId(id: string) {
  if (!/^[a-f0-9-]{36}$/i.test(id)) {
    throw new Error("Invalid run id");
  }
}

function validateConfig(input: Partial<TerminalConfig> | undefined): TerminalConfig {
  const cfg = input || {};
  const symbol = String(cfg.symbol || "SPY").trim().toUpperCase();
  const startDate = String(cfg.startDate || "2022-01-01");
  const endDate = String(cfg.endDate || "2025-12-31");
  const interval = String(cfg.interval || "1d");
  const theme = cfg.theme === "light" ? "light" : "dark";

  if (!/^[A-Z0-9._=-]{1,16}$/.test(symbol)) {
    throw new Error("Symbol must be 1-16 ticker characters");
  }
  if (!/^\d{4}-\d{2}-\d{2}$/.test(startDate) || !/^\d{4}-\d{2}-\d{2}$/.test(endDate)) {
    throw new Error("Dates must use YYYY-MM-DD");
  }
  if (new Date(startDate) >= new Date(endDate)) {
    throw new Error("Start date must be before end date");
  }
  if (!["1d", "1h", "30m", "15m", "5m"].includes(interval)) {
    throw new Error("Unsupported interval");
  }

  return {
    symbol,
    startDate,
    endDate,
    interval,
    initialCapital: clampNumber(cfg.initialCapital, 1_000, 100_000_000, 100_000),
    commissionPerOrder: clampNumber(cfg.commissionPerOrder, 0, 1_000, 1),
    slippageBps: clampNumber(cfg.slippageBps, 0, 500, 2),
    liquidateOnFinish: Boolean(cfg.liquidateOnFinish),
    theme,
  };
}

function clampNumber(value: unknown, min: number, max: number, fallback: number) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function terminalRuntime() {
  return {
    enabled: TERMINAL_ENABLED,
    requiresAccessKey: Boolean(TERMINAL_ACCESS_KEY),
    maxCodeChars: MAX_CODE_CHARS,
    timeoutSeconds: Math.round(RUN_TIMEOUT_MS / 1000),
  };
}

export function assertTerminalAccess(request: Request) {
  if (!TERMINAL_ENABLED) {
    throw new TerminalHttpError("MAIF Terminal is disabled on this deployment", 503);
  }

  if (!TERMINAL_ACCESS_KEY) return;

  const headerKey = request.headers.get("x-maif-terminal-key") || "";
  const auth = request.headers.get("authorization") || "";
  const bearerKey = auth.toLowerCase().startsWith("bearer ") ? auth.slice(7).trim() : "";

  if (headerKey !== TERMINAL_ACCESS_KEY && bearerKey !== TERMINAL_ACCESS_KEY) {
    throw new TerminalHttpError("Terminal access code required", 401);
  }
}

export async function createRun(input: { code?: unknown; config?: Partial<TerminalConfig> }) {
  const code = String(input.code || "");
  if (code.trim().length < 80) {
    throw new Error("Strategy code is too short to run");
  }
  if (code.length > MAX_CODE_CHARS) {
    throw new Error(`Strategy code is too large; limit is ${MAX_CODE_CHARS} characters`);
  }

  const id = randomUUID();
  const dir = runDir(id);
  const config = validateConfig(input.config);
  const record: RunRecord = {
    id,
    status: "queued",
    createdAt: nowIso(),
    updatedAt: nowIso(),
    config,
  };

  await mkdir(dir, { recursive: true });
  await writeFile(path.join(dir, "strategy.py"), code, "utf8");
  await writeFile(path.join(dir, "config.json"), JSON.stringify(config, null, 2), "utf8");
  await writeRecord(id, record);
  await appendLog(id, `[queue] ${id} queued for ${config.symbol} ${config.startDate} -> ${config.endDate}\n`);
  enqueueRun(id);

  return publicRun(record, "");
}

export async function listRuns() {
  await mkdir(RUNS_ROOT, { recursive: true });
  const entries = await readdir(RUNS_ROOT, { withFileTypes: true });
  const records = await Promise.all(
    entries
      .filter((entry) => entry.isDirectory())
      .map(async (entry) => {
        try {
          return await readRecord(entry.name);
        } catch {
          return null;
        }
      }),
  );

  return records
    .filter((record): record is RunRecord => Boolean(record))
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    .slice(0, 20)
    .map((record) => publicRun(record, ""));
}

export async function getRun(id: string) {
  const record = await readRecord(id);
  const logs = await readLogs(id);
  let result = null;

  try {
    result = JSON.parse(await readFile(path.join(runDir(id), "result.json"), "utf8"));
  } catch {
    result = null;
  }

  return {
    ...publicRun(record, logs),
    result,
  };
}

export async function readArtifact(id: string, name: string) {
  assertRunId(id);
  const allowed = new Set(ARTIFACTS.map((artifact) => artifact.filename));
  if (!allowed.has(name)) {
    throw new Error("Unknown artifact");
  }

  const filePath = path.join(runDir(id), name);
  await stat(filePath);
  return {
    data: await readFile(filePath),
    contentType: "image/png",
  };
}

async function readRecord(id: string): Promise<RunRecord> {
  assertRunId(id);
  return JSON.parse(await readFile(path.join(runDir(id), "run.json"), "utf8"));
}

async function writeRecord(id: string, record: RunRecord) {
  await writeFile(path.join(runDir(id), "run.json"), JSON.stringify(record, null, 2), "utf8");
}

async function updateRecord(id: string, patch: Partial<RunRecord>) {
  const previous = await readRecord(id);
  await writeRecord(id, {
    ...previous,
    ...patch,
    updatedAt: nowIso(),
  });
}

async function appendLog(id: string, text: string) {
  await appendFile(path.join(runDir(id), "logs.txt"), text, "utf8");
}

async function readLogs(id: string) {
  try {
    const logs = await readFile(path.join(runDir(id), "logs.txt"), "utf8");
    return logs.length > MAX_LOG_CHARS ? logs.slice(-MAX_LOG_CHARS) : logs;
  } catch {
    return "";
  }
}

function publicRun(record: RunRecord, logs: string) {
  return {
    ...record,
    logs,
    sharePath: `/sachittumuluri/terminal/runs/${record.id}`,
    artifacts: ARTIFACTS.map((artifact) => ({
      ...artifact,
      url: `/api/runs/${record.id}/artifact?name=${encodeURIComponent(artifact.filename)}`,
    })),
  };
}

function enqueueRun(id: string) {
  const globalQueue = globalThis as GlobalQueue;
  const previous = globalQueue.__maifRunQueue || Promise.resolve();
  globalQueue.__maifRunQueue = previous
    .catch(() => undefined)
    .then(() => executeRun(id));
}

async function executeRun(id: string) {
  const dir = runDir(id);
  const startedAt = nowIso();
  await updateRecord(id, { status: "running", startedAt, error: undefined, exitCode: undefined });
  await appendLog(id, `[runner] starting sandboxed Python worker\n`);

  const python = process.env.MAIF_PYTHON || "python3";
  const child = spawn(
    python,
    [
      RUNNER_PATH,
      "--run-dir",
      dir,
      "--code",
      path.join(dir, "strategy.py"),
      "--config",
      path.join(dir, "config.json"),
    ],
    {
      cwd: REPO_ROOT,
      env: {
        PATH: process.env.PATH || "",
        HOME: process.env.HOME || dir,
        TMPDIR: dir,
        PYTHONPATH: [REPO_ROOT, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
        PYTHONUNBUFFERED: "1",
        MPLBACKEND: "Agg",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    child.kill("SIGKILL");
  }, RUN_TIMEOUT_MS);

  child.stdout.on("data", (chunk) => {
    void appendLog(id, chunk.toString());
  });
  child.stderr.on("data", (chunk) => {
    void appendLog(id, chunk.toString());
  });

  const exitCode = await new Promise<number | null>((resolve) => {
    child.on("error", async (error) => {
      await appendLog(id, `[runner] failed to start: ${error.message}\n`);
      resolve(1);
    });
    child.on("close", resolve);
  });
  clearTimeout(timeout);

  if (timedOut) {
    await appendLog(id, `[runner] timed out after ${Math.round(RUN_TIMEOUT_MS / 1000)}s\n`);
    await updateRecord(id, {
      status: "timeout",
      finishedAt: nowIso(),
      exitCode,
      error: "Run timed out",
    });
    return;
  }

  let runnerResult: { ok?: boolean; error?: string } | null = null;
  try {
    runnerResult = JSON.parse(await readFile(path.join(dir, "result.json"), "utf8"));
  } catch {
    runnerResult = null;
  }

  const ok = exitCode === 0 && runnerResult?.ok !== false;
  await updateRecord(id, {
    status: ok ? "succeeded" : "failed",
    finishedAt: nowIso(),
    exitCode,
    error: ok ? undefined : runnerResult?.error || `Worker exited with code ${exitCode}`,
  });
  await appendLog(id, ok ? `[runner] completed successfully\n` : `[runner] failed\n`);
}

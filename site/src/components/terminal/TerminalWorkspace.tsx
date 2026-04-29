import { type FormEvent, useEffect, useState } from "react";
import RunViewer from "./RunViewer";

type RunSummary = {
  id: string;
  status: string;
  createdAt: string;
  sharePath: string;
  config: {
    symbol: string;
    startDate: string;
    endDate: string;
    interval: string;
  };
  result?: {
    strategyName?: string;
  } | null;
};

type TerminalRuntime = {
  enabled: boolean;
  requiresAccessKey: boolean;
  maxCodeChars: number;
  timeoutSeconds: number;
};

const starterCode = `import pandas as pd
from strategy.base import Strategy, Signal


class MyStrategy(Strategy):
    @property
    def name(self) -> str:
        return "SMA Crossover"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        signals = pd.Series(Signal.HOLD, index=df.index)

        fast = df["Close"].rolling(20).mean()
        slow = df["Close"].rolling(60).mean()

        for i in range(1, len(df)):
            if fast.iloc[i] > slow.iloc[i] and fast.iloc[i - 1] <= slow.iloc[i - 1]:
                signals.iloc[i] = Signal.BUY
            elif fast.iloc[i] < slow.iloc[i] and fast.iloc[i - 1] >= slow.iloc[i - 1]:
                signals.iloc[i] = Signal.SELL

        return signals
`;

export default function TerminalWorkspace() {
  const [code, setCode] = useState(starterCode);
  const [runId, setRunId] = useState("");
  const [recentRuns, setRecentRuns] = useState<RunSummary[]>([]);
  const [terminal, setTerminal] = useState<TerminalRuntime | null>(null);
  const [accessKey, setAccessKey] = useState("");
  const [recentNotice, setRecentNotice] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [config, setConfig] = useState({
    symbol: "SPY",
    startDate: "2022-01-01",
    endDate: "2025-12-31",
    interval: "1d",
    initialCapital: 100000,
    commissionPerOrder: 1,
    slippageBps: 2,
    liquidateOnFinish: false,
    theme: "dark",
  });

  useEffect(() => {
    const savedKey = window.localStorage.getItem("maif-terminal-key") || "";
    setAccessKey(savedKey);
    void loadTerminal(savedKey);
  }, []);

  async function loadTerminal(key: string) {
    try {
      const response = await fetch("/api/terminal");
      const body = await response.json();
      if (response.ok) setTerminal(body.terminal);
    } catch {
      setTerminal(null);
    }
    await loadRecentRuns(key);
  }

  async function loadRecentRuns(key = accessKey) {
    try {
      const response = await fetch("/api/runs", {
        headers: key.trim() ? { "x-maif-terminal-key": key.trim() } : undefined,
      });
      const body = await response.json();
      if (response.ok) {
        setRecentRuns(body.runs || []);
        setRecentNotice("");
      } else if (response.status === 401) {
        setRecentRuns([]);
        setRecentNotice("Enter the terminal access code to load recent runs.");
      }
    } catch {
      setRecentRuns([]);
      setRecentNotice("Recent runs are unavailable on this deployment.");
    }
  }

  async function submitRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setIsSubmitting(true);
    setError("");

    try {
      const response = await fetch("/api/runs", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...(accessKey.trim() ? { "x-maif-terminal-key": accessKey.trim() } : {}),
        },
        body: JSON.stringify({ code, config }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error || "Unable to start run");
      setRunId(body.run.id);
      await loadRecentRuns(accessKey);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to start run");
    } finally {
      setIsSubmitting(false);
    }
  }

  function updateConfig(key: keyof typeof config, value: string | number | boolean) {
    setConfig((previous) => ({ ...previous, [key]: value }));
  }

  function updateAccessKey(value: string) {
    setAccessKey(value);
    window.localStorage.setItem("maif-terminal-key", value);
  }

  const runDisabled =
    isSubmitting ||
    terminal?.enabled === false ||
    Boolean(terminal?.requiresAccessKey && !accessKey.trim());

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_24rem]">
      <form onSubmit={submitRun} className="min-w-0 border border-hair bg-white">
        <div className="flex flex-col gap-4 border-b border-hair p-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">MAIF Terminal</div>
            <h1 className="mt-2 font-display text-[2.2rem] leading-none text-ink">Strategy workspace</h1>
          </div>
          <button
            type="submit"
            disabled={runDisabled}
            className="border border-ink bg-ink px-4 py-3 font-mono text-[0.72rem] uppercase tracking-[0.16em] text-paper disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isSubmitting
              ? "Queueing"
              : terminal?.requiresAccessKey && !accessKey.trim()
                ? "Access required"
                : "Run protocol"}
          </button>
        </div>

        {terminal?.enabled === false && (
          <div className="border-b border-negative/40 bg-white px-4 py-3 text-sm text-negative">
            Terminal execution is disabled on this deployment.
          </div>
        )}
        {error && <div className="border-b border-negative/40 bg-white px-4 py-3 text-sm text-negative">{error}</div>}

        <div className="grid gap-0 xl:grid-cols-[minmax(0,1fr)_17rem]">
          <div className="min-w-0 border-b border-hair xl:border-b-0 xl:border-r">
            <div className="flex items-center justify-between border-b border-hair bg-paper px-4 py-3">
              <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">strategy.py</div>
              <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">
                {code.split("\n").length} lines
              </div>
            </div>
            <textarea
              value={code}
              onChange={(event) => setCode(event.target.value)}
              spellCheck={false}
              className="block h-[40rem] w-full resize-y border-0 bg-[#0E1412] p-4 font-mono text-[0.82rem] leading-6 text-[#EAF2EC] outline-none"
            />
          </div>

          <aside className="p-4">
            <fieldset className="space-y-4">
              <label className="block">
                <span className="label">Symbol</span>
                <input
                  value={config.symbol}
                  onChange={(event) => updateConfig("symbol", event.target.value.toUpperCase())}
                  className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                />
              </label>
              <div className="grid grid-cols-2 gap-3">
                <label className="block">
                  <span className="label">Start</span>
                  <input
                    type="date"
                    value={config.startDate}
                    onChange={(event) => updateConfig("startDate", event.target.value)}
                    className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                  />
                </label>
                <label className="block">
                  <span className="label">End</span>
                  <input
                    type="date"
                    value={config.endDate}
                    onChange={(event) => updateConfig("endDate", event.target.value)}
                    className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                  />
                </label>
              </div>
              <label className="block">
                <span className="label">Interval</span>
                <select
                  value={config.interval}
                  onChange={(event) => updateConfig("interval", event.target.value)}
                  className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                >
                  <option value="1d">1d</option>
                  <option value="1h">1h</option>
                  <option value="30m">30m</option>
                  <option value="15m">15m</option>
                  <option value="5m">5m</option>
                </select>
              </label>
              <label className="block">
                <span className="label">Capital</span>
                <input
                  type="number"
                  value={config.initialCapital}
                  min={1000}
                  step={1000}
                  onChange={(event) => updateConfig("initialCapital", Number(event.target.value))}
                  className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                />
              </label>
              <div className="grid grid-cols-2 gap-3">
                <label className="block">
                  <span className="label">Commission</span>
                  <input
                    type="number"
                    value={config.commissionPerOrder}
                    min={0}
                    step={0.25}
                    onChange={(event) => updateConfig("commissionPerOrder", Number(event.target.value))}
                    className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                  />
                </label>
                <label className="block">
                  <span className="label">Slippage bps</span>
                  <input
                    type="number"
                    value={config.slippageBps}
                    min={0}
                    step={0.5}
                    onChange={(event) => updateConfig("slippageBps", Number(event.target.value))}
                    className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                  />
                </label>
              </div>
              <label className="flex items-center justify-between gap-4 border-y border-hair py-3">
                <span>
                  <span className="label block">Liquidate on finish</span>
                  <span className="mt-1 block text-xs leading-5 text-muted">Force flat at the final bar.</span>
                </span>
                <input
                  type="checkbox"
                  checked={config.liquidateOnFinish}
                  onChange={(event) => updateConfig("liquidateOnFinish", event.target.checked)}
                  className="h-4 w-4 accent-primary"
                />
              </label>
              <label className="block">
                <span className="label">Scorecard theme</span>
                <select
                  value={config.theme}
                  onChange={(event) => updateConfig("theme", event.target.value)}
                  className="mt-1 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                >
                  <option value="dark">Dark</option>
                  <option value="light">Light</option>
                </select>
              </label>
            </fieldset>
          </aside>
        </div>
      </form>

      <aside className="space-y-6">
        <section className="border border-hair bg-white">
          <div className="border-b border-hair p-4">
            <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">Recent runs</div>
          </div>
          {terminal?.requiresAccessKey && (
            <div className="border-b border-hair p-4">
              <label className="block">
                <span className="label">Terminal access</span>
                <input
                  type="password"
                  value={accessKey}
                  onChange={(event) => updateAccessKey(event.target.value)}
                  placeholder="Access code"
                  className="mt-2 w-full border border-hair bg-paper px-3 py-2 font-mono text-sm text-ink"
                />
              </label>
              <button
                type="button"
                onClick={() => loadRecentRuns(accessKey)}
                className="mt-3 border border-ink px-3 py-2 font-mono text-[0.68rem] uppercase tracking-[0.14em] text-ink"
              >
                Apply
              </button>
            </div>
          )}
          <div className="divide-y divide-hair">
            {recentNotice && (
              <div className="p-4 text-sm leading-6 text-muted">{recentNotice}</div>
            )}
            {recentRuns.length === 0 && (
              <div className="p-4 text-sm leading-6 text-muted">
                {recentNotice ? "No runs loaded." : "No terminal runs have been queued on this server."}
              </div>
            )}
            {recentRuns.map((run) => (
              <button
                key={run.id}
                type="button"
                onClick={() => setRunId(run.id)}
                className="block w-full p-4 text-left hover:bg-paper"
              >
                <div className="flex items-center justify-between gap-3">
                  <span className="font-mono text-[0.72rem] uppercase tracking-[0.14em] text-ink">
                    {run.config.symbol}
                  </span>
                  <span className="font-mono text-[0.62rem] uppercase tracking-[0.14em] text-muted">{run.status}</span>
                </div>
                <div className="mt-2 text-sm leading-5 text-muted">
                  {run.config.startDate} to {run.config.endDate}
                </div>
              </button>
            ))}
          </div>
        </section>

        <section className="border border-hair bg-white p-4">
          <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">Runner boundary</div>
          <p className="mt-3 text-sm leading-6 text-ink">
            Runs execute in a Python subprocess with import restrictions, resource limits, a timeout, and isolated artifacts.
            Set <code className="font-mono text-[0.82em]">MAIF_TERMINAL_KEY</code> before sharing a live deployment.
          </p>
        </section>
      </aside>

      {runId && (
        <div className="lg:col-span-2">
          <RunViewer runId={runId} />
        </div>
      )}
    </div>
  );
}

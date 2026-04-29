import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type RunStatus = "queued" | "running" | "succeeded" | "failed" | "timeout";

type Artifact = {
  key: string;
  label: string;
  filename: string;
  url: string;
};

type RunResponse = {
  id: string;
  status: RunStatus;
  createdAt: string;
  startedAt?: string;
  finishedAt?: string;
  sharePath: string;
  logs: string;
  error?: string;
  artifacts: Artifact[];
  result?: TerminalResult | null;
};

type TerminalResult = {
  ok: boolean;
  error?: string;
  strategyName?: string;
  symbol?: string;
  gradeEstimate?: string;
  engines?: {
    bar: EngineResult;
    event: EngineResult;
  };
  divergence?: {
    returnPct?: number | null;
    sharpe?: number | null;
    maxDrawdownPct?: number | null;
  };
};

type EngineResult = {
  metrics: Record<string, number | null>;
  equity: Array<{ date: string; equity: number | null; benchmark: number | null }>;
  trades: Array<Record<string, unknown>>;
  fills: Array<Record<string, unknown>>;
};

const metricLabels: Record<string, string> = {
  total_return_pct: "Total Return",
  annual_return_pct: "Annual Return",
  benchmark_return_pct: "Benchmark",
  sharpe_ratio: "Sharpe",
  sortino_ratio: "Sortino",
  calmar_ratio: "Calmar",
  max_drawdown_pct: "Max Drawdown",
  volatility_annual_pct: "Volatility",
  num_trades: "Trades",
  win_rate: "Win Rate",
  profit_factor: "Profit Factor",
  days_in_market_pct: "Exposure",
  total_commissions: "Commissions",
  total_slippage: "Slippage",
};

const percentMetrics = new Set([
  "total_return_pct",
  "annual_return_pct",
  "benchmark_return_pct",
  "max_drawdown_pct",
  "volatility_annual_pct",
  "win_rate",
  "days_in_market_pct",
  "avg_trade_return_pct",
  "best_trade_pct",
  "worst_trade_pct",
]);

const moneyMetrics = new Set(["expectancy", "total_commissions", "total_slippage"]);

export default function RunViewer({
  runId,
  compact = false,
}: {
  runId: string;
  compact?: boolean;
}) {
  const [run, setRun] = useState<RunResponse | null>(null);
  const [error, setError] = useState("");
  const [engine, setEngine] = useState<"bar" | "event">("bar");
  const [artifactKey, setArtifactKey] = useState("scorecard");
  const [copied, setCopied] = useState<"link" | "update" | "">("");

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const response = await fetch(`/api/runs/${runId}`);
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || "Unable to load run");
        if (!cancelled) {
          setRun(body.run);
          setError("");
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : "Unable to load run");
      }
    }

    void load();
    const timer = window.setInterval(() => {
      if (!cancelled && run?.status !== "succeeded" && run?.status !== "failed" && run?.status !== "timeout") {
        void load();
      }
    }, 1600);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, run?.status]);

  const result = run?.result;
  const activeEngine = result?.engines?.[engine];
  const activeArtifact = run?.artifacts.find((artifact) => artifact.key === artifactKey) || run?.artifacts[0];
  const shareUrl = useMemo(() => {
    if (!run) return "";
    return `${window.location.origin}${run.sharePath}`;
  }, [run]);

  async function copyShareLink() {
    if (!shareUrl) return;
    await navigator.clipboard.writeText(shareUrl);
    setCopied("link");
    window.setTimeout(() => setCopied(""), 1400);
  }

  async function copySendableUpdate() {
    if (!shareUrl || !run) return;
    await navigator.clipboard.writeText(sendableUpdate(run, shareUrl));
    setCopied("update");
    window.setTimeout(() => setCopied(""), 1400);
  }

  if (error) {
    return <div className="border border-negative/40 bg-white p-4 text-sm text-negative">{error}</div>;
  }

  if (!run) {
    return <div className="border border-hair bg-white p-4 font-mono text-xs uppercase tracking-[0.14em] text-muted">Loading run</div>;
  }

  return (
    <section className={compact ? "" : "border border-hair bg-white"}>
      <header className="flex flex-col gap-4 border-b border-hair p-4 md:flex-row md:items-start md:justify-between">
        <div>
          <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-muted">
            Run {run.id.slice(0, 8)}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <h2 className="font-display text-[1.65rem] leading-tight text-ink">
              {result?.strategyName || "Strategy run"}
            </h2>
            <StatusBadge status={run.status} />
            {result?.gradeEstimate && <span className="grade grade--b">{result.gradeEstimate}</span>}
          </div>
          {run.error && <p className="mt-2 text-sm leading-6 text-negative">{run.error}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={copySendableUpdate}
            className="border border-hair px-3 py-2 font-mono text-[0.68rem] uppercase tracking-[0.14em] text-ink hover:border-ink"
          >
            {copied === "update" ? "Copied" : "Copy update"}
          </button>
          <a
            href={run.sharePath}
            className="border border-hair px-3 py-2 font-mono text-[0.68rem] uppercase tracking-[0.14em] text-ink hover:border-ink"
          >
            Open
          </a>
          <button
            type="button"
            onClick={copyShareLink}
            className="border border-ink bg-ink px-3 py-2 font-mono text-[0.68rem] uppercase tracking-[0.14em] text-paper"
          >
            {copied === "link" ? "Copied" : "Copy link"}
          </button>
        </div>
      </header>

      {shareUrl && (
        <div className="border-b border-hair bg-paper px-4 py-3">
          <div className="label">Share link</div>
          <div className="mt-1 break-all font-mono text-[0.78rem] leading-5 text-ink">{shareUrl}</div>
        </div>
      )}

      {activeEngine && (
        <div className="grid gap-0 lg:grid-cols-[minmax(0,1fr)_18rem]">
          <div className="border-b border-hair p-4 lg:border-b-0 lg:border-r">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex border border-hair bg-paper p-1">
                {(["bar", "event"] as const).map((key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setEngine(key)}
                    className={`px-3 py-1.5 font-mono text-[0.68rem] uppercase tracking-[0.14em] ${
                      engine === key ? "bg-ink text-paper" : "text-ink"
                    }`}
                  >
                    {key === "bar" ? "Bar" : "Event"}
                  </button>
                ))}
              </div>
              {result?.symbol && (
                <div className="font-mono text-[0.7rem] uppercase tracking-[0.14em] text-muted">
                  {result.symbol}
                </div>
              )}
            </div>

            <div className="h-[21rem] w-full">
              <ResponsiveContainer>
                <LineChart data={activeEngine.equity} margin={{ left: 4, right: 10, top: 10, bottom: 0 }}>
                  <CartesianGrid stroke="#E8E4DE" vertical={false} />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: "#8B8680" }} minTickGap={34} />
                  <YAxis
                    tick={{ fontSize: 11, fill: "#8B8680" }}
                    width={62}
                    tickFormatter={(value) => `$${Math.round(Number(value) / 1000)}k`}
                  />
                  <Tooltip
                    formatter={(value) => formatMetricValue("expectancy", Number(value))}
                    labelStyle={{ color: "#0F0F0F" }}
                    contentStyle={{ border: "1px solid #E8E4DE", borderRadius: 0 }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="equity" name="Strategy" dot={false} stroke="#881C1C" strokeWidth={2} />
                  <Line type="monotone" dataKey="benchmark" name="Benchmark" dot={false} stroke="#7B6D5C" strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            {result?.divergence && (
              <div className="mt-4 grid grid-cols-3 border-y border-hair text-sm">
                <DivergenceCell label="Return Δ" value={result.divergence.returnPct} suffix="%" />
                <DivergenceCell label="Sharpe Δ" value={result.divergence.sharpe} />
                <DivergenceCell label="Drawdown Δ" value={result.divergence.maxDrawdownPct} suffix="%" />
              </div>
            )}
          </div>

          <aside className="p-4">
            <MetricGrid metrics={activeEngine.metrics} />
          </aside>
        </div>
      )}

      {run.status === "succeeded" && activeArtifact && (
        <div className="border-t border-hair p-4">
          <div className="mb-4 flex flex-wrap gap-2">
            {run.artifacts.map((artifact) => (
              <button
                key={artifact.key}
                type="button"
                onClick={() => setArtifactKey(artifact.key)}
                className={`border px-3 py-2 font-mono text-[0.68rem] uppercase tracking-[0.14em] ${
                  artifactKey === artifact.key
                    ? "border-ink bg-ink text-paper"
                    : "border-hair bg-white text-ink"
                }`}
              >
                {artifact.label}
              </button>
            ))}
          </div>
          <div className="overflow-hidden border border-hair bg-paper">
            <img src={activeArtifact.url} alt={`${activeArtifact.label} artifact`} className="block w-full" />
          </div>
        </div>
      )}

      <div className="border-t border-hair bg-[#0E1412] p-4 text-[#DCE7DF]">
        <div className="mb-3 flex items-center justify-between gap-3">
          <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-[#8FA89A]">Logs</div>
          <div className="font-mono text-[0.68rem] uppercase tracking-[0.18em] text-[#8FA89A]">
            {run.status}
          </div>
        </div>
        <pre className="max-h-[22rem] overflow-auto whitespace-pre-wrap font-mono text-[0.74rem] leading-6">
          {run.logs || "Waiting for worker output..."}
        </pre>
      </div>
    </section>
  );
}

function StatusBadge({ status }: { status: RunStatus }) {
  const classes: Record<RunStatus, string> = {
    queued: "border-muted text-muted",
    running: "border-primary text-primary",
    succeeded: "border-positive text-positive",
    failed: "border-negative text-negative",
    timeout: "border-negative text-negative",
  };
  return (
    <span className={`border px-2 py-1 font-mono text-[0.64rem] uppercase tracking-[0.14em] ${classes[status]}`}>
      {status}
    </span>
  );
}

function MetricGrid({ metrics }: { metrics: Record<string, number | null> }) {
  const keys = [
    "total_return_pct",
    "benchmark_return_pct",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown_pct",
    "volatility_annual_pct",
    "num_trades",
    "win_rate",
    "profit_factor",
    "days_in_market_pct",
    "total_commissions",
    "total_slippage",
  ];

  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden border border-hair bg-hair">
      {keys.map((key) => (
        <div key={key} className="bg-white p-3">
          <dt className="label">{metricLabels[key] || key}</dt>
          <dd className="mt-1 font-mono text-[0.95rem] text-ink tabular-nums">
            {formatMetricValue(key, metrics[key])}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function DivergenceCell({ label, value, suffix = "" }: { label: string; value?: number | null; suffix?: string }) {
  return (
    <div className="border-r border-hair p-3 last:border-r-0">
      <div className="label">{label}</div>
      <div className="mt-1 font-mono text-base text-ink tabular-nums">{formatPlain(value, suffix)}</div>
    </div>
  );
}

function formatMetricValue(key: string, value: number | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  if (moneyMetrics.has(key)) {
    return value.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 0 });
  }
  if (percentMetrics.has(key)) return `${value.toFixed(2)}%`;
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

function formatPlain(value: number | null | undefined, suffix = "") {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(2)}${suffix}`;
}

function sendableUpdate(run: RunResponse, shareUrl: string) {
  const result = run.result;
  const metrics = result?.engines?.bar?.metrics;
  const lines = [
    `MAIF scorecard: ${result?.strategyName || "Strategy run"}${result?.symbol ? ` on ${result.symbol}` : ""}`,
    `Status: ${run.status}`,
  ];

  if (result?.gradeEstimate) lines.push(`Grade estimate: ${result.gradeEstimate}`);
  if (metrics) {
    lines.push(`Total return: ${formatMetricValue("total_return_pct", metrics.total_return_pct)}`);
    lines.push(`Sharpe: ${formatMetricValue("sharpe_ratio", metrics.sharpe_ratio)}`);
    lines.push(`Max drawdown: ${formatMetricValue("max_drawdown_pct", metrics.max_drawdown_pct)}`);
  }
  lines.push(`Link: ${shareUrl}`);

  return lines.join("\n");
}

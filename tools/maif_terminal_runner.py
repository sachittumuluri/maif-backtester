#!/usr/bin/env python3
"""Execute one MAIF Terminal strategy run in an isolated artifact directory."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import traceback
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backtester import BacktestConfig, Backtester, EventDrivenBacktester, generate_scorecard
from data_layer import DataLayer, YahooFinanceProvider
from strategy.base import Order, Signal, Strategy, StrategyState


SAFE_IMPORT_ROOTS = {
    "datetime",
    "math",
    "numpy",
    "pandas",
    "statistics",
    "strategy",
}

BLOCKED_CALL_NAMES = {
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
    "__import__",
}

BLOCKED_ATTRS = {
    "connect",
    "delete",
    "download",
    "dump",
    "dumps",
    "loads",
    "mkdir",
    "popen",
    "read_csv",
    "read_excel",
    "read_feather",
    "read_json",
    "read_parquet",
    "remove",
    "rename",
    "replace",
    "request",
    "rmdir",
    "run",
    "socket",
    "system",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_json",
    "to_parquet",
    "unlink",
    "write",
}


class StrategyCodeError(ValueError):
    pass


def guarded_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    root = name.split(".", 1)[0]
    if level != 0 or root not in SAFE_IMPORT_ROOTS:
        raise ImportError(f"Import '{name}' is not allowed in MAIF Terminal")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "__build_class__": __build_class__,
    "__import__": guarded_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "object": object,
    "print": print,
    "property": property,
    "range": range,
    "round": round,
    "set": set,
    "staticmethod": staticmethod,
    "str": str,
    "sum": sum,
    "super": super,
    "tuple": tuple,
    "ValueError": ValueError,
    "zip": zip,
}


def install_resource_limits() -> None:
    try:
        import resource
    except Exception:
        return

    try:
        resource.setrlimit(resource.RLIMIT_CPU, (240, 260))
    except Exception:
        pass
    try:
        memory_bytes = 1_600 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    except Exception:
        pass


def validate_code(source: str) -> ast.Module:
    try:
        tree = ast.parse(source, filename="<maif-strategy>")
    except SyntaxError as exc:
        raise StrategyCodeError(f"Syntax error: {exc.msg} on line {exc.lineno}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise StrategyCodeError("global and nonlocal statements are not allowed")
        if isinstance(node, (ast.AsyncFunctionDef, ast.Await)):
            raise StrategyCodeError("async code is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            raise StrategyCodeError(f"dunder name '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise StrategyCodeError(f"dunder attribute '{node.attr}' is not allowed")
            if node.attr in BLOCKED_ATTRS:
                raise StrategyCodeError(f"attribute '{node.attr}' is not allowed")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif node.module:
                modules = [node.module]
            for module in modules:
                root = module.split(".", 1)[0]
                if root not in SAFE_IMPORT_ROOTS:
                    raise StrategyCodeError(f"import '{module}' is not allowed")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BLOCKED_CALL_NAMES:
                raise StrategyCodeError(f"call to '{func.id}' is not allowed")
            if isinstance(func, ast.Attribute) and func.attr in BLOCKED_ATTRS:
                raise StrategyCodeError(f"call to '{func.attr}' is not allowed")

    return tree


def load_strategy(source: str) -> type[Strategy]:
    tree = validate_code(source)
    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "__name__": "__maif_terminal_strategy__",
        "np": np,
        "numpy": np,
        "Order": Order,
        "pd": pd,
        "pandas": pd,
        "Signal": Signal,
        "Strategy": Strategy,
        "StrategyState": StrategyState,
    }
    exec(compile(tree, "<maif-strategy>", "exec"), namespace)

    explicit = namespace.get("MyStrategy")
    if isinstance(explicit, type) and issubclass(explicit, Strategy):
        return explicit

    candidates = [
        value for value in namespace.values()
        if isinstance(value, type) and value is not Strategy and issubclass(value, Strategy)
    ]
    if not candidates:
        raise StrategyCodeError("Define a Strategy subclass named MyStrategy")
    return candidates[-1]


def make_config(raw: dict[str, Any]) -> BacktestConfig:
    kwargs = {
        "initial_capital": float(raw["initialCapital"]),
        "commission_per_order": float(raw["commissionPerOrder"]),
        "slippage_bps": float(raw["slippageBps"]),
        "liquidate_on_finish": bool(raw["liquidateOnFinish"]),
    }
    interval = raw.get("interval", "1d")
    if interval != "1d":
        return BacktestConfig.for_intraday(interval=interval, **kwargs)
    return BacktestConfig(**kwargs)


def fetch_data(raw: dict[str, Any]) -> pd.DataFrame:
    start = date.fromisoformat(raw["startDate"])
    end = date.fromisoformat(raw["endDate"])
    dl = DataLayer()
    dl.add_provider(YahooFinanceProvider())
    return dl.fetch(raw["symbol"], start, end, raw.get("interval", "1d"))


def result_metrics(result) -> dict[str, Any]:
    keys = [
        "total_return_pct",
        "annual_return_pct",
        "benchmark_return_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown_pct",
        "volatility_annual_pct",
        "num_trades",
        "win_rate",
        "profit_factor",
        "expectancy",
        "avg_trade_return_pct",
        "best_trade_pct",
        "worst_trade_pct",
        "days_in_market_pct",
        "turnover",
        "total_commissions",
        "total_slippage",
        "period_years",
    ]
    return {key: clean_value(getattr(result, key)) for key in keys}


def equity_points(result, max_points: int = 900) -> list[dict[str, Any]]:
    equity = result.equity_curve
    benchmark = result.benchmark_curve
    step = max(1, math.ceil(len(equity) / max_points))
    points = []
    for timestamp, value in equity.iloc[::step].items():
        points.append({
            "date": pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M" if result.engine_mode == "event" else "%Y-%m-%d"),
            "equity": clean_value(value),
            "benchmark": clean_value(benchmark.loc[timestamp]),
        })
    return points


def serialize_records(records: list[Any], limit: int = 150) -> list[dict[str, Any]]:
    return [clean_value(record) for record in records[:limit]]


def clean_value(value: Any) -> Any:
    if is_dataclass(value):
        return clean_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): clean_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_value(item) for item in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return clean_float(float(value))
    if isinstance(value, float):
        return clean_float(value)
    if isinstance(value, np.ndarray):
        return clean_value(value.tolist())
    if isinstance(value, Signal):
        return value.value
    return value


def clean_float(value: float) -> float | None:
    if math.isnan(value) or math.isinf(value):
        return None
    return float(value)


def estimated_grade(bar_result, event_result) -> str:
    score = 0
    score += 1 if bar_result.total_return_pct > bar_result.benchmark_return_pct else 0
    score += 1 if bar_result.sharpe_ratio >= 1 else 0
    score += 1 if bar_result.max_drawdown_pct > -20 else 0
    score += 1 if abs(bar_result.total_return_pct - event_result.total_return_pct) <= 5 else 0
    return ["F", "D", "C", "B", "A"][score]


def write_failure(run_dir: Path, message: str) -> None:
    result = {
        "ok": False,
        "error": message,
        "completedAt": datetime.utcnow().isoformat() + "Z",
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--code", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    install_resource_limits()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_raw = json.loads(Path(args.config).read_text(encoding="utf8"))
    source = Path(args.code).read_text(encoding="utf8")

    print("[sandbox] validating strategy source")
    strategy_cls = load_strategy(source)
    strategy = strategy_cls()
    print(f"[strategy] loaded {strategy.name}")

    print(f"[data] fetching {config_raw['symbol']} from Yahoo Finance")
    df = fetch_data(config_raw)
    print(f"[data] received {len(df):,} bars")

    config = make_config(config_raw)
    print("[engine] running bar engine")
    bar_result = Backtester(config).run(strategy_cls(), df)

    print("[engine] running event-driven engine")
    event_result = EventDrivenBacktester(config).run(strategy_cls(), df, symbol=config_raw["symbol"])

    print("[scorecard] rendering 4-page PNG scorecard")
    output_base = run_dir / "scorecard.png"
    generate_scorecard(
        strategy=strategy_cls(),
        df=df,
        config=config,
        output_path=str(output_base),
        symbol=config_raw["symbol"],
        event_driven_results={"result": event_result},
        theme=config_raw.get("theme", "dark"),
    )

    result = {
        "ok": True,
        "completedAt": datetime.utcnow().isoformat() + "Z",
        "strategyName": strategy.name,
        "symbol": config_raw["symbol"],
        "window": {
            "start": config_raw["startDate"],
            "end": config_raw["endDate"],
            "interval": config_raw.get("interval", "1d"),
        },
        "gradeEstimate": estimated_grade(bar_result, event_result),
        "engines": {
            "bar": {
                "metrics": result_metrics(bar_result),
                "equity": equity_points(bar_result),
                "trades": serialize_records(bar_result.trades),
                "fills": serialize_records(bar_result.fills),
            },
            "event": {
                "metrics": result_metrics(event_result),
                "equity": equity_points(event_result),
                "trades": serialize_records(event_result.trades),
                "fills": serialize_records(event_result.fills),
                "orderLog": serialize_records(event_result.order_log, limit=200),
            },
        },
        "divergence": {
            "returnPct": clean_value(event_result.total_return_pct - bar_result.total_return_pct),
            "sharpe": clean_value(event_result.sharpe_ratio - bar_result.sharpe_ratio),
            "maxDrawdownPct": clean_value(event_result.max_drawdown_pct - bar_result.max_drawdown_pct),
        },
        "artifacts": {
            "bar": "scorecard_bartest.png",
            "monteCarlo": "scorecard_montecarlo.png",
            "eventDriven": "scorecard_eventdriven.png",
            "scorecard": "scorecard_scorecard.png",
        },
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("[result] wrote result.json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        run_dir_arg = None
        if "--run-dir" in sys.argv:
            idx = sys.argv.index("--run-dir")
            if idx + 1 < len(sys.argv):
                run_dir_arg = Path(sys.argv[idx + 1])
        traceback.print_exc()
        if run_dir_arg is not None:
            write_failure(run_dir_arg, str(exc))
        raise SystemExit(1)

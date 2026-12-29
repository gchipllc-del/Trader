"""
CBOE regime studies — the evidence behind lib/cboe_tracker's thresholds.

Two questions, both answered from CBOE's own daily history files:

1. ``run_put_study``  — "Does the regime say anything about selling puts?"
   Sells one S&P 500 put every trading day since VIX3M data begins, holds
   it to expiry, and groups the results by the regime the bot would have
   seen that morning. Shows what the gate gives up (premium on paused
   days) and what it avoids (the worst outcomes).

2. ``trades_by_regime`` — "What about MY trades?"
   Groups this bot's closed trades (data/trade_history.json) by the CBOE
   regime on the morning each one was opened. Works retroactively: the
   regime is rebuilt from history, so trades made before the tracker
   existed are included.

Both honor the information lag of the live tracker: a trade opened on day
D is classified by the close of the last trading day BEFORE D, because
that is the newest CBOE data the bot has when it scans.

Read-only. Nothing here places, sizes or blocks a trade.

Modeling limits of the put study (stated in its output too):
    - Index puts priced with Black-Scholes at that day's VIX: no skew, no
      interest rates, no dividends, no bid/ask. Real out-of-the-money puts
      carry more premium than this (skew), so absolute returns are
      understated; comparisons BETWEEN regimes are the point.
    - One sale per day held ~4 weeks means consecutive trades overlap, so
      the rows are not independent samples.
    - The S&P 500 is calmer than the single stocks this bot sells puts on.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

from lib.cboe_tracker import (
    _normalize_config,
    classify_regime,
    load_config,
    load_history,
)

TRADE_HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "trade_history.json"

REGIME_ORDER = ("CALM", "NORMAL", "ELEVATED", "STRESSED", "PANIC")
_N = NormalDist()


# ── Shared: regime by date ───────────────────────────────────────

def load_histories(symbols, cfg: dict, refresh: bool = False) -> dict:
    """{symbol: [(date, close)]} through the tracker's cache."""
    out = {}
    allow_network = True
    for symbol in symbols:
        loaded = load_history(
            symbol,
            ttl_minutes=cfg["cache_ttl_minutes"],
            force_refresh=refresh,
            allow_network=allow_network,
        )
        out[symbol] = loaded.series
        if loaded.network_failed:
            allow_network = False
    return out


def regime_by_date(histories: dict, cfg: dict, *, require_curve: bool = False) -> dict:
    """{date: regime} for every VIX close, using same-day VIX3M when present.

    ``require_curve=True`` drops dates with no VIX3M row, so every regime
    in the result was decided the way the live tracker decides it.
    """
    vix3m = dict(histories.get("VIX3M") or [])
    out = {}
    for day, vix in histories.get("VIX") or []:
        long_end = vix3m.get(day)
        if long_end is None and require_curve:
            continue
        ratio = vix / long_end if long_end else None
        out[day] = classify_regime(vix, ratio, cfg)
    return out


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[idx]


# ── Study 1: selling index puts by regime ────────────────────────

def _summarize(trades: list[dict], total: int) -> dict:
    returns = sorted(t["ret"] for t in trades)
    n = len(returns)
    if n == 0:
        return {"n": 0, "share": 0.0}
    return {
        "n": n,
        "share": n / total if total else 0.0,
        "win_rate": sum(1 for t in trades if t["win"]) / n,
        "avg_return": sum(returns) / n,
        "avg_premium": sum(t["premium"] for t in trades) / n,
        "p5_return": _percentile(returns, 0.05),
        "worst_return": returns[0],
    }


def run_put_study(
    cfg: dict | None = None,
    *,
    histories: dict | None = None,
    refresh: bool = False,
    hold_days: int = 20,
    delta: float = 0.25,
    require_curve: bool = True,
) -> dict:
    """Sell one S&P 500 put per day, hold to expiry, group by entry regime.

    Each trade: strike set so the put has ``delta`` (0.25 = about a 1-in-4
    chance of finishing in the money) at that day's VIX, premium from
    Black-Scholes, held ``hold_days`` trading days. Return is profit or
    loss as a share of the cash securing the put (the strike).

    ``require_curve`` (default) keeps only days that have a VIX3M close, so
    every regime is decided exactly as the live tracker decides it. Pass
    False to study the VIX level alone over a longer history.
    """
    cfg = load_config() if cfg is None else _normalize_config(cfg)
    if histories is None:
        histories = load_histories(("SPX", "VIX", "VIX3M"), cfg, refresh)

    spx = histories.get("SPX") or []
    vix = dict(histories.get("VIX") or [])
    regimes = regime_by_date(histories, cfg, require_curve=require_curve)
    if len(spx) <= hold_days + 1 or not regimes:
        missing = [s for s in ("SPX", "VIX", "VIX3M") if not histories.get(s)]
        return {"error": "not enough history to run the study"
                         + (f" (no data for {', '.join(missing)})" if missing else "")}

    years = hold_days / 252.0
    d1 = _N.inv_cdf(1.0 - delta)
    trades = []
    for i in range(1, len(spx) - hold_days):
        signal_day = spx[i - 1][0]                  # what the bot knew that morning
        entry_day, spot = spx[i]
        regime = regimes.get(signal_day)
        sigma = vix.get(entry_day)
        if regime is None or sigma is None:
            continue
        vol = sigma / 100.0 * math.sqrt(years)
        strike = spot * math.exp(-d1 * vol + 0.5 * vol * vol)
        premium = strike * _N.cdf(-(d1 - vol)) - spot * delta
        final = spx[i + hold_days][1]
        pnl = premium - max(0.0, strike - final)
        trades.append({
            "date": entry_day, "regime": regime,
            "ret": pnl / strike, "premium": premium / strike,
            "win": final >= strike,
        })
    if not trades:
        return {"error": "no overlapping SPX / VIX / VIX3M dates"}

    total = len(trades)
    blocked_set = set(cfg["csp_block_regimes"])
    by_regime = {
        r: _summarize([t for t in trades if t["regime"] == r], total)
        for r in REGIME_ORDER
    }
    open_trades = [t for t in trades if t["regime"] not in blocked_set]
    paused_trades = [t for t in trades if t["regime"] in blocked_set]

    worst = sorted(trades, key=lambda t: t["ret"])[: max(1, total // 20)]
    worst_paused = sum(1 for t in worst if t["regime"] in blocked_set)

    return {
        "start": trades[0]["date"].isoformat(),
        "end": trades[-1]["date"].isoformat(),
        "hold_days": hold_days,
        "delta": delta,
        "blocked_regimes": [r for r in REGIME_ORDER if r in blocked_set],
        "by_regime": by_regime,
        "all": _summarize(trades, total),
        "gate_open": _summarize(open_trades, total),
        "gate_paused": _summarize(paused_trades, total),
        "worst_5pct": {
            "n": len(worst),
            "paused": worst_paused,
            "paused_share": worst_paused / len(worst),
        },
    }


def _put_row(label: str, s: dict) -> str:
    if not s.get("n"):
        return f"  {label:<24}{0:>7,}{'':>8}  (no days)"
    return (f"  {label:<24}{s['n']:>7,}{s['share']:>8.1%}{s['win_rate']:>10.1%}"
            f"{s['avg_return']:>+11.2%}{s['avg_premium']:>10.2%}"
            f"{s['p5_return']:>+11.2%}{s['worst_return']:>+10.2%}")


def render_put_study(result: dict) -> str:
    lines = ["", "  " + "=" * 88,
             "  📈 CBOE STUDY — selling S&P 500 puts, by regime on the morning of the sale",
             "  " + "=" * 88]
    if result.get("error"):
        lines += ["", f"  ❌ {result['error']}",
                  "  The study downloads SPX, VIX and VIX3M history from cdn.cboe.com.", ""]
        return "\n".join(lines)

    lines += [
        "",
        f"  One {result['delta']:.2f}-delta put sold every trading day and held "
        f"{result['hold_days']} trading days (~4 weeks) to expiry.",
        f"  {result['start']} → {result['end']}  ·  {result['all']['n']:,} sales.  "
        "Returns are per sale, as a share of the cash",
        "  securing the put.",
        "",
        f"  {'Regime':<24}{'Sales':>7}{'Share':>8}{'Win rate':>10}{'Avg ret':>11}"
        f"{'Premium':>10}{'Worst 5%':>11}{'Worst':>10}",
        "  " + "-" * 88,
    ]
    for regime in REGIME_ORDER:
        tag = "  ← paused" if regime in result["blocked_regimes"] else ""
        lines.append(_put_row(regime, result["by_regime"][regime]) + tag)
    lines += [
        "  " + "-" * 88,
        _put_row("All days", result["all"]),
        _put_row("Gate open", result["gate_open"]),
        _put_row("Gate paused", result["gate_paused"]),
        "",
    ]
    w = result["worst_5pct"]
    lines += [
        f"  Of the worst 5% of sales ({w['n']:,}), {w['paused_share']:.0%} were opened on "
        f"days the gate pauses",
        f"  — days that make up {result['gate_paused'].get('share', 0.0):.0%} of the calendar.",
        "",
        "  How to read this: 'Avg ret' on the paused rows is what the gate gives up; "
        "'Worst 5%'",
        "  and 'Worst' on those rows are what it avoids. Win rate = put expired worthless.",
        "",
        "  Limits: flat-volatility pricing (no skew, rates or bid/ask) understates "
        "premium;",
        "  daily sales held 4 weeks overlap, so rows are not independent; the index is "
        "calmer",
        "  than the single stocks this bot trades. Use it for direction, not exact P&L.",
        "",
    ]
    return "\n".join(lines)


# ── Study 2: this bot's closed trades by regime ──────────────────

def _entry_date(opened_at: str) -> date | None:
    """Calendar day of the entry in New York, where the market lives."""
    try:
        stamp = datetime.fromisoformat(str(opened_at).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        return stamp.astimezone(ZoneInfo("America/New_York")).date()
    except Exception:
        return (stamp.astimezone(timezone.utc) - timedelta(hours=5)).date()


def _regime_before(day: date, regimes: dict, sorted_days: list[date]) -> str | None:
    """Regime at the last CBOE close strictly before ``day`` (max 7 days back)."""
    import bisect
    idx = bisect.bisect_left(sorted_days, day) - 1
    if idx < 0:
        return None
    prior = sorted_days[idx]
    if (day - prior).days > 7:
        return None
    return regimes[prior]


def _trade_pnl(trade: dict) -> float | None:
    for key in ("realized_pnl", "total_pnl", "pnl"):
        value = trade.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def trades_by_regime(
    cfg: dict | None = None,
    *,
    histories: dict | None = None,
    trades: list[dict] | None = None,
    refresh: bool = False,
) -> dict:
    """Group closed trades by the CBOE regime on the morning they were opened."""
    cfg = load_config() if cfg is None else _normalize_config(cfg)
    if trades is None:
        try:
            trades = json.loads(TRADE_HISTORY_PATH.read_text())
        except (OSError, ValueError):
            trades = []
    if not isinstance(trades, list) or not trades:
        return {"error": "no closed trades found in data/trade_history.json"}

    if histories is None:
        histories = load_histories(("VIX", "VIX3M"), cfg, refresh)
    regimes = regime_by_date(histories, cfg)
    if not regimes:
        return {"error": "no CBOE history available to classify trades"}
    days = sorted(regimes)

    buckets: dict[str, list[dict]] = {r: [] for r in REGIME_ORDER}
    unclassified = 0
    for trade in trades:
        if not isinstance(trade, dict):
            unclassified += 1
            continue
        pnl = _trade_pnl(trade)
        entry = _entry_date(trade.get("opened_at", ""))
        regime = _regime_before(entry, regimes, days) if entry else None
        if pnl is None or regime is None:
            unclassified += 1
            continue
        pct = trade.get("pnl_pct")
        buckets[regime].append({
            "pnl": pnl,
            "pct": float(pct) if isinstance(pct, (int, float)) else None,
        })

    def summarize(rows: list[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        pcts = [r["pct"] for r in rows if r["pct"] is not None]
        return {
            "n": n,
            "win_rate": sum(1 for r in rows if r["pnl"] > 0) / n,
            "avg_pnl_pct": (sum(pcts) / len(pcts)) if pcts else None,
            "total_pnl": sum(r["pnl"] for r in rows),
        }

    classified = [r for rows in buckets.values() for r in rows]
    if not classified:
        return {"error": "none of the closed trades carry an opening date and a "
                         "P&L the study can use"}
    blocked = set(cfg["csp_block_regimes"])
    return {
        "by_regime": {r: summarize(buckets[r]) for r in REGIME_ORDER},
        "all": summarize(classified),
        "blocked_regimes": [r for r in REGIME_ORDER if r in blocked],
        "unclassified": unclassified,
    }


def _trade_row(label: str, s: dict) -> str:
    if not s.get("n"):
        return f"  {label:<14}{0:>8,}"
    avg = f"{s['avg_pnl_pct']:+.2%}" if s.get("avg_pnl_pct") is not None else "n/a"
    return (f"  {label:<14}{s['n']:>8,}{s['win_rate']:>11.1%}{avg:>12}"
            f"{s['total_pnl']:>+14,.2f}")


def render_trades_by_regime(result: dict) -> str:
    lines = ["", "  " + "=" * 62,
             "  📈 YOUR CLOSED TRADES — by CBOE regime when each was opened",
             "  " + "=" * 62]
    if result.get("error"):
        lines += ["", f"  ❌ {result['error']}", ""]
        return "\n".join(lines)
    lines += [
        "",
        f"  {'Regime':<14}{'Trades':>8}{'Win rate':>11}{'Avg P/L':>12}{'Total P/L $':>14}",
        "  " + "-" * 59,
    ]
    for regime in REGIME_ORDER:
        tag = "  ← puts paused" if regime in result["blocked_regimes"] else ""
        lines.append(_trade_row(regime, result["by_regime"][regime]) + tag)
    lines += ["  " + "-" * 59, _trade_row("All", result["all"]), ""]
    if result.get("unclassified"):
        lines.append(f"  {result['unclassified']:,} record(s) skipped (no opening date, "
                     "no P&L, or no CBOE close within a week before).")
    lines += [
        "  Regime = CBOE reading at the last close before the trade was opened.",
        "  All trade types are included (stocks and wheel cycles); the gate itself",
        "  only pauses new put sales.",
        "",
    ]
    return "\n".join(lines)

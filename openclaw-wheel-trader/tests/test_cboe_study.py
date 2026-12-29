"""CBOE regime studies: index put selling by regime, and closed trades by regime.

All inputs are synthetic and built in the test; nothing touches the network
(conftest.py disables the downloader) or the live trade history.
"""

import math
from datetime import date, timedelta
from statistics import NormalDist

import pytest

from lib import cboe_study as cs
from lib import cboe_tracker as ct


def weekdays_from(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


@pytest.fixture
def cfg():
    return ct._normalize_config({})


# ── Put study ────────────────────────────────────────────────────

@pytest.fixture
def market():
    """120 trading days: flat and calm, then one inverted close followed by
    a 20% slide, then flat again.

        days 0-59    SPX 100, VIX 15, VIX3M 17        → NORMAL
        day  60      SPX 100, VIX 26, VIX3M 24        → STRESSED (inverted)
        days 61-80   SPX slides 1 point a day to 80, still inverted
        days 81-119  SPX 80,  VIX 18, VIX3M 20        → NORMAL
    """
    days = weekdays_from(date(2024, 1, 2), 120)
    spx, vix, vix3m = [], [], []
    for i, d in enumerate(days):
        if i < 60:
            s, v, v3 = 100.0, 15.0, 17.0
        elif i <= 80:
            s, v, v3 = 100.0 - (i - 60), 26.0, 24.0
        else:
            s, v, v3 = 80.0, 18.0, 20.0
        spx.append((d, s)); vix.append((d, v)); vix3m.append((d, v3))
    return {"days": days, "SPX": spx, "VIX": vix, "VIX3M": vix3m}


class TestPutStudy:
    def test_calm_trade_matches_black_scholes(self, market, cfg):
        res = cs.run_put_study(cfg, histories=market)
        # A put sold on a flat tape expires worthless: the return is the premium.
        n = NormalDist()
        vol = 0.15 * math.sqrt(20 / 252)
        d1 = n.inv_cdf(0.75)
        strike = 100 * math.exp(-d1 * vol + 0.5 * vol * vol)
        premium = (strike * n.cdf(-(d1 - vol)) - 100 * 0.25) / strike
        normal = res["by_regime"]["NORMAL"]
        assert premium == pytest.approx(0.00662, abs=1e-4)
        assert normal["worst_return"] < 0 < premium      # some NORMAL sales met the slide
        calm_only = cs.run_put_study(cfg, histories={
            k: (v[:60] if k != "days" else v) for k, v in market.items()})
        assert calm_only["all"]["avg_return"] == pytest.approx(premium, rel=1e-9)
        assert calm_only["all"]["win_rate"] == 1.0

    def test_regime_is_taken_from_the_previous_close(self, market, cfg):
        res = cs.run_put_study(cfg, histories=market)
        # Signal days 60..80 are inverted (21 closes) → the sales made on the
        # NEXT mornings, days 61..81, are the STRESSED ones.
        assert res["by_regime"]["STRESSED"]["n"] == 21
        # The sale on day 60 itself was made on day 59's calm reading.
        assert res["by_regime"]["NORMAL"]["n"] == res["all"]["n"] - 21
        assert res["all"]["n"] == 120 - 20 - 1

    def test_gate_separates_the_damage(self, market, cfg):
        res = cs.run_put_study(cfg, histories=market)
        assert res["blocked_regimes"] == ["STRESSED", "PANIC"]
        assert res["gate_paused"]["n"] == 21
        assert res["gate_open"]["n"] + res["gate_paused"]["n"] == res["all"]["n"]
        # Selling into the slide loses; staying out is what the gate buys.
        assert res["gate_paused"]["avg_return"] < 0
        assert res["gate_paused"]["avg_premium"] > res["gate_open"]["avg_premium"]
        assert res["gate_paused"]["worst_return"] < -0.05
        w = res["worst_5pct"]
        assert w["n"] == max(1, res["all"]["n"] // 20)
        assert 0.0 <= w["paused_share"] <= 1.0

    def test_blocked_regimes_follow_config(self, market):
        res = cs.run_put_study({"csp_block_regimes": []}, histories=market)
        assert res["blocked_regimes"] == [] and res["gate_paused"]["n"] == 0
        assert res["gate_open"]["n"] == res["all"]["n"]

    def test_days_without_vix3m_are_excluded_by_default(self, market, cfg):
        h = dict(market)
        h["VIX3M"] = market["VIX3M"][40:]                 # curve data starts later
        res = cs.run_put_study(cfg, histories=h)
        # First usable signal is day 40 → first sale on day 41.
        assert res["start"] == market["days"][41].isoformat()
        level_only = cs.run_put_study(cfg, histories=h, require_curve=False)
        assert level_only["start"] == market["days"][1].isoformat()

    def test_level_only_uses_the_fallback(self, market, cfg):
        h = {"SPX": market["SPX"], "VIX": market["VIX"], "VIX3M": []}
        res = cs.run_put_study(cfg, histories=h, require_curve=False)
        # VIX 26 with no curve is below stressed_vix (28): ELEVATED, not paused.
        assert res["by_regime"]["STRESSED"]["n"] == 0
        assert res["by_regime"]["ELEVATED"]["n"] == 21

    @pytest.mark.parametrize("missing", ["SPX", "VIX", "VIX3M"])
    def test_missing_input_is_an_error_not_a_crash(self, market, cfg, missing):
        h = dict(market); h[missing] = []
        res = cs.run_put_study(cfg, histories=h)
        assert "error" in res
        assert "❌" in cs.render_put_study(res)

    def test_render(self, market, cfg):
        text = cs.render_put_study(cs.run_put_study(cfg, histories=market))
        assert "STRESSED" in text and "← paused" in text
        assert "Gate open" in text and "Gate paused" in text
        assert f"{market['days'][1].isoformat()} → " in text

    def test_downloads_through_the_tracker_cache(self, monkeypatch, tmp_path, market, cfg):
        monkeypatch.setattr(ct, "CACHE_DIR", tmp_path)

        def ohlc(rows):
            return "DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(
                f"{d:%m/%d/%Y},{v},{v},{v},{v}\n" for d, v in rows)
        calls = []

        def fetch(url):
            symbol = url.rsplit("/", 1)[-1].replace("_History.csv", "")
            calls.append(symbol)
            return ohlc(market[symbol])
        monkeypatch.setattr(ct, "_http_get", fetch)
        res = cs.run_put_study(cfg)
        assert calls == ["SPX", "VIX", "VIX3M"] and "error" not in res
        assert res["by_regime"]["STRESSED"]["n"] == 21


# ── Closed trades by regime ──────────────────────────────────────

@pytest.fixture
def week():
    """Mon 14 Dec – Tue 22 Dec 2026, one regime per close."""
    closes = {
        date(2026, 12, 14): (16.0, 18.0),    # NORMAL
        date(2026, 12, 15): (12.0, 15.0),    # CALM
        date(2026, 12, 16): (23.0, 25.0),    # ELEVATED
        date(2026, 12, 17): (25.0, 24.0),    # STRESSED
        date(2026, 12, 18): (40.0, 33.0),    # PANIC   (Friday)
        date(2026, 12, 21): (16.0, 18.0),    # NORMAL  (Monday)
        date(2026, 12, 22): (16.0, 18.0),    # NORMAL
    }
    return {"VIX": [(d, v) for d, (v, _) in closes.items()],
            "VIX3M": [(d, v3) for d, (_, v3) in closes.items()]}


def stock_trade(opened_at, pnl, pct=None):
    t = {"ticker": "NIO", "type": "stock", "side": "sell", "realized_pnl": pnl,
         "opened_at": opened_at, "completed_at": "2026-12-23T20:00:00+00:00"}
    if pct is not None:
        t["pnl_pct"] = pct
    return t


class TestTradesByRegime:
    def test_regime_is_the_close_before_the_entry_day(self, week, cfg):
        trades = [
            stock_trade("2026-12-15T15:00:00+00:00", 10.0, 0.02),   # Tue ← Mon NORMAL
            stock_trade("2026-12-16T15:00:00+00:00", -5.0, -0.01),  # Wed ← Tue CALM
            stock_trade("2026-12-17T15:00:00+00:00", 7.0, 0.015),   # Thu ← Wed ELEVATED
            stock_trade("2026-12-18T15:00:00+00:00", -20.0, -0.04), # Fri ← Thu STRESSED
            stock_trade("2026-12-21T15:00:00+00:00", -30.0, -0.06), # Mon ← Fri PANIC
            stock_trade("2026-12-22T15:00:00+00:00", 4.0, 0.01),    # Tue ← Mon NORMAL
        ]
        res = cs.trades_by_regime(cfg, histories=week, trades=trades)
        by = res["by_regime"]
        assert [by[r]["n"] for r in cs.REGIME_ORDER] == [1, 2, 1, 1, 1]
        assert by["NORMAL"]["win_rate"] == 1.0 and by["NORMAL"]["total_pnl"] == 14.0
        assert by["NORMAL"]["avg_pnl_pct"] == pytest.approx(0.015)
        assert by["PANIC"]["total_pnl"] == -30.0 and by["PANIC"]["win_rate"] == 0.0
        assert res["all"]["n"] == 6 and res["all"]["total_pnl"] == pytest.approx(-34.0)
        assert res["blocked_regimes"] == ["STRESSED", "PANIC"]
        assert res["unclassified"] == 0

    def test_entry_day_is_the_new_york_calendar_day(self, week, cfg):
        # 02:30 UTC on the 17th is 9:30pm on the 16th in New York, so the
        # newest close the bot could have had is the 15th (CALM) — not the 16th.
        res = cs.trades_by_regime(
            cfg, histories=week, trades=[stock_trade("2026-12-17T02:30:00+00:00", 1.0)])
        assert res["by_regime"]["CALM"]["n"] == 1
        assert res["by_regime"]["ELEVATED"]["n"] == 0

    def test_naive_timestamp_is_read_as_utc(self, week, cfg):
        res = cs.trades_by_regime(
            cfg, histories=week, trades=[stock_trade("2026-12-16T15:00:00", 1.0)])
        assert res["by_regime"]["CALM"]["n"] == 1

    def test_unusable_records_are_counted_not_guessed(self, week, cfg):
        trades = [
            stock_trade("2026-12-16T15:00:00+00:00", 3.0),
            {"ticker": "F", "type": "wheel_cycle", "total_pnl": 42.0,
             "completed_at": "2026-12-20T20:00:00+00:00"},          # no opening date
            stock_trade("2020-01-10T15:00:00+00:00", 5.0),          # before the history
            stock_trade("not-a-date", 5.0),
            {"ticker": "X", "opened_at": "2026-12-16T15:00:00+00:00"},  # no P&L
            "garbage",
        ]
        res = cs.trades_by_regime(cfg, histories=week, trades=trades)
        assert res["all"]["n"] == 1 and res["unclassified"] == 5
        assert res["by_regime"]["CALM"]["avg_pnl_pct"] is None      # no pnl_pct on record
        assert "5 record(s) skipped" in cs.render_trades_by_regime(res)

    def test_wheel_cycle_with_an_opening_date_counts(self, week, cfg):
        trade = {"ticker": "F", "type": "wheel_cycle", "total_pnl": 42.0,
                 "opened_at": "2026-12-15T15:00:00+00:00"}
        res = cs.trades_by_regime(cfg, histories=week, trades=[trade])
        assert res["by_regime"]["NORMAL"]["total_pnl"] == 42.0

    @pytest.mark.parametrize("trades,histories", [
        ([], "week"),
        ([{"realized_pnl": 1.0}], "week"),
        ([stock_trade("2026-12-16T15:00:00+00:00", 1.0)], "empty"),
    ])
    def test_nothing_to_report_is_an_error_not_a_crash(self, week, cfg, trades, histories):
        h = week if histories == "week" else {"VIX": [], "VIX3M": []}
        res = cs.trades_by_regime(cfg, histories=h, trades=trades)
        assert "error" in res and "❌" in cs.render_trades_by_regime(res)

    def test_reads_the_trade_history_file(self, monkeypatch, tmp_path, week, cfg):
        import json
        path = tmp_path / "trade_history.json"
        path.write_text(json.dumps([stock_trade("2026-12-16T15:00:00+00:00", 9.0, 0.03)]))
        monkeypatch.setattr(cs, "TRADE_HISTORY_PATH", path)
        res = cs.trades_by_regime(cfg, histories=week)
        assert res["by_regime"]["CALM"]["total_pnl"] == 9.0
        text = cs.render_trades_by_regime(res)
        assert "CALM" in text and "← puts paused" in text

    def test_missing_or_corrupt_file(self, monkeypatch, tmp_path, week, cfg):
        monkeypatch.setattr(cs, "TRADE_HISTORY_PATH", tmp_path / "nope.json")
        assert "error" in cs.trades_by_regime(cfg, histories=week)
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        monkeypatch.setattr(cs, "TRADE_HISTORY_PATH", bad)
        assert "error" in cs.trades_by_regime(cfg, histories=week)

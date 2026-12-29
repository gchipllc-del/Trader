"""CBOE volatility tracker: parsing, regime logic, caching, and the CSP gate.

No test here touches the network — conftest.py replaces the downloader with
one that raises, and each test that needs data supplies its own.
"""

import json
from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest

from lib import cboe_tracker as ct

TODAY = date(2026, 12, 29)      # Tuesday
AS_OF = date(2026, 12, 28)      # Monday — the latest close on file


# ── Helpers ──────────────────────────────────────────────────────

def weekdays_ending(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def series(values, end: date = AS_OF):
    return list(zip(weekdays_ending(end, len(values)), values))


def flat(value: float, n: int = 300, end: date = AS_OF):
    return series([value] * n, end)


def ohlc_csv(rows) -> str:
    """CBOE layout for VIX / VIX9D / VIX3M. Open/high/low are offset from
    the close so a parser reading the wrong column fails the test."""
    lines = ["DATE,OPEN,HIGH,LOW,CLOSE"]
    for d, close in rows:
        lines.append(f"{d:%m/%d/%Y},{close + 1:.6f},{close + 2:.6f},"
                     f"{close - 1:.6f},{close:.6f}")
    return "\n".join(lines) + "\n"


def close_csv(name: str, rows) -> str:
    """CBOE layout for VVIX / SKEW."""
    return "\n".join([f"DATE,{name}"] + [f"{d:%m/%d/%Y},{v:.6f}" for d, v in rows]) + "\n"


def histories(vix=16.0, vix3m=18.0, vix9d=15.0, vvix=90.0, skew=140.0, vix_tail=None):
    vix_series = flat(vix)
    if vix_tail:
        vix_series = vix_series[: -len(vix_tail)] + series(vix_tail)
    return {
        "VIX": vix_series,
        "VIX3M": flat(vix3m) if vix3m else [],
        "VIX9D": flat(vix9d) if vix9d else [],
        "VVIX": flat(vvix) if vvix else [],
        "SKEW": flat(skew) if skew else [],
    }


def serve(feeds: dict, calls: list | None = None):
    """Fake downloader: {symbol: csv_text | Exception} keyed by URL."""
    def _fetch(url):
        symbol = url.rsplit("/", 1)[-1].replace("_History.csv", "")
        if calls is not None:
            calls.append(symbol)
        payload = feeds.get(symbol, OSError(f"no feed for {symbol}"))
        if isinstance(payload, Exception):
            raise payload
        return payload
    return _fetch


def feeds_for(h: dict) -> dict:
    return {
        "VIX": ohlc_csv(h["VIX"]),
        "VIX9D": ohlc_csv(h["VIX9D"]),
        "VIX3M": ohlc_csv(h["VIX3M"]),
        "VVIX": close_csv("VVIX", h["VVIX"]),
        "SKEW": close_csv("SKEW", h["SKEW"]),
    }


@pytest.fixture
def cfg():
    return ct._normalize_config({})


@pytest.fixture
def live(monkeypatch, tmp_path):
    """Point the tracker at a private cache and pretend today is TODAY."""
    monkeypatch.setattr(ct, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(ct, "STATE_PATH", tmp_path / "tracker_state.json")
    real_build = ct.build_snapshot
    monkeypatch.setattr(
        ct, "build_snapshot",
        lambda h, c=None, **kw: real_build(h, c, **{**kw, "today": TODAY}),
    )
    ct.reset_memo()
    return tmp_path


# ── Parsing ──────────────────────────────────────────────────────

class TestParse:
    def test_ohlc_file_uses_close_column(self):
        text = ("DATE,OPEN,HIGH,LOW,CLOSE\n"
                "01/02/1990,17.240000,17.240000,17.240000,17.240000\n"
                "12/28/2026,15.100000,16.900000,14.800000,16.420000\n")
        assert ct.parse_history_csv(text) == [
            (date(1990, 1, 2), 17.24), (date(2026, 12, 28), 16.42)]

    def test_close_only_file_uses_second_column(self):
        text = "DATE,VVIX\n01/03/2007,87.630000\n12/28/2026,92.500000\n"
        assert ct.parse_history_csv(text)[-1] == (date(2026, 12, 28), 92.5)

    def test_headerless_file_falls_back_to_last_column(self):
        assert ct.parse_history_csv("12/28/2026,15.1,16.9,14.8,16.42\n") == [
            (date(2026, 12, 28), 16.42)]

    def test_iso_dates_accepted(self):
        assert ct.parse_history_csv("DATE,CLOSE\n2026-12-28,16.42\n") == [
            (date(2026, 12, 28), 16.42)]

    def test_junk_is_skipped_not_raised(self):
        text = ("Cboe Volatility Index History\n"      # preamble
                "\n"
                "DATE,OPEN,HIGH,LOW,CLOSE\n"
                "12/23/2026,1,1,1,14.00\n"
                "13/45/2026,1,1,1,99.00\n"             # impossible date
                "12/24/2026,1,1,1,\n"                  # empty close
                "12/24/2026,1,1,1,n/a\n"               # non-numeric close
                "12/24/2026,1,1,1,-3\n"                # negative close
                "12/28/2026,1,1,1,16.42\n"
                "12/28/2026\n")                        # truncated last line
        assert ct.parse_history_csv(text) == [
            (date(2026, 12, 23), 14.0), (date(2026, 12, 28), 16.42)]

    def test_sorted_and_deduplicated(self):
        text = "DATE,CLOSE\n12/28/2026,16\n12/24/2026,14\n12/28/2026,17\n"
        assert ct.parse_history_csv(text) == [
            (date(2026, 12, 24), 14.0), (date(2026, 12, 28), 17.0)]

    @pytest.mark.parametrize("text", [
        "", "<html><body>403 Forbidden</body></html>", '{"error": "not found"}'])
    def test_non_csv_yields_nothing(self, text):
        assert ct.parse_history_csv(text) == []


# ── Regime classification ────────────────────────────────────────

class TestClassify:
    @pytest.mark.parametrize("vix,ratio,expected", [
        (12.99, 0.85, "CALM"),
        (13.00, 0.85, "NORMAL"),
        (19.99, 0.90, "NORMAL"),
        (20.00, 0.90, "ELEVATED"),
        (27.99, 0.95, "ELEVATED"),
        (28.00, 0.95, "ELEVATED"),       # high level, normal curve: not stressed
        (34.99, 0.95, "ELEVATED"),
        (18.00, 1.00, "STRESSED"),       # inverted curve, modest level
        (18.00, 0.999, "NORMAL"),
        (34.99, 1.05, "STRESSED"),
        (35.00, 0.95, "PANIC"),          # level alone
        (22.00, 1.10, "PANIC"),          # deep inversion alone
        (16.00, None, "NORMAL"),         # no VIX3M → level only
        (27.99, None, "ELEVATED"),
        (28.00, None, "STRESSED"),       # no VIX3M → stressed_vix fallback
        (None, 0.90, "UNKNOWN"),
    ])
    def test_boundaries(self, cfg, vix, ratio, expected):
        assert ct.classify_regime(vix, ratio, cfg) == expected


# ── Snapshot ─────────────────────────────────────────────────────

class TestBuildSnapshot:
    def test_normal_market(self, cfg):
        snap = ct.build_snapshot(histories(), cfg, today=TODAY)
        assert snap.regime == "NORMAL"
        assert snap.as_of == "2026-12-28"
        assert snap.data_age_days == 1 and not snap.stale
        assert snap.vix == 16.0 and snap.vix3m == 18.0
        assert snap.vix_vix3m == pytest.approx(16 / 18, abs=1e-4)
        assert snap.vix9d_vix == pytest.approx(15 / 16, abs=1e-4)
        assert snap.term_structure == "contango"
        assert snap.csp_allowed is True
        assert snap.flags == []

    def test_inverted_curve_is_stressed_and_blocks_puts(self, cfg):
        snap = ct.build_snapshot(histories(vix=19.0, vix3m=18.5), cfg, today=TODAY)
        assert snap.regime == "STRESSED"
        assert snap.term_structure == "backwardation"
        assert snap.csp_allowed is False
        assert "inverted" in snap.note

    def test_high_vix_with_normal_curve_stays_open(self, cfg):
        """The recovery after a spike: rich premium, curve back to normal."""
        snap = ct.build_snapshot(histories(vix=29.0, vix3m=30.0), cfg, today=TODAY)
        assert snap.regime == "ELEVATED" and snap.term_structure == "flat"
        assert snap.csp_allowed is True

    def test_high_vix_without_curve_falls_back_to_level(self, cfg):
        snap = ct.build_snapshot(histories(vix=29.0, vix3m=None), cfg, today=TODAY)
        assert snap.regime == "STRESSED" and snap.csp_allowed is False
        assert "29.0" in snap.note and "no VIX3M" in snap.note

    def test_panic(self, cfg):
        snap = ct.build_snapshot(histories(vix=41.0, vix3m=35.0), cfg, today=TODAY)
        assert snap.regime == "PANIC" and snap.csp_allowed is False

    def test_elevated_with_normal_curve_stays_open(self, cfg):
        snap = ct.build_snapshot(histories(vix=23.0, vix3m=25.0), cfg, today=TODAY)
        assert snap.regime == "ELEVATED" and snap.csp_allowed is True

    def test_change_and_percentile(self, cfg):
        tail = [14.0, 14.5, 15.0, 15.5, 16.0, 20.0]
        snap = ct.build_snapshot(
            histories(vix=12.0, vix3m=30.0, vix_tail=tail), cfg, today=TODAY)
        assert snap.vix == 20.0
        assert snap.vix_change_1d == 4.0
        assert snap.vix_change_1d_pct == pytest.approx(0.25)
        assert snap.vix_change_5d_pct == pytest.approx(20 / 14 - 1, abs=1e-4)
        # Highest close of the trailing year: every other one is below it.
        assert snap.vix_pct_1y == pytest.approx(251 / 252, abs=1e-4)
        assert "vix_spike" in snap.flags

    def test_informational_flags_do_not_block(self, cfg):
        snap = ct.build_snapshot(
            histories(vix=16.0, vix3m=18.0, vix9d=17.0, vvix=125.0, skew=155.0),
            cfg, today=TODAY)
        assert {"short_end_inverted", "vvix_high", "skew_high"} <= set(snap.flags)
        assert snap.regime == "NORMAL" and snap.csp_allowed is True

    def test_stale_data_is_unknown_and_never_blocks(self, cfg):
        h = histories(vix=40.0, vix3m=30.0)          # would be PANIC if fresh
        snap = ct.build_snapshot(h, cfg, today=AS_OF + timedelta(days=6))
        assert snap.regime == "UNKNOWN" and snap.stale
        assert "data_stale" in snap.flags
        assert snap.csp_allowed is True

    def test_long_weekend_is_not_stale(self, cfg):
        friday = date(2026, 12, 24)                  # Thu close, market shut Fri
        h = {"VIX": flat(16.0, end=friday), "VIX3M": flat(18.0, end=friday)}
        snap = ct.build_snapshot(h, cfg, today=friday + timedelta(days=5))
        assert snap.regime == "NORMAL" and not snap.stale

    def test_no_vix_is_unknown(self, cfg):
        snap = ct.build_snapshot({"VIX": [], "VIX3M": flat(18.0)}, cfg, today=TODAY)
        assert snap.regime == "UNKNOWN" and snap.csp_allowed is True
        assert "no_vix_data" in snap.flags

    def test_missing_vix3m_classifies_on_level_only(self, cfg):
        snap = ct.build_snapshot(histories(vix=24.0, vix3m=None), cfg, today=TODAY)
        assert snap.vix_vix3m is None and snap.term_structure == "unknown"
        assert snap.regime == "ELEVATED"

    def test_other_index_from_a_different_day_is_not_mixed_in(self, cfg):
        h = histories(vix=19.0)
        # VIX3M file lags one day: its newest row is Thursday, VIX's is Monday.
        h["VIX3M"] = flat(15.0, end=date(2026, 12, 24))
        snap = ct.build_snapshot(h, cfg, today=TODAY)
        assert snap.vix3m is None and snap.vix_vix3m is None
        assert snap.regime == "NORMAL"               # not STRESSED off a mixed ratio
        assert "vix3m_missing_for_date" in snap.flags

    def test_custom_thresholds(self):
        h = histories(vix=23.0, vix3m=25.0)                   # ratio 0.92
        assert ct.build_snapshot(h, {}, today=TODAY).regime == "ELEVATED"
        snap = ct.build_snapshot(h, {"backwardation_ratio": 0.9}, today=TODAY)
        assert snap.regime == "STRESSED" and snap.csp_allowed is False
        # Blocking nothing leaves the regime visible but the gate open.
        snap = ct.build_snapshot(
            h, {"backwardation_ratio": 0.9, "csp_block_regimes": []}, today=TODAY)
        assert snap.regime == "STRESSED" and snap.csp_allowed is True

    def test_to_dict_is_json_serializable(self, cfg):
        snap = ct.build_snapshot(histories(), cfg, today=TODAY)
        assert json.loads(json.dumps(snap.to_dict()))["regime"] == "NORMAL"


# ── Config ───────────────────────────────────────────────────────

class TestConfig:
    def test_repo_config_loads(self):
        cfg = ct.load_config()
        assert cfg["enabled"] is True
        assert cfg["mode"] in ("enforce", "shadow")
        assert cfg["csp_block_regimes"] == ["STRESSED", "PANIC"]
        assert cfg["calm_vix"] < cfg["elevated_vix"] < cfg["stressed_vix"] < cfg["panic_vix"]
        assert cfg["backwardation_ratio"] < cfg["panic_ratio"]

    def test_bad_values_fall_back_to_safe_defaults(self):
        cfg = ct._normalize_config({
            "mode": "YOLO", "stressed_vix": "not-a-number",
            "csp_block_regimes": ["stressed", "UNKNOWN", "bogus"],
        })
        assert cfg["mode"] == "shadow"               # unknown mode must not enforce
        assert cfg["stressed_vix"] == ct.DEFAULTS["stressed_vix"]
        assert cfg["csp_block_regimes"] == ["STRESSED"]   # UNKNOWN can never block

    def test_missing_section_uses_defaults(self, monkeypatch, tmp_path):
        path = tmp_path / "wheel_strategy.yaml"
        path.write_text("csp:\n  delta_min: -0.4\n")
        monkeypatch.setattr(ct, "CONFIG_PATH", path)
        assert ct.load_config()["stressed_vix"] == ct.DEFAULTS["stressed_vix"]


# ── Download + cache ─────────────────────────────────────────────

class TestLoadHistory:
    def test_downloads_then_serves_from_cache(self, live):
        calls = []
        fetch = serve({"VIX": ohlc_csv(flat(16.0))}, calls)
        first = ct.load_history("VIX", fetch=fetch)
        second = ct.load_history("VIX", fetch=fetch)
        assert first.source == "network" and second.source == "cache"
        assert calls == ["VIX"]
        assert second.series[-1] == (AS_OF, 16.0)

    def test_expired_cache_refetches(self, live):
        calls = []
        fetch = serve({"VIX": ohlc_csv(flat(16.0))}, calls)
        ct.load_history("VIX", fetch=fetch)
        assert ct.load_history("VIX", ttl_minutes=0, fetch=fetch).source == "network"
        assert calls == ["VIX", "VIX"]

    def test_bad_download_keeps_good_cache(self, live):
        ct.load_history("VIX", fetch=serve({"VIX": ohlc_csv(flat(16.0))}))
        before = (live / "VIX_History.csv").read_text()
        got = ct.load_history(
            "VIX", ttl_minutes=0, fetch=serve({"VIX": "<html>Access denied</html>"}))
        assert got.source == "stale_cache" and got.network_failed
        assert got.series[-1] == (AS_OF, 16.0)
        assert (live / "VIX_History.csv").read_text() == before

    def test_network_error_falls_back_to_stale_cache(self, live):
        ct.load_history("VIX", fetch=serve({"VIX": ohlc_csv(flat(16.0))}))
        got = ct.load_history("VIX", ttl_minutes=0, fetch=serve({}))
        assert got.source == "stale_cache" and got.network_failed

    def test_nothing_available(self, live):
        got = ct.load_history("VIX", fetch=serve({}))
        assert got.series == [] and got.source == "missing" and got.network_failed

    def test_allow_network_false_never_fetches(self, live):
        calls = []
        got = ct.load_history("VIX", allow_network=False, fetch=serve({}, calls))
        assert calls == [] and got.source == "missing" and not got.network_failed

    def test_symbol_is_validated(self, live):
        with pytest.raises(ValueError):
            ct.load_history("../../etc/passwd", fetch=serve({}))


# ── Live snapshot ────────────────────────────────────────────────

class TestGetSnapshot:
    def test_end_to_end(self, live, monkeypatch):
        monkeypatch.setattr(ct, "_http_get", serve(feeds_for(histories())))
        snap = ct.get_snapshot({})
        assert snap.regime == "NORMAL" and snap.vvix == 90.0 and snap.skew == 140.0
        assert set(snap.sources.values()) == {"network"}

    def test_network_down_is_unknown_not_an_exception(self, live):
        snap = ct.get_snapshot({})          # conftest's downloader raises
        assert snap.regime == "UNKNOWN" and snap.csp_allowed is True

    def test_one_failure_stops_further_download_attempts(self, live, monkeypatch):
        calls = []
        monkeypatch.setattr(ct, "_http_get", serve({}, calls))
        ct.get_snapshot({})
        assert calls == ["VIX"]             # not one timeout per file

    def test_memoized_within_a_process(self, live, monkeypatch):
        calls = []
        monkeypatch.setattr(ct, "_http_get", serve(feeds_for(histories()), calls))
        assert ct.get_snapshot({}) is ct.get_snapshot({})
        assert len(calls) == len(ct.SYMBOLS)

    def test_optional_index_missing_still_classifies(self, live, monkeypatch):
        feeds = feeds_for(histories(vix=23.0, vix3m=25.0))
        feeds["SKEW"] = "<html>not found</html>"
        monkeypatch.setattr(ct, "_http_get", serve(feeds))
        snap = ct.get_snapshot({})
        assert snap.regime == "ELEVATED" and snap.skew is None
        assert snap.sources["SKEW"] == "missing"

    def test_internal_error_is_contained(self, live, monkeypatch):
        monkeypatch.setattr(ct, "build_snapshot",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        snap = ct.get_snapshot({})
        assert snap.regime == "UNKNOWN" and "snapshot_error" in snap.flags

    def test_regime_change_alerts_once(self, live, monkeypatch):
        alerts = []
        monkeypatch.setattr("lib.monitor.send_alert", alerts.append)

        monkeypatch.setattr(ct, "_http_get", serve(feeds_for(histories())))
        ct.get_snapshot({})                                   # first reading
        assert alerts == []
        assert json.loads(ct.STATE_PATH.read_text())["regime"] == "NORMAL"

        monkeypatch.setattr(
            ct, "_http_get", serve(feeds_for(histories(vix=19.0, vix3m=18.5))))
        ct.get_snapshot({}, force_refresh=True)               # NORMAL → STRESSED
        ct.get_snapshot({}, force_refresh=True)               # still STRESSED
        assert len(alerts) == 1
        assert "NORMAL → STRESSED" in alerts[0] and "PAUSED" in alerts[0]

    def test_outage_does_not_overwrite_the_last_regime(self, live, monkeypatch):
        monkeypatch.setattr(ct, "_http_get", serve(feeds_for(histories())))
        ct.get_snapshot({})
        for f in live.glob("*_History.csv"):
            f.unlink()
        monkeypatch.setattr(ct, "_http_get", serve({}))
        assert ct.get_snapshot({}, force_refresh=True).regime == "UNKNOWN"
        assert json.loads(ct.STATE_PATH.read_text())["regime"] == "NORMAL"

    def test_alert_can_be_switched_off(self, live, monkeypatch):
        alerts = []
        monkeypatch.setattr("lib.monitor.send_alert", alerts.append)
        monkeypatch.setattr(ct, "_http_get", serve(feeds_for(histories())))
        ct.get_snapshot({"alert_on_regime_change": False})
        monkeypatch.setattr(
            ct, "_http_get", serve(feeds_for(histories(vix=41.0, vix3m=35.0))))
        ct.get_snapshot({"alert_on_regime_change": False}, force_refresh=True)
        assert alerts == []


# ── CSP gate ─────────────────────────────────────────────────────

class TestGate:
    def _snap(self, regime, cfg):
        vix, vix3m = {"NORMAL": (16, 18), "ELEVATED": (23, 25), "CALM": (11, 14),
                      "STRESSED": (19, 18.5), "PANIC": (41, 35)}[regime]
        return ct.build_snapshot(histories(vix=vix, vix3m=vix3m), cfg, today=TODAY)

    @pytest.mark.parametrize("regime,allowed", [
        ("CALM", True), ("NORMAL", True), ("ELEVATED", True),
        ("STRESSED", False), ("PANIC", False)])
    def test_enforce(self, regime, allowed):
        cfg = {"mode": "enforce"}
        gate = ct.csp_entry_gate(self._snap(regime, cfg), cfg)
        assert gate.allow is allowed and gate.would_block is (not allowed)
        assert gate.regime == regime

    def test_shadow_never_blocks_but_reports(self):
        cfg = {"mode": "shadow"}
        gate = ct.csp_entry_gate(self._snap("PANIC", cfg), cfg)
        assert gate.allow is True and gate.would_block is True

    def test_disabled_never_blocks_or_fetches(self, monkeypatch):
        monkeypatch.setattr(ct, "get_snapshot",
                            lambda *a, **k: pytest.fail("must not fetch when disabled"))
        gate = ct.csp_entry_gate(None, {"enabled": False})
        assert gate.allow is True and gate.mode == "disabled"

    def test_unknown_regime_allows(self, live):
        gate = ct.csp_entry_gate(None, {"mode": "enforce"})    # no data at all
        assert gate.allow is True and gate.regime == "UNKNOWN"

    def test_error_inside_the_gate_allows(self, monkeypatch):
        monkeypatch.setattr(ct, "get_snapshot",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        gate = ct.csp_entry_gate(None, {"mode": "enforce"})
        assert gate.allow is True and gate.mode == "error"


# ── Rendering ────────────────────────────────────────────────────

class TestRender:
    def test_open(self, cfg):
        text = ct.render_snapshot(ct.build_snapshot(histories(), cfg, today=TODAY), cfg)
        assert "close of 2026-12-28" in text
        assert "Regime: NORMAL" in text and "New put sales: OPEN" in text
        assert "VIX 16.00" in text and "normal (VIX/VIX3M 0.89)" in text

    def test_paused(self, cfg):
        snap = ct.build_snapshot(histories(vix=19.0, vix3m=18.5), cfg, today=TODAY)
        text = ct.render_snapshot(snap, cfg)
        assert "New put sales: PAUSED" in text and "INVERTED (VIX/VIX3M 1.03)" in text

    def test_one_year_high_reads_naturally(self, cfg):
        snap = ct.build_snapshot(
            histories(vix=12.0, vix3m=30.0, vix_tail=[20.0]), cfg, today=TODAY)
        text = ct.render_snapshot(snap, cfg)
        assert "highest close of the past year" in text and "100%" not in text

    def test_shadow_mode_says_so(self):
        cfg = ct._normalize_config({"mode": "shadow"})
        snap = ct.build_snapshot(histories(vix=19.0, vix3m=18.5), cfg, today=TODAY)
        assert "shadow mode — would be paused" in ct.render_snapshot(snap, cfg)

    def test_no_data(self, cfg):
        text = ct.render_snapshot(ct.build_snapshot({}, cfg, today=TODAY), cfg)
        assert "Regime: UNKNOWN" in text and "OPEN (no reading)" in text

    def test_data_problems_are_visible(self, cfg):
        h = histories()
        h["VIX3M"] = flat(15.0, end=date(2026, 12, 24))
        snap = ct.build_snapshot(h, cfg, today=TODAY,
                                 sources={"VIX": "network", "SKEW": "stale_cache"})
        text = ct.render_snapshot(snap, cfg)
        assert "could not refresh SKEW" in text
        assert "no 2026-12-28 row yet for VIX3M" in text


# ── Wiring into the CSP engine ───────────────────────────────────

class TestCspEngineWiring:
    def _client(self):
        client = MagicMock()
        client.get_positions.return_value = []
        client.get_open_orders.return_value = []
        client.get_account.return_value = {"portfolio_value": 1500.0, "cash": 1500.0}
        return client

    def test_scan_halts_when_gate_blocks(self, monkeypatch):
        from lib import csp_engine
        monkeypatch.setattr(ct, "csp_entry_gate", lambda *a, **k: ct.GateDecision(
            False, True, "enforce", "STRESSED", "VIX curve inverted"))
        monkeypatch.setattr(csp_engine, "scan_for_csps",
                            lambda *a, **k: pytest.fail("must not scan while paused"))
        diary = []
        monkeypatch.setattr(csp_engine, "diary_write", lambda a, e: diary.append(e))
        assert csp_engine.run_csp_scan_and_execute(self._client(), {}, {}, {}, {}) == []
        assert diary and diary[0].startswith("CSP_SCAN_HALT|cboe_stressed")

    def test_scan_proceeds_when_gate_allows(self, monkeypatch):
        from lib import csp_engine
        scanned = []
        monkeypatch.setattr(ct, "csp_entry_gate", lambda *a, **k: ct.GateDecision(
            True, False, "enforce", "NORMAL", "ok"))
        monkeypatch.setattr(csp_engine, "scan_for_csps",
                            lambda *a, **k: scanned.append(1) or [])
        monkeypatch.setattr(csp_engine, "diary_write", lambda a, e: None)
        csp_engine.run_csp_scan_and_execute(self._client(), {}, {}, {}, {})
        assert scanned == [1]

    def test_scan_proceeds_with_no_cboe_data(self, monkeypatch):
        """The default test environment has no CBOE data at all — the real
        gate must wave the scan through."""
        from lib import csp_engine
        scanned = []
        monkeypatch.setattr(csp_engine, "scan_for_csps",
                            lambda *a, **k: scanned.append(1) or [])
        monkeypatch.setattr(csp_engine, "diary_write", lambda a, e: None)
        csp_engine.run_csp_scan_and_execute(self._client(), {}, {}, {}, {})
        assert scanned == [1]

    def test_executed_put_records_the_regime(self, monkeypatch, tmp_path):
        from lib import csp_engine
        from lib.screener import WheelCandidate
        import agents.consensus

        pos_file = tmp_path / "positions.json"
        pos_file.write_text("[]")
        monkeypatch.setattr(csp_engine, "POSITIONS_PATH", pos_file)
        monkeypatch.setattr(csp_engine, "earnings_veto", lambda *a, **k: False)
        monkeypatch.setattr(agents.consensus, "seek_consensus",
                            lambda c, pv, **kw: {"approved": True, "decision": "EXECUTE"})
        intents = []
        monkeypatch.setattr(csp_engine, "step1_propose",
                            lambda i: (intents.append(i), i)[-1])
        monkeypatch.setattr(csp_engine, "step2_validate", lambda **kw: True)
        monkeypatch.setattr(csp_engine, "step3_execute",
                            lambda i, c: {"id": "ord1", "status": "accepted"})
        monkeypatch.setattr(csp_engine, "remember_trade_decision", lambda **kw: "drawer1")
        monkeypatch.setattr(csp_engine, "diary_write", lambda a, e: None)
        stamp = {"regime": "ELEVATED", "as_of": "2026-12-28", "vix": 23.0,
                 "vix_vix3m": 0.92, "vix_pct_1y": 0.8, "flags": []}
        monkeypatch.setattr(csp_engine, "_cboe_stamp", lambda: stamp)

        candidate = WheelCandidate(
            ticker="NIO", trade_type="csp", strike=5.0, expiration="2027-01-22",
            premium=0.2, delta=-0.25, dte=25, annualized_return=0.5,
            trend_score=2, level_score=2, signal_score=1, composite_score=5,
            zone_level=5.0, zone_touches=3, iv_rank=0.6,
            candlestick_pattern="hammer", tradeable=True)
        assert csp_engine.execute_csp(candidate, self._client(), 1500.0, 0, 0)

        assert "CBOE regime ELEVATED (VIX 23.0)" in intents[0].reason
        assert json.loads(pos_file.read_text())[0]["cboe"] == stamp

    def test_stamp_is_empty_without_a_reading(self):
        from lib import csp_engine
        assert csp_engine._cboe_stamp() == {}

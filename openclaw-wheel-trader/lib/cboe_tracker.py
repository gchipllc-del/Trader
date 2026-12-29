"""
CBOE Volatility Tracker — market-wide volatility regime from official CBOE data.

Reads the daily index history files CBOE publishes for download and turns
them into one answer the wheel needs before it sells a put: is the options
market calm, normal, paying up, or in trouble?

Data source (free, no API key, one small CSV per index, updated by CBOE
after each close):
    https://cdn.cboe.com/api/global/us_indices/daily_prices/<SYMBOL>_History.csv
    VIX    30-day implied volatility of the S&P 500 ("fear gauge")
    VIX9D  9-day version      — near-term event fear
    VIX3M  3-month version    — the calmer, longer view
    VVIX   volatility of VIX  — how unstable volatility itself is
    SKEW   price of crash protection relative to ordinary options

Why this helps a put seller:
    A cash-secured put is short volatility. Two readings matter most.

    1. VIX level. It sets how much premium the whole market is paying.
       Under ~13 premiums are thin; 20+ they are rich.

    2. The VIX curve (VIX divided by VIX3M). Normally the next month is
       priced calmer than the next three (ratio below 1, "contango").
       When the ratio crosses 1 ("backwardation") the market is paying
       more for protection right now than for later — that is what the
       start of every major sell-off since 2008 looked like (Oct 2008,
       Aug 2011, Aug 2015, Feb 2018, Mar 2020, Aug 2024). New short puts
       opened during those stretches are the ones that get assigned at
       the worst prices.

    Regimes, in order of precedence:
        PANIC     VIX >= panic_vix, or VIX/VIX3M >= panic_ratio
        STRESSED  VIX/VIX3M >= backwardation_ratio (curve inverted)
        ELEVATED  VIX >= elevated_vix with a normal curve — rich premium
        CALM      VIX <  calm_vix
        NORMAL    everything else
        UNKNOWN   data missing or stale — never blocks anything

    The curve, not the level, is what marks STRESSED: a high VIX with a
    normal curve is usually the recovery after a spike, when premiums are
    richest and put sales have historically done best. Only when there is
    no VIX3M reading does STRESSED fall back to a level (stressed_vix).

    The CSP engine refuses NEW put sales in STRESSED and PANIC (config:
    csp_block_regimes). Open positions are managed as before. With
    `mode: shadow` nothing is blocked; the would-be block is only logged.

Scope and limits:
    - End-of-day data. The regime reflects the last published close, so
      it reacts the morning after a shock, not during it.
    - CBOE's delayed-quote pages are deliberately NOT used: CBOE forbids
      automated extraction of delayed quotes and blocks offending IPs.
    - Put/call ratios are not included: CBOE stopped publishing them as a
      downloadable file in Oct 2019.

Safety:
    - Fail-open by design, like every other entry filter in this bot: a
      download error, a bad file or stale data yields UNKNOWN, which
      allows trading and says so in the scan output and the audit log.
    - Downloads are size-capped, time-limited and parsed defensively; a
      bad download never replaces a good cached copy.
    - No API keys, no account data, nothing about the portfolio leaves
      the machine.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from lib.audit import log_event

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cboe_cache"
CONFIG_PATH = ROOT / "config" / "wheel_strategy.yaml"
STATE_PATH = CACHE_DIR / "tracker_state.json"

HISTORY_URL = (
    "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
)

# VIX is required; the rest refine the picture and may be missing.
SYMBOLS = ("VIX", "VIX9D", "VIX3M", "VVIX", "SKEW")

MAX_FEED_BYTES = 5_000_000      # the largest file (VIX, 1990→today) is ~0.5 MB
HTTP_TIMEOUT = 10               # seconds per file
MIN_VALID_ROWS = 30             # fewer parsed rows than this = not a history file
MEMO_TTL_SECONDS = 300          # in-process reuse between engines in one scan
USER_AGENT = "Mozilla/5.0 (compatible; openclaw-wheel-trader)"

REGIMES = ("CALM", "NORMAL", "ELEVATED", "STRESSED", "PANIC", "UNKNOWN")

DEFAULTS: dict = {
    "enabled": True,
    "mode": "enforce",                # enforce | shadow
    "cache_ttl_minutes": 60,
    "max_data_age_days": 5,           # covers a long weekend (Fri close → Tue open)
    "calm_vix": 13.0,
    "elevated_vix": 20.0,
    "stressed_vix": 28.0,             # used only when VIX3M is unavailable
    "panic_vix": 35.0,
    "backwardation_ratio": 1.0,       # VIX / VIX3M
    "panic_ratio": 1.10,              # VIX / VIX3M
    "csp_block_regimes": ["STRESSED", "PANIC"],
    "alert_on_regime_change": True,
    # Informational flags only — shown and logged, never block a trade.
    "short_end_inversion_ratio": 1.0,  # VIX9D / VIX
    "vix_spike_1d_pct": 0.20,
    "vvix_high": 120.0,
    "skew_high": 150.0,
}


# ── Config ───────────────────────────────────────────────────────

def load_config() -> dict:
    """`cboe_tracker` section of wheel_strategy.yaml merged over DEFAULTS.

    A missing file, a missing section or a malformed value falls back to
    the defaults — the tracker must work on a config that predates it.
    """
    cfg = dict(DEFAULTS)
    try:
        import yaml
        with open(CONFIG_PATH) as f:
            section = (yaml.safe_load(f) or {}).get("cboe_tracker") or {}
        if isinstance(section, dict):
            cfg.update(section)
    except Exception as e:
        log_event("cboe_tracker", "config_load_failed",
                  {"error": str(e)[:200]}, result="degraded")
    return _normalize_config(cfg)


def _normalize_config(cfg: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg or {})
    for key, default in DEFAULTS.items():
        if isinstance(default, bool):
            out[key] = bool(out.get(key, default))
        elif isinstance(default, (int, float)):
            try:
                out[key] = float(out[key])
            except (TypeError, ValueError):
                out[key] = float(default)
    mode = str(out.get("mode", "enforce")).strip().lower()
    out["mode"] = mode if mode in ("enforce", "shadow") else "shadow"
    blocks = out.get("csp_block_regimes") or []
    if isinstance(blocks, str):
        blocks = [blocks]
    out["csp_block_regimes"] = [
        str(r).strip().upper() for r in blocks
        if str(r).strip().upper() in REGIMES and str(r).strip().upper() != "UNKNOWN"
    ]
    return out


# ── Parsing ──────────────────────────────────────────────────────

def _parse_date(raw: str) -> date | None:
    """CBOE writes MM/DD/YYYY; ISO YYYY-MM-DD is accepted too."""
    s = (raw or "").strip()
    try:
        if "/" in s:
            mm, dd, yy = s.split("/")
            year = int(yy)
            if year < 100:
                year += 2000 if year < 70 else 1900
            return date(year, int(mm), int(dd))
        if "-" in s:
            yy, mm, dd = s[:10].split("-")
            return date(int(yy), int(mm), int(dd))
    except (ValueError, TypeError):
        return None
    return None


def _parse_float(raw: str) -> float | None:
    try:
        v = float(str(raw).strip().replace(",", ""))
    except (ValueError, TypeError):
        return None
    if not math.isfinite(v) or not (0.0 < v < 1e7):
        return None
    return v


def parse_history_csv(text: str) -> list[tuple[date, float]]:
    """Parse a CBOE ``*_History.csv`` into ascending ``[(date, close)]``.

    Two layouts exist: OHLC files (``DATE,OPEN,HIGH,LOW,CLOSE`` — VIX,
    VIX9D, VIX3M) and close-only files (``DATE,<SYMBOL>`` — VVIX, SKEW).
    The value column is ``CLOSE`` when the header has one, otherwise the
    last column. Preamble lines, blank lines and rows that do not parse
    are skipped rather than raised on: the input is an external download.
    """
    rows: dict[date, float] = {}
    value_idx: int | None = None
    for cells in csv.reader(io.StringIO(text or "")):
        if not cells:
            continue
        cells = [c.strip() for c in cells]
        day = _parse_date(cells[0])
        if day is None:
            upper = [c.upper() for c in cells]
            if upper[0] in ("DATE", "TRADE DATE", "TRADE_DATE"):
                value_idx = upper.index("CLOSE") if "CLOSE" in upper else len(upper) - 1
            continue
        idx = value_idx if value_idx is not None else len(cells) - 1
        if idx <= 0 or idx >= len(cells):
            continue
        value = _parse_float(cells[idx])
        if value is None:
            continue
        rows[day] = value
    return sorted(rows.items())


# ── Download + cache ─────────────────────────────────────────────

@dataclass
class LoadedHistory:
    series: list[tuple[date, float]]
    source: str                 # network | cache | stale_cache | missing
    network_failed: bool = False


def _cache_path(symbol: str) -> Path:
    return CACHE_DIR / f"{symbol.upper()}_History.csv"


def _http_get(url: str) -> str:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "text/csv,*/*"},
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        data = resp.read(MAX_FEED_BYTES + 1)
    if len(data) > MAX_FEED_BYTES:
        raise ValueError(f"response larger than {MAX_FEED_BYTES} bytes")
    return data.decode("utf-8", errors="replace")


def _write_cache(path: Path, text: str) -> None:
    """Atomic replace so a concurrent scan never reads a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_cache(path: Path) -> list[tuple[date, float]]:
    try:
        return parse_history_csv(path.read_text())
    except OSError:
        return []


def load_history(
    symbol: str,
    *,
    ttl_minutes: float = 60,
    force_refresh: bool = False,
    allow_network: bool = True,
    fetch=None,
) -> LoadedHistory:
    """Daily closes for one CBOE index, from cache when fresh.

    Order: fresh cache → download → stale cache → nothing. A download is
    only accepted (and cached) when it parses to a plausible history, so
    an error page or truncated file cannot replace a good cached copy.
    """
    symbol = symbol.upper()
    if not symbol.isalnum():
        raise ValueError(f"invalid index symbol: {symbol!r}")
    path = _cache_path(symbol)

    if not force_refresh and path.exists():
        try:
            age_min = (time.time() - path.stat().st_mtime) / 60.0
        except OSError:
            age_min = float("inf")
        if age_min < ttl_minutes:
            series = _read_cache(path)
            if len(series) >= MIN_VALID_ROWS:
                return LoadedHistory(series, "cache")

    network_failed = False
    if allow_network:
        try:
            text = (fetch or _http_get)(HISTORY_URL.format(symbol=symbol))
            series = parse_history_csv(text)
            if len(series) < MIN_VALID_ROWS:
                raise ValueError(
                    f"only {len(series)} usable rows — not a history file")
            try:
                _write_cache(path, text)
            except OSError as e:
                log_event("cboe_tracker", "cache_write_failed",
                          {"symbol": symbol, "error": str(e)[:200]}, result="degraded")
            return LoadedHistory(series, "network")
        except Exception as e:
            network_failed = True
            log_event("cboe_tracker", "download_failed",
                      {"symbol": symbol, "error": str(e)[:200]}, result="degraded")

    series = _read_cache(path) if path.exists() else []
    if len(series) >= MIN_VALID_ROWS:
        return LoadedHistory(series, "stale_cache", network_failed)
    return LoadedHistory([], "missing", network_failed)


# ── Regime logic (pure) ──────────────────────────────────────────

def classify_regime(vix: float | None, vix_vix3m: float | None, cfg: dict) -> str:
    """Regime from the VIX level and the VIX/VIX3M ratio.

    STRESSED is decided by the curve (ratio at or above backwardation_ratio).
    The level-based stressed_vix applies only when the ratio is unknown.
    """
    if vix is None:
        return "UNKNOWN"
    if vix >= cfg["panic_vix"] or (
            vix_vix3m is not None and vix_vix3m >= cfg["panic_ratio"]):
        return "PANIC"
    if vix_vix3m is not None:
        if vix_vix3m >= cfg["backwardation_ratio"]:
            return "STRESSED"
    elif vix >= cfg["stressed_vix"]:
        return "STRESSED"       # no curve reading — fall back to the level
    if vix >= cfg["elevated_vix"]:
        return "ELEVATED"
    if vix < cfg["calm_vix"]:
        return "CALM"
    return "NORMAL"


def _term_structure(vix_vix3m: float | None, cfg: dict) -> str:
    if vix_vix3m is None:
        return "unknown"
    edge = cfg["backwardation_ratio"]
    if vix_vix3m >= edge:
        return "backwardation"
    if vix_vix3m >= edge - 0.05:
        return "flat"
    return "contango"


@dataclass
class CboeSnapshot:
    """One reading of the CBOE volatility complex."""
    regime: str = "UNKNOWN"
    as_of: str = ""                      # date of the closes used (ISO)
    generated_at: str = ""               # when this snapshot was built (UTC)
    data_age_days: int | None = None
    stale: bool = False
    vix: float | None = None
    vix_change_1d: float | None = None   # points vs the prior close
    vix_change_1d_pct: float | None = None
    vix_change_5d_pct: float | None = None
    vix_pct_1y: float | None = None      # share of the past year's closes below today's
    vix9d: float | None = None
    vix3m: float | None = None
    vvix: float | None = None
    skew: float | None = None
    vix_vix3m: float | None = None
    vix9d_vix: float | None = None
    term_structure: str = "unknown"      # contango | flat | backwardation | unknown
    flags: list[str] = field(default_factory=list)
    csp_allowed: bool = True             # what `enforce` mode does with this regime
    note: str = ""
    sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _regime_note(regime: str, snap: CboeSnapshot, cfg: dict) -> str:
    if regime == "PANIC":
        return ("Market in panic (VIX {:.1f}). New put sales paused until volatility "
                "comes back down.".format(snap.vix))
    if regime == "STRESSED":
        if snap.term_structure == "backwardation":
            return ("VIX curve inverted (VIX above VIX3M): the market is paying up for "
                    "protection right now. New put sales paused.")
        return ("VIX {:.1f} is at or above the stress level ({:.0f}) and there is no "
                "VIX3M reading to check the curve. New put sales paused."
                .format(snap.vix, cfg["stressed_vix"]))
    if regime == "ELEVATED":
        return "Premiums are rich and the VIX curve is normal."
    if regime == "CALM":
        return "Premiums are thin (VIX under {:.0f}). Be selective.".format(cfg["calm_vix"])
    if regime == "NORMAL":
        return "Ordinary conditions for selling puts."
    return "No usable CBOE data — nothing is blocked on this reading."


def build_snapshot(
    histories: dict[str, list[tuple[date, float]]],
    cfg: dict | None = None,
    *,
    today: date | None = None,
    sources: dict[str, str] | None = None,
) -> CboeSnapshot:
    """Turn raw index histories into a regime reading. Pure — no I/O.

    Every index is read on the SAME date as the latest VIX close. An
    index that has no row for that date is treated as missing rather than
    mixed in from another day: a ratio built from two different days
    would overstate or hide an inversion exactly when it matters.
    """
    cfg = _normalize_config(cfg or {})
    today = today or datetime.now(timezone.utc).date()
    snap = CboeSnapshot(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        sources=dict(sources or {}),
    )

    vix_series = histories.get("VIX") or []
    if not vix_series:
        snap.flags.append("no_vix_data")
        snap.note = _regime_note("UNKNOWN", snap, cfg)
        return snap

    as_of, vix = vix_series[-1]
    snap.as_of = as_of.isoformat()
    snap.vix = round(vix, 2)
    snap.data_age_days = (today - as_of).days
    snap.stale = snap.data_age_days > cfg["max_data_age_days"]

    if len(vix_series) >= 2:
        prev = vix_series[-2][1]
        snap.vix_change_1d = round(vix - prev, 2)
        snap.vix_change_1d_pct = round(vix / prev - 1.0, 4)
    if len(vix_series) >= 6:
        snap.vix_change_5d_pct = round(vix / vix_series[-6][1] - 1.0, 4)
    window = [v for _, v in vix_series[-252:]]
    if len(window) >= 20:
        snap.vix_pct_1y = round(sum(1 for v in window if v < vix) / len(window), 4)

    def same_day(symbol: str) -> float | None:
        series = histories.get(symbol) or []
        # The matching row is the last one in a healthy file; scan a short
        # tail so a file that is a day ahead of VIX still resolves.
        for day, value in reversed(series[-5:]):
            if day == as_of:
                return round(value, 2)
        if series:
            snap.flags.append(f"{symbol.lower()}_missing_for_date")
        return None

    snap.vix9d = same_day("VIX9D")
    snap.vix3m = same_day("VIX3M")
    snap.vvix = same_day("VVIX")
    snap.skew = same_day("SKEW")

    if snap.vix3m:
        snap.vix_vix3m = round(vix / snap.vix3m, 4)
    if snap.vix9d:
        snap.vix9d_vix = round(snap.vix9d / vix, 4)
    snap.term_structure = _term_structure(snap.vix_vix3m, cfg)

    if snap.stale:
        snap.regime = "UNKNOWN"
        snap.flags.append("data_stale")
        snap.note = (
            f"CBOE data is {snap.data_age_days} days old (last close {snap.as_of}) — "
            f"too old to act on. Nothing is blocked on this reading."
        )
        return snap

    snap.regime = classify_regime(vix, snap.vix_vix3m, cfg)

    if snap.vix9d_vix is not None and snap.vix9d_vix >= cfg["short_end_inversion_ratio"]:
        snap.flags.append("short_end_inverted")
    if (snap.vix_change_1d_pct is not None
            and snap.vix_change_1d_pct >= cfg["vix_spike_1d_pct"]):
        snap.flags.append("vix_spike")
    if snap.vvix is not None and snap.vvix >= cfg["vvix_high"]:
        snap.flags.append("vvix_high")
    if snap.skew is not None and snap.skew >= cfg["skew_high"]:
        snap.flags.append("skew_high")

    snap.csp_allowed = snap.regime not in cfg["csp_block_regimes"]
    snap.note = _regime_note(snap.regime, snap, cfg)
    return snap


# ── Live snapshot ────────────────────────────────────────────────

_MEMO: dict = {"at": 0.0, "snap": None}


def reset_memo() -> None:
    _MEMO["at"] = 0.0
    _MEMO["snap"] = None


def snapshot_stamp(snap: CboeSnapshot) -> dict:
    """Compact form for audit events and trade records."""
    return {
        "regime": snap.regime,
        "as_of": snap.as_of,
        "vix": snap.vix,
        "vix_vix3m": snap.vix_vix3m,
        "vix_pct_1y": snap.vix_pct_1y,
        "flags": list(snap.flags),
    }


def get_snapshot(
    cfg: dict | None = None,
    *,
    force_refresh: bool = False,
    record: bool = True,
) -> CboeSnapshot:
    """Current CBOE reading. Never raises; failure yields regime UNKNOWN.

    Reused for a few minutes within one process so the scan header, the
    CSP gate and the dashboard do not each re-read the files.
    """
    cfg = load_config() if cfg is None else _normalize_config(cfg)
    if (not force_refresh and _MEMO["snap"] is not None
            and time.time() - _MEMO["at"] < MEMO_TTL_SECONDS):
        return _MEMO["snap"]

    try:
        histories: dict[str, list[tuple[date, float]]] = {}
        sources: dict[str, str] = {}
        allow_network = True
        for symbol in SYMBOLS:
            loaded = load_history(
                symbol,
                ttl_minutes=cfg["cache_ttl_minutes"],
                force_refresh=force_refresh,
                allow_network=allow_network,
            )
            histories[symbol] = loaded.series
            sources[symbol] = loaded.source
            if loaded.network_failed:
                # One failed download means CBOE or the network is down;
                # don't spend a timeout on each remaining file.
                allow_network = False
        snap = build_snapshot(histories, cfg, sources=sources)
    except Exception as e:
        log_event("cboe_tracker", "snapshot_failed",
                  {"error": str(e)[:200]}, result="degraded")
        snap = CboeSnapshot(
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            flags=["snapshot_error"],
            note="CBOE tracker hit an error — nothing is blocked on this reading.",
        )

    _MEMO["at"] = time.time()
    _MEMO["snap"] = snap
    if record:
        _record(snap, cfg)
    return snap


def _record(snap: CboeSnapshot, cfg: dict) -> None:
    """Audit the reading and announce a regime change. Never raises."""
    try:
        log_event(
            "cboe_tracker", "snapshot", snapshot_stamp(snap),
            result="success" if snap.regime != "UNKNOWN" else "degraded",
        )
        if snap.regime == "UNKNOWN":
            return          # an outage is not a regime change

        previous = None
        try:
            previous = json.loads(STATE_PATH.read_text()).get("regime")
        except (OSError, ValueError, AttributeError):
            previous = None
        if previous == snap.regime:
            return

        _write_cache(STATE_PATH, json.dumps({
            "regime": snap.regime,
            "as_of": snap.as_of,
            "changed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }))
        if previous is None:
            return          # first run — nothing to compare against

        log_event("cboe_tracker", "regime_change", {
            "from": previous, "to": snap.regime, **snapshot_stamp(snap),
        }, result="success")
        if cfg.get("alert_on_regime_change"):
            from lib.monitor import send_alert
            paused = (cfg["mode"] == "enforce" and not snap.csp_allowed)
            send_alert(
                f"📈 CBOE regime: {previous} → {snap.regime}\n"
                f"VIX {snap.vix}"
                + (f", VIX/VIX3M {snap.vix_vix3m:.2f}" if snap.vix_vix3m else "")
                + f" (close of {snap.as_of})\n"
                + ("New put sales PAUSED." if paused else snap.note)
            )
    except Exception as e:
        log_event("cboe_tracker", "record_failed",
                  {"error": str(e)[:200]}, result="degraded")


# ── CSP entry gate ───────────────────────────────────────────────

@dataclass
class GateDecision:
    allow: bool              # may the engine open new CSPs right now?
    would_block: bool        # would `enforce` mode block on this reading?
    mode: str                # enforce | shadow | disabled
    regime: str
    reason: str


def csp_entry_gate(
    snapshot: CboeSnapshot | None = None,
    cfg: dict | None = None,
) -> GateDecision:
    """Decide whether new cash-secured puts may be opened. Never raises.

    Blocks only when the tracker is enabled, in `enforce` mode, and the
    regime is one of `csp_block_regimes`. Anything else — disabled,
    shadow mode, unknown regime, an internal error — allows the trade.
    """
    try:
        cfg = load_config() if cfg is None else _normalize_config(cfg)
        if not cfg["enabled"]:
            return GateDecision(True, False, "disabled", "UNKNOWN",
                                "CBOE tracker disabled")
        snap = snapshot if snapshot is not None else get_snapshot(cfg)
        would_block = snap.regime in cfg["csp_block_regimes"]
        allow = not (would_block and cfg["mode"] == "enforce")
        if would_block:
            log_event(
                "cboe_tracker",
                "csp_gate_blocked" if not allow else "csp_gate_shadow_block",
                snapshot_stamp(snap),
                result="blocked" if not allow else "success",
            )
        return GateDecision(allow, would_block, cfg["mode"], snap.regime, snap.note)
    except Exception as e:
        log_event("cboe_tracker", "gate_error",
                  {"error": str(e)[:200]}, result="degraded")
        return GateDecision(True, False, "error", "UNKNOWN",
                            "CBOE tracker error — not blocking")


# ── Rendering ────────────────────────────────────────────────────

_FLAG_TEXT = {
    "short_end_inverted": "VIX9D above VIX — a near-term event is being priced",
    "vix_spike": "VIX jumped sharply on the day",
    "vvix_high": "VVIX high — volatility itself is unstable",
    "skew_high": "SKEW high — crash protection is expensive",
    "data_stale": "data too old to act on",
    "no_vix_data": "no VIX data available",
    "snapshot_error": "tracker error",
}


# Plain words for the scan output; the dataclass keeps the market terms.
_CURVE_TEXT = {
    "contango": "normal",
    "flat": "nearly flat",
    "backwardation": "INVERTED",
}


def _fmt(value: float | None, spec: str = ".2f") -> str:
    return format(value, spec) if value is not None else "n/a"


def render_snapshot(snap: CboeSnapshot, cfg: dict | None = None, indent: str = "  ") -> str:
    """Human-readable block for the scan header and `main.py cboe`."""
    cfg = load_config() if cfg is None else _normalize_config(cfg)
    lines = []
    when = f" — close of {snap.as_of}" if snap.as_of else ""
    lines.append(f"--- CBOE Volatility Tracker{when} ---")

    if not cfg["enabled"]:
        selling = "tracker disabled"
    elif snap.regime == "UNKNOWN":
        selling = "OPEN (no reading)"
    elif snap.csp_allowed:
        selling = "OPEN"
    elif cfg["mode"] == "enforce":
        selling = "PAUSED"
    else:
        selling = "OPEN (shadow mode — would be paused)"
    lines.append(f"Regime: {snap.regime}    New put sales: {selling}")

    if snap.vix is not None:
        detail = []
        if snap.vix_change_1d is not None:
            detail.append(f"{snap.vix_change_1d:+.2f} on the day")
        if snap.vix_pct_1y is not None:
            detail.append("highest close of the past year" if snap.vix_pct_1y >= 0.995
                          else f"higher than {snap.vix_pct_1y:.0%} of the past year")
        lines.append(f"VIX {snap.vix:.2f}" + (f" ({', '.join(detail)})" if detail else ""))
        curve = (f"Curve: VIX9D {_fmt(snap.vix9d)} | VIX {snap.vix:.2f} | "
                 f"VIX3M {_fmt(snap.vix3m)}")
        if snap.vix_vix3m is not None:
            shape = _CURVE_TEXT.get(snap.term_structure, snap.term_structure)
            curve += f"  →  {shape} (VIX/VIX3M {snap.vix_vix3m:.2f})"
        lines.append(curve)
        lines.append(f"VVIX {_fmt(snap.vvix, '.1f')}    SKEW {_fmt(snap.skew, '.1f')}")

    if snap.note:
        lines.append(snap.note)
    notes = [_FLAG_TEXT[f] for f in snap.flags if f in _FLAG_TEXT
             and f not in ("data_stale", "no_vix_data", "snapshot_error")]
    if notes:
        lines.append("Watch: " + "; ".join(notes))
    degraded = sorted(s for s, src in snap.sources.items()
                      if src in ("stale_cache", "missing"))
    if degraded:
        lines.append("Data: could not refresh " + ", ".join(degraded)
                     + " (using last saved copy where available)")
    lagging = sorted(f[: -len("_missing_for_date")].upper() for f in snap.flags
                     if f.endswith("_missing_for_date"))
    if lagging:
        lines.append(f"Data: no {snap.as_of} row yet for " + ", ".join(lagging))
    return "\n".join(indent + line for line in lines)

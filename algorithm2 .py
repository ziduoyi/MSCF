#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vol_trader_zero_delta_v11.py

Improvements over v10 requested by user:
- ALWAYS check delta *before* any allocation/rotation and hedge down toward zero (within hedge_band_shares)
  — this avoids executing option trades while carrying outsized ETF exposure.
- Make the pre-allocation delta check aggressive but bounded: a single MARKET ETF order up to
  hedge_max_per_tick (and ETF_MAX_ORDER) will be used to reduce delta toward zero. We still honor
  ETF_NET_LIM and per-tick 1-hedge semantics (one hedge action per tick) but the condition to trigger
  a pre-hedge is much stricter (hedge_band_shares instead of only delta_urgent).
- If allocation sees delta drifting beyond hedge_band_shares during its preflight, allocation will be
  aborted for this tick so the main loop can re-evaluate and hedge first — this prevents executing
  option trades while unhedged.
- Preserve spread filter and weekly volatility handling from v10. Small clarity/logging tweaks added.

Note: this file is a conservative patch of the uploaded algorithm.py — it keeps the single-hedge-per-tick
guarantee while ensuring we *always* try to eliminate material delta before touching options.
"""

import os, re, math, time, signal, argparse, requests, json
import pandas as pd
from typing import Dict, Tuple, Optional, List, Set

# ---------------- CLI ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=9999)
ap.add_argument("--key", default=os.getenv("RIT_KEY", "Rotman"))

# Universe filters
ap.add_argument("--moneyness_min", type=float, default=0.7)
ap.add_argument("--moneyness_max", type=float, default=1.3)
ap.add_argument("--edge_min_per_ct", type=float, default=3.5)  # $ after $1 fee/ct
ap.add_argument("--max_spread_pct", type=float, default=0.08)  # drop candidates if (ask-bid)/theo > 8%

# Allocation / pacing
ap.add_argument("--top_n_per_pass", type=int, default=15)
ap.add_argument("--cooldown", type=float, default=0.08)

# Hedging / CRO
ap.add_argument("--delta_limit", type=int, default=7000)         # CRO hard (reference only)
ap.add_argument("--delta_target_tol", type=float, default=1.0)   # legacy (kept for debug only)
ap.add_argument("--etf_max_order", type=int, default=10000)      # per-order cap (exchange cap)
ap.add_argument("--etf_hard_wall", type=int, default=50000)      # |RTM| ≤ 50k
ap.add_argument("--agree_tol_shares", type=float, default=10.0)  # mirror vs live agreement

# Options hard limits
ap.add_argument("--opt_gross_lim", type=int, default=2500)
ap.add_argument("--opt_net_lim", type=int, default=1000)
ap.add_argument("--ct_per_order", type=int, default=100)

# Capacity / safety
ap.add_argument("--near_wall_thresh", type=int, default=800)     # prefer net-reducing trades near the wall
ap.add_argument("--rotation_block", type=int, default=80)
ap.add_argument("--max_close_per_leg", type=int, default=100)

# Hedging sigma EWMA (now clamped & once-per-tick)
ap.add_argument("--hedge_sigma_alpha", type=float, default=0.15)
ap.add_argument("--hedge_sigma_clamp_abs", type=float, default=0.005)  # 50 bps max move per tick
ap.add_argument("--hedge_sigma_min", type=float, default=0.05)
ap.add_argument("--hedge_sigma_max", type=float, default=1.50)

# Hedge discipline
ap.add_argument("--hedge_band_shares", type=int, default=600)    # no-trade band around 0 — we TRY to keep inside this before trading
ap.add_argument("--hedge_max_per_tick", type=int, default=7500)  # cap per tick
ap.add_argument("--delta_urgent", type=int, default=9000)        # kept for backward-compat / logging

# Anti-churn
ap.add_argument("--anti_churn_cooldown_ticks", type=int, default=3)

# Debug (printing is gated by DEBUG_TICKS set below)
ap.add_argument("--show_limit_debug", action="store_true",
                help="(kept for compatibility; actual printing only on debug ticks)")
ap.add_argument("--hb_secs", type=float, default=6.0)

args = ap.parse_args()

# ---------------- Constants ----------------
API = f"http://{args.host}:{args.port}/v1"
KEY = args.key
HEADERS = {"X-API-Key": KEY}
ETF = "RTM"
R = 0.0
OPT_MULT = 100.0
FEE_OPT_PER_CT = 1.0

# Timebase
TICKS_PER_DAY = 15
TICKS_PER_YEAR = 3600.0

# Hard limits
OPT_GROSS_LIM = int(args.opt_gross_lim)
OPT_NET_LIM = int(args.opt_net_lim)
MAX_CT_PER_ORDER = min(100, int(args.ct_per_order))
ETF_NET_LIM = int(args.etf_hard_wall)
ETF_MAX_ORDER = min(10000, int(args.etf_max_order))
DEFAULT_SIGMA_HEDGE = 0.20

# Debug ticks & state (de-duplicated per tick)
DEBUG_TICKS: Set[int] = {73, 74, 75, 76, 148, 149, 150, 151, 223, 224, 225, 226}
CURRENT_TICK = -1
DBG = None  # per-tick debug accumulator
DUMPED_TICKS: Set[int] = set()


def debug_on_tick(t: int) -> bool:
    return t in DEBUG_TICKS and t not in DUMPED_TICKS


def dbg_init(tick: int):
    global DBG
    DBG = {
        "tick": tick,
        "case": {},
        "sigma_state": {},
        "underlying": {},
        "limits": {},
        "delta": {"hedge_sigma": None, "trade_sigma": None, "breakdown": []},
        "front_chain_snapshot": [],
        "allocation": {"candidates": [], "executed": []},
        "rotation_plan": [],
        "atm_iv_estimate": None,
        "orders": [],       # every POST attempt
        "hedge_steps": [],  # ETF hedge steps
        "option_delta_fix": {},
    }


def dbg_emit_if_needed():
    global DBG
    if DBG is None:
        return
    print("\n===== DEBUG DUMP (TICK {}) =====".format(DBG.get("tick")))
    try:
        print(json.dumps(DBG, indent=2, sort_keys=False))
    except Exception as e:
        print("[DEBUG-ERROR] Could not JSON-dump debug state:", repr(e))
    print("===== END DEBUG DUMP =====\n")
    DUMPED_TICKS.add(DBG.get("tick"))
    DBG = None  # reset


shutdown = False


def _sig(sig, frm):
    global shutdown
    shutdown = True


signal.signal(signal.SIGINT, _sig)


class SimulationInactive(Exception):
    pass


sess = requests.Session()
sess.headers.update(HEADERS)


def _check_inactive(resp):
    try:
        t = (getattr(resp, "text", "") or "").lower()
        code = int(getattr(resp, "status_code", 200))
        if code in (401, 410) and "simulation must be running" in t:
            raise SimulationInactive("Simulation must be running")
    except AttributeError:
        pass


def GET(path, params=None, timeout=1.0):
    p = dict(params or {})
    p.setdefault("key", KEY)
    while True:
        r = sess.get(f"{API}{path}", params=p, timeout=timeout)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "1"))
            time.sleep(wait)
            continue
        if not r.ok:
            _check_inactive(r)
        return r


def POST(path, params=None, timeout=1.5):
    p = dict(params or {})
    p.setdefault("key", KEY)
    while True:
        r = sess.post(f"{API}{path}", params=p, timeout=timeout)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "1"))
            time.sleep(wait)
            continue
        if not r.ok:
            _check_inactive(r)
        return r


# ---------------- BS pricing & greeks ----------------
def _N(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(is_call: bool, S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    sigma = max(1e-8, float(sigma))
    T = max(1e-9, float(T))
    d1 = (math.log(max(1e-12, S) / max(1e-12, K)) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return (S * _N(d1) - K * math.exp(-r * T) * _N(d2)) if is_call else (K * math.exp(-r * T) * _N(-d2) - S * _N(-d1))


def bs_delta(is_call: bool, S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    sigma = max(1e-8, float(sigma))
    T = max(1e-9, float(T))
    d1 = (math.log(max(1e-12, S) / max(1e-12, K)) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return _N(d1) if is_call else (_N(d1) - 1.0)


# ---------------- Utils ----------------
def is_option_row(row) -> bool:
    ty = str(row.get("type", "")).upper()
    if ty in ("CALL", "PUT"):
        return True
    t = str(row.get("ticker", "")).upper()
    return t.endswith("C") or t.endswith("P") or " C" in t or " P" in t


def option_flag(row) -> Optional[str]:
    ty = str(row.get("type", "")).upper()
    if ty == "CALL":
        return "c"
    if ty == "PUT":
        return "p"
    t = str(row.get("ticker", "")).upper()
    if t.endswith("C") or " C" in t:
        return "c"
    if t.endswith("P") or " P" in t:
        return "p"
    return None


def strike_from_row(row) -> Optional[float]:
    for k in ("strike", "strike_price", "exercise_price"):
        if k in row and row[k] not in (None, ""):
            try:
                return float(row[k])
            except:
                pass
    m = re.findall(r'(\d+(?:\.\d+)?)', str(row.get("ticker", "")))
    if m:
        try:
            return float(m[-1])
        except:
            pass
    return None


def best_bid(row):
    try:
        v = float(row.get("bid", None))
        return v if v > 0 else None
    except:
        return None


def best_ask(row):
    try:
        v = float(row.get("ask", None))
        return v if v > 0 else None
    except:
        return None


def mid(b, a, last=None):
    try:
        b = float(b) if b not in (None, "") else float("nan")
        a = float(a) if a not in (None, "") else float("nan")
    except:
        return None
    if b > 0 and a > 0:
        return 0.5 * (b + a)
    if b > 0:
        return b
    if a > 0:
        return a
    try:
        x = float(last)
        return x if x > 0 else None
    except:
        return None


def expiry_tick_from_row(row, tpp: int, default_stop: int, exp_map: Dict[str, int]) -> int:
    tk = str(row.get("ticker", ""))
    sp = exp_map.get(tk)
    if sp is None:
        for k in ("stop_period", "expiry", "expiration", "stop"):
            if k in row and row[k] not in (None, ""):
                try:
                    v = row[k]
                    if isinstance(v, (int, float)):
                        sp = int(v)
                    else:
                        m = re.search(r'(\d+)', str(v))
                        if m:
                            sp = int(m.group(1))
                except:
                    pass
    if sp is None:
        return int(default_stop)
    return int(sp) * int(tpp)


def time_to_years(expiry_tick: int, tick: int) -> float:
    return max(1e-8, (float(expiry_tick) - float(tick)) / TICKS_PER_YEAR)


def week_index_from_tick(tick: int, tpp: int) -> int:
    # weeks of 5 trading days
    return (max(0, tick - 1)) // (5 * tpp) + 1


# ---------------- News σ & state ----------------
class SigmaState:
    def __init__(self):
        self.sigma_trade: Optional[float] = None    # PRICING sigma (news-driven)
        self.sigma_hedge: Optional[float] = None    # HEDGING sigma (EWMA of front ATM IV)
        self.next_range: Optional[Tuple[float, float]] = None  # next-week (lo, hi)
        self.last_week: Optional[int] = None
        self.last_sigma_tick: Optional[int] = None  # last tick we updated sigma_hedge

    def parse_news(self, items):
        global DBG
        for it in items:
            h = str(it.get("headline", ""))
            b = str(it.get("body", ""))
            txt = (h + " " + b).lower()

            m0 = re.search(r'current.*realized volatility.*?(\d+(?:\.\d+)?)\s*%', txt)
            if m0:
                self.sigma_trade = float(m0.group(1)) / 100.0
                if self.sigma_hedge is None:
                    self.sigma_hedge = self.sigma_trade
                if DBG is not None:
                    DBG.setdefault("sigma_state", {}).setdefault("news", []).append(
                        {"type": "current_realized", "value": self.sigma_trade}
                    )
                continue

            m1 = re.search(r'\bthis week\b.*?(\d+(?:\.\d+)?)\s*%', txt)
            if m1:
                self.sigma_trade = float(m1.group(1)) / 100.0
                if self.sigma_hedge is None:
                    self.sigma_hedge = self.sigma_trade
                if DBG is not None:
                    DBG.setdefault("sigma_state", {}).setdefault("news", []).append(
                        {"type": "this_week", "value": self.sigma_trade}
                    )
                continue

            m2 = re.search(r'\bnext week\b.*?(?:between|from)\s*(\d+(?:\.\d+)?)\s*%\s*(?:and|to|–|-)\s*(\d+(?:\.\d+)?)\s*%', txt)
            if m2:
                lo, hi = float(m2.group(1)) / 100.0, float(m2.group(2)) / 100.0
                if hi < lo:
                    lo, hi = hi, lo
                self.next_range = (lo, hi)
                if DBG is not None:
                    DBG.setdefault("sigma_state", {}).setdefault("news", []).append(
                        {"type": "next_week_range", "lo": lo, "hi": hi}
                    )

    def maybe_roll(self, week_idx: int):
        if self.last_week is None:
            self.last_week = week_idx
            return
        if week_idx != self.last_week:
            if self.next_range is not None:
                lo, hi = self.next_range
                self.sigma_trade = 0.5 * (lo + hi)
                # When week rolls we also accelerate the hedge sigma to the new trade sigma
                # to reflect rapidly changing weekly vol expectations.
                if self.sigma_hedge is None:
                    self.sigma_hedge = self.sigma_trade
                else:
                    # nudge hedge sigma toward the new midpoint immediately (bounded by clamp_abs)
                    prev = float(self.sigma_hedge)
                    raw = 0.5 * (lo + hi)
                    # do not exceed hedge_sigma_clamp_abs in session.update_sigma_hedge call;
                    # we just set last_sigma_tick to None so the next update will apply.
                    self.sigma_hedge = float(max(args.hedge_sigma_min, min(args.hedge_sigma_max, raw)))
                if DBG is not None:
                    DBG.setdefault("sigma_state", {})["roll_midpoint_next_week"] = self.sigma_trade
                self.next_range = None
            self.last_week = week_idx

    def update_sigma_hedge(self, implied_atm: Optional[float], tick: int, alpha: float,
                           clamp_abs: float, vmin: float, vmax: float):
        """Clamped EWMA; at most once per tick."""
        if implied_atm is None:
            return
        if self.last_sigma_tick == tick:
            return
        if self.sigma_hedge is None:
            self.sigma_hedge = float(max(vmin, min(vmax, implied_atm)))
            self.last_sigma_tick = tick
            return
        prev = float(self.sigma_hedge)
        obs = float(implied_atm)
        raw = (1.0 - alpha) * prev + alpha * obs
        lo = max(prev - clamp_abs, vmin)
        hi = min(prev + clamp_abs, vmax)
        self.sigma_hedge = float(max(lo, min(hi, raw)))
        self.last_sigma_tick = tick


def option_pricing_sigma(info, sig: 'SigmaState', tick: int, tpp: int) -> Optional[float]:
    if sig is None:
        return None
    wk_now = week_index_from_tick(tick, tpp)
    wk_exp = week_index_from_tick(int(info.stop_tick), tpp)
    if (wk_exp == wk_now + 1) and (sig.next_range is not None):
        lo, hi = sig.next_range
        return 0.5 * (lo + hi)
    return sig.sigma_trade


# ---------------- TickerInfo & helpers ----------------
class TickerInfo:
    __slots__ = ("is_call", "K", "stop_tick")

    def __init__(self, is_call: bool, K: float, stop_tick: int):
        self.is_call = is_call
        self.K = K
        self.stop_tick = stop_tick


def ensure_info(meta: Dict[str, 'TickerInfo'], row: pd.Series, tpp: int, default_stop: int,
                exp_map: Dict[str, int]) -> 'TickerInfo':
    tkr = str(row["ticker"])
    info = meta.get(tkr)
    if info is not None:
        return info
    flag = option_flag(row)
    is_call = (flag == "c")
    K = strike_from_row(row) or float(row.get("last") or 0.0)
    stop = expiry_tick_from_row(row, tpp, default_stop, exp_map)
    info = TickerInfo(is_call, K, stop)
    meta[tkr] = info
    return info


def d_per_ct_from_info(info: TickerInfo, S: float, tick: int, sigma: float) -> float:
    T = max(1e-8, (info.stop_tick - float(tick)) / TICKS_PER_YEAR)
    d = bs_delta(info.is_call, S, info.K, T, max(0.03, min(2.0, sigma)), R)
    return d * OPT_MULT


# ---------------- Data fetch ----------------
def get_securities_df() -> pd.DataFrame:
    r = GET("/securities")
    j = r.json()
    df = pd.DataFrame(j)
    if "position" not in df.columns:
        df["position"] = 0
    df["position"] = pd.to_numeric(df["position"], errors="coerce").fillna(0.0)
    return df


# LIVE stats (from /securities)
def live_opt_gross_net(df: pd.DataFrame) -> Tuple[int, int]:
    opt = df.loc[df.apply(is_option_row, axis=1), ["ticker", "position"]]
    gross = int(opt["position"].abs().sum())
    net = int(opt["position"].sum())
    return gross, net


def live_etf_pos(df: pd.DataFrame) -> int:
    if ETF in df["ticker"].values:
        return int(df.loc[df["ticker"] == ETF, "position"].fillna(0).sum())
    return 0


# ---------------- Exec helpers (capture ALL orders) ----------------
def post_order(ticker, action, qty, order_type="MARKET", price=None, ctx: str = None):
    global DBG
    p = dict(ticker=str(ticker), type=str(order_type), action=str(action).upper(), quantity=int(qty))
    if order_type == "LIMIT" and price is not None:
        p["price"] = float(price)
    r = POST("/orders", params=p)
    rec = {
        "context": ctx or "UNKNOWN",
        "params": p,
        "ok": bool(getattr(r, 'ok', False)),
        "status": getattr(r, 'status_code', None),
        "response_text": (getattr(r, 'text', '') or '')[:500]
    }
    if DBG is not None:
        DBG["orders"].append(rec)
    return bool(r.ok), r


def wait_for_pos_change(ticker: str, prev_pos: int, timeout: float = 0.9, poll: float = 0.06) -> int:
    t0 = time.time()
    curr = prev_pos
    while time.time() - t0 < timeout:
        df = get_securities_df()
        pos = int(df.loc[df["ticker"] == ticker, "position"].fillna(0).sum()) if ticker in df["ticker"].values else 0
        if pos != prev_pos:
            curr = pos
            break
        time.sleep(poll)
    return curr


# ---------------- Mispricing edges ----------------
def conservative_px(row, side):
    b, a = best_bid(row), best_ask(row)
    mpx = mid(b, a, row.get("last"))
    if side == "SELL":
        return b if b is not None else (mpx * 0.98 if mpx is not None else None)
    else:
        return a if a is not None else (mpx * 1.02 if mpx is not None else None)


def edge_for_side(row, side: str, S: float, T: float, sigma: float) -> Tuple[float, float]:
    flag = option_flag(row)
    if flag not in ("c", "p"):
        return 0.0, 0.0
    is_call = (flag == "c")
    K = strike_from_row(row) or S
    theo = bs_price(is_call, S, K, T, sigma, R)
    px = conservative_px(row, side)
    if px is None:
        return 0.0, theo
    edge = ((px - theo) if side == "SELL" else (theo - px)) * OPT_MULT - FEE_OPT_PER_CT
    return edge, theo


def spread_ratio_ok(row, S: float, T: float, sigma: float, max_spread_pct: float) -> bool:
    """True if spread/theo <= max_spread_pct, or if we cannot compute safely."""
    b, a = best_bid(row), best_ask(row)
    if b is None or a is None:  # incomplete book: don't block on ratio
        return True
    flag = option_flag(row)
    if flag not in ("c", "p"):
        return True
    is_call = (flag == "c")
    K = strike_from_row(row) or S
    theo = bs_price(is_call, S, K, T, sigma, R)
    if theo <= 0:  # avoid divide-by-small
        return True
    spr = max(0.0, a - b)
    return (spr / theo) <= max_spread_pct


# --- helper: dynamic hedge band ---
def dynamic_hedge_band(sigma):
    if sigma < 0.20:
        return 400
    elif sigma < 0.30:
        return 600
    else:
        return 800

# ---------------- Delta ----------------
def delta_from_df(df: pd.DataFrame, S: float, tick: int, sigma_hedge: float,
                  meta: Dict[str, TickerInfo], breakdown_out: Optional[List[dict]] = None) -> float:
    sigma_h = max(0.03, min(2.0, float(sigma_hedge if sigma_hedge is not None else DEFAULT_SIGMA_HEDGE)))
    etf = float(live_etf_pos(df))
    Δ = etf
    if breakdown_out is not None:
        breakdown_out.append({"ticker": ETF, "position": etf, "d_ct": 1.0, "contrib": etf})
    opts = df.loc[df.apply(is_option_row, axis=1)]
    for _, row in opts.iterrows():
        info = ensure_info(meta, row, tpp_global, default_stop_global, exp_map_global)
        q = float(row.get("position", 0) or 0)
        if abs(q) < 1e-9:
            continue
        d_ct = d_per_ct_from_info(info, S, tick, sigma_h)
        contrib = q * d_ct
        Δ += contrib
        if breakdown_out is not None:
            breakdown_out.append({
                "ticker": str(row["ticker"]),
                "position": q,
                "K": info.K,
                "stop_tick": info.stop_tick,
                "T_years": max(1e-8, (info.stop_tick - float(tick)) / TICKS_PER_YEAR),
                "d_ct": d_ct,
                "contrib": contrib
            })
    return Δ


# ---------------- ABS-NET & GROSS clamp ----------------
def clamp_option_qty_abs(df_live: pd.DataFrame, tkr: str, side: str, q_req: int) -> int:
    gross, net = live_opt_gross_net(df_live)
    pos_t = int(df_live.loc[df_live["ticker"] == tkr, "position"].fillna(0).sum()) if tkr in df_live["ticker"].values else 0
    sgn = +1 if side == "BUY" else -1
    q_req = int(max(0, min(q_req, MAX_CT_PER_ORDER)))
    for q in range(q_req, -1, -1):
        new_net = net + sgn * q
        if abs(new_net) > OPT_NET_LIM:
            continue
        new_abs_t = abs(pos_t + sgn * q)
        new_gross = gross + (new_abs_t - abs(pos_t))
        if new_gross > OPT_GROSS_LIM:
            continue
        return q
    return 0


# ---------------- Rotation (free room if needed) ----------------
def build_rotation_plan(df_front: pd.DataFrame, S: float, tick: int, sigma_pricing: float,
                        target_free: int, meta: Dict[str, TickerInfo],
                        exclude: Optional[Set[str]] = None) -> List[Tuple[str, str, int]]:
    """Choose least-attractive existing positions to close, excluding protected tickers."""
    if target_free <= 0:
        return []
    exclude = exclude or set()
    items = []
    for _, r in df_front.iterrows():
        tkr = str(r.get("ticker", ""))
        if tkr in exclude:
            continue
        pos = int(r.get("position", 0) or 0)
        if pos == 0:
            continue
        info = ensure_info(meta, r, tpp_global, default_stop_global, exp_map_global)
        T = max(1e-8, (info.stop_tick - float(tick)) / TICKS_PER_YEAR)
        # "Keep" value: how much edge we'd surrender by closing this position.
        if pos < 0:
            keep, _ = edge_for_side(r, "SELL", S, T, sigma_pricing)
            close_side = "BUY"
        else:
            keep, _ = edge_for_side(r, "BUY", S, T, sigma_pricing)
            close_side = "SELL"
        items.append((keep, tkr, pos, close_side))
    # lower keep first (least valuable to keep)
    items.sort(key=lambda x: (x[0], abs(x[2])))
    plan = []
    freed = 0
    for keep, tkr, pos, close_side in items:
        if freed >= target_free:
            break
        q_here = min(abs(pos), args.max_close_per_leg, MAX_CT_PER_ORDER)
        if q_here <= 0:
            continue
        plan.append((tkr, close_side, q_here))
        freed += q_here
    return plan


# ---------------- ATM IV estimation (front expiry) ----------------
def implied_vol_bisect(is_call: bool, S: float, K: float, T: float, target_price: float,
                       lo: float = 0.03, hi: float = 2.0, tol: float = 1e-5, iters: int = 60) -> Optional[float]:
    if target_price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return None
    v_lo, v_hi = lo, hi
    p_lo = bs_price(is_call, S, K, T, v_lo, R)
    p_hi = bs_price(is_call, S, K, T, v_hi, R)
    if not (p_lo <= target_price <= p_hi):
        v_hi2 = min(5.0, hi * 2.0)
        p_hi2 = bs_price(is_call, S, K, T, v_hi2, R)
        if target_price > p_hi2:
            return None
        v_hi, p_hi = v_hi2, p_hi2
    for _ in range(iters):
        midv = 0.5 * (v_lo + v_hi)
        pm = bs_price(is_call, S, K, T, midv, R)
        if abs(pm - target_price) < tol:
            return midv
        if pm < target_price:
            v_lo = midv
        else:
            v_hi = midv
    return 0.5 * (v_lo + v_hi)


def estimate_atm_iv(front_df: pd.DataFrame, S: float, tick: int) -> Optional[float]:
    if front_df is None or len(front_df) == 0 or S <= 0:
        return None
    best_call = None
    best_put = None
    best_dc = 1e9
    best_dp = 1e9
    for _, r in front_df.iterrows():
        flag = option_flag(r)
        if flag not in ("c", "p"):
            continue
        K = strike_from_row(r)
        if K is None:
            continue
        dK = abs((K - S) / max(1e-9, S))
        if flag == "c" and dK < best_dc:
            best_dc = dK
            best_call = r
        elif flag == "p" and dK < best_dp:
            best_dp = dK
            best_put = r
    ivs = []
    for r in [best_call, best_put]:
        if r is None:
            continue
        info = ensure_info({}, r, tpp_global, default_stop_global, exp_map_global)
        T = max(1e-8, (info.stop_tick - float(tick)) / TICKS_PER_YEAR)
        mpx = mid(best_bid(r), best_ask(r), r.get("last"))
        if mpx is None:
            continue
        is_call = (option_flag(r) == "c")
        iv = implied_vol_bisect(is_call, S, info.K, T, mpx)
        if iv is not None:
            ivs.append(iv)
    if not ivs:
        return None
    return float(sum(ivs) / len(ivs))


# ---------------- Candidate building ----------------
def build_candidates_from_snapshot(front_snap: pd.DataFrame, meta: Dict[str, TickerInfo], S_snap: float,
                                   tick_snap: int, sig_trade_snap: float, sig_hedge_snap: float,
                                   exclude: Optional[Set[str]] = None) -> Tuple[List[tuple], List[dict]]:
    """Returns (rows, snap_rows_for_debug). 'exclude' tickers are ignored as candidates."""
    rows = []
    snap_rows = []
    exclude = exclude or set()
    for _, row in front_snap.iterrows():
        tkr = str(row["ticker"])
        if tkr in exclude:
            # still include in snapshot (selected False)
            info_tmp = ensure_info(meta, row, tpp_global, default_stop_global, exp_map_global)
            T_tmp = max(1e-8, (info_tmp.stop_tick - float(tick_snap)) / TICKS_PER_YEAR)
            d_tmp = d_per_ct_from_info(info_tmp, S_snap, tick_snap, sig_hedge_snap)
            e_sell_tmp, _ = edge_for_side(row, "SELL", S_snap, T_tmp, sig_trade_snap)
            e_buy_tmp, _ = edge_for_side(row, "BUY", S_snap, T_tmp, sig_trade_snap)
            snap_rows.append({
                "ticker": tkr, "K": info_tmp.K, "T": T_tmp,
                "moneyness": info_tmp.K / max(1e-9, S_snap),
                "sigma_pr": sig_trade_snap, "sigma_h": sig_hedge_snap,
                "edge_sell": e_sell_tmp, "edge_buy": e_buy_tmp,
                "d_ct": d_tmp, "selected": False
            })
            continue
        flag = option_flag(row)
        if flag not in ("c", "p"):
            continue
        info = ensure_info(meta, row, tpp_global, default_stop_global, exp_map_global)
        K = info.K
        mny = K / max(1e-9, S_snap)
        if mny < args.moneyness_min or mny > args.moneyness_max:
            continue
        T = max(1e-8, (info.stop_tick - float(tick_snap)) / TICKS_PER_YEAR)

        # Spread sanity filter
        if not spread_ratio_ok(row, S_snap, T, sig_trade_snap, args.max_spread_pct):
            # keep in snapshot for transparency
            e_sell_tmp, _ = edge_for_side(row, "SELL", S_snap, T, sig_trade_snap)
            e_buy_tmp, _ = edge_for_side(row, "BUY", S_snap, T, sig_trade_snap)
            d_tmp = d_per_ct_from_info(info, S_snap, tick_snap, sig_hedge_snap)
            snap_rows.append({
                "ticker": tkr, "K": K, "T": T, "moneyness": mny,
                "sigma_pr": sig_trade_snap, "sigma_h": sig_hedge_snap,
                "edge_sell": e_sell_tmp, "edge_buy": e_buy_tmp,
                "d_ct": d_tmp, "selected": False
            })
            continue

        e_sell, _ = edge_for_side(row, "SELL", S_snap, T, sig_trade_snap)
        e_buy, _ = edge_for_side(row, "BUY", S_snap, T, sig_trade_snap)
        d_ct = d_per_ct_from_info(info, S_snap, tick_snap, sig_hedge_snap)
        if max(e_sell, e_buy) < args.edge_min_per_ct or abs(d_ct) < 1e-6:
            snap_rows.append({
                "ticker": tkr, "K": K, "T": T, "moneyness": mny,
                "sigma_pr": sig_trade_snap, "sigma_h": sig_hedge_snap,
                "edge_sell": e_sell, "edge_buy": e_buy, "d_ct": d_ct,
                "selected": False
            })
            continue

        side = "SELL" if e_sell >= e_buy else "BUY"
        edge = max(e_sell, e_buy)
        ev_per_delta = edge / max(1.0, abs(d_ct))
        rows.append((ev_per_delta, edge, side, tkr, d_ct, e_sell, e_buy, K, T, mny, sig_trade_snap, sig_hedge_snap))
        snap_rows.append({
            "ticker": tkr, "K": K, "T": T, "moneyness": mny,
            "sigma_pr": sig_trade_snap, "sigma_h": sig_hedge_snap,
            "edge_sell": e_sell, "edge_buy": e_buy,
            "d_ct": d_ct,
            "ev_per_delta": ev_per_delta, "selected": True,
            "side": side, "edge": edge
        })

    rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return rows, snap_rows


# ---------------- Allocation & trading (with snapshot & soft-atomic) ----------------
last_rotated_tick: Dict[str, int] = {}


def allocate_with_snapshot(front_snap: pd.DataFrame, meta: Dict[str, TickerInfo], S_snap: float, tick_snap: int,
                           sig_trade_snap: float, sig_hedge_snap: float):
    global DBG, last_rotated_tick

    # Exclude recently rotated tickers (anti-churn cooldown)
    excl = {t for t, tck in last_rotated_tick.items() if (tick_snap - tck) < args.anti_churn_cooldown_ticks}

    # Build initial candidates on FROZEN data
    rows, snap_rows = build_candidates_from_snapshot(
        front_snap, meta, S_snap, tick_snap, sig_trade_snap, sig_hedge_snap, exclude=excl
    )
    if DBG is not None:
        DBG["front_chain_snapshot"] = snap_rows
    if not rows:
        return

    # Near net wall -> prefer net-reducing trades first
    df_live = get_securities_df()
    _, net_live = live_opt_gross_net(df_live)
    if abs(net_live) >= args.near_wall_thresh:
        toward_zero = []
        other = []
        for r in rows:
            _, _, side, _, _, *_ = r
            if (net_live > 0 and side == "SELL") or (net_live < 0 and side == "BUY"):
                toward_zero.append(r)
            else:
                other.append(r)
        rows = toward_zero + other

    rows = rows[:max(1, int(args.top_n_per_pass))]

    # Record candidates
    if DBG is not None:
        DBG["allocation"]["candidates"] = [
            {
                "ticker": tkr, "side": side, "edge": edge, "ev_per_delta": evpd, "d_ct": dct,
                "edge_sell": es, "edge_buy": eb, "K": K, "T": T, "moneyness": mny,
                "sigma_pr": sigpr, "sigma_h": sigh
            }
            for (evpd, edge, side, tkr, dct, es, eb, K, T, mny, sigpr, sigh) in rows
        ]

    # ---------- Capacity pre-check across all candidates ----------
    rotation_needed = False
    protected = {tkr for (_, _, _, tkr, *_ ) in rows}
    q_pre_map = {}
    df_live = get_securities_df()
    for _, _, side, tkr, *_ in rows:
        q_pre = clamp_option_qty_abs(df_live, tkr, side, MAX_CT_PER_ORDER)
        q_pre_map[(tkr, side)] = q_pre
        if q_pre <= 0:
            rotation_needed = True

    # If net delta has drifted beyond the safe band since we built candidates, abort allocation
    # This prevents us from placing option trades while carrying material ETF exposure.
    try:
        delta_snapshot = delta_from_df(df_live, S_snap, tick_snap, sig_hedge_snap, meta)
        if DBG is not None:
            DBG.setdefault("allocation", {})["preflight_delta"] = delta_snapshot
        if abs(delta_snapshot) > args.hedge_band_shares:
            if DBG is not None:
                DBG.setdefault("allocation", {})["aborted"] = "delta_out_of_band_before_allocation"
            return
    except Exception:
        # on error, be conservative and abort
        return

    # ---------- One-shot rotation (exclude protected), then rebuild candidates once ----------
    rotation_done = False
    touched: Set[str] = set()
    if rotation_needed:
        front_now = front_snap.merge(df_live[["ticker", "position"]], on="ticker", how="left")
        plan = build_rotation_plan(front_now, S_snap, tick_snap, sig_trade_snap, args.rotation_block, meta,
                                   exclude=protected)
        if DBG is not None:
            DBG["rotation_plan"] = [{"ticker": a, "close_side": b, "qty": c} for (a, b, c) in plan]

        for rtkr, rside, rq in plan:
            prev = int(df_live.loc[df_live["ticker"] == rtkr, "position"].fillna(0).sum()) \
                if rtkr in df_live["ticker"].values else 0
            ok, _ = post_order(rtkr, rside, rq, order_type="MARKET", ctx="ROTATION")
            if ok:
                _ = wait_for_pos_change(rtkr, prev)
                touched.add(rtkr)

        # update anti-churn memory for all rotated tickers
        if touched:
            for tkr in touched:
                last_rotated_tick[tkr] = tick_snap
            rotation_done = True

        # Rebuild candidate set after rotation (still frozen quotes/sigmas),
        # excluding any ticker we just rotated (and still respecting cooldown)
        df_live = get_securities_df()
        excl2 = excl.union(touched)
        rows, _ = build_candidates_from_snapshot(
            front_snap, meta, S_snap, tick_snap, sig_trade_snap, sig_hedge_snap, exclude=excl2
        )
        if not rows:
            return

        # Near net wall ordering again, then cap N
        _, net_live = live_opt_gross_net(df_live)
        if abs(net_live) >= args.near_wall_thresh:
            toward_zero = []
            other = []
            for r in rows:
                _, _, side, _, _, *_ = r
                if (net_live > 0 and side == "SELL") or (net_live < 0 and side == "BUY"):
                    toward_zero.append(r)
                else:
                    other.append(r)
            rows = toward_zero + other
        rows = rows[:max(1, int(args.top_n_per_pass))]

        # Replace debug candidates with the post-rotation ones (clear churn)
        if DBG is not None:
            DBG["allocation"]["candidates"] = [
                {
                    "ticker": tkr, "side": side, "edge": edge, "ev_per_delta": evpd, "d_ct": dct,
                    "edge_sell": es, "edge_buy": eb, "K": K, "T": T, "moneyness": mny,
                    "sigma_pr": sigpr, "sigma_h": sigh
                }
                for (evpd, edge, side, tkr, dct, es, eb, K, T, mny, sigpr, sigh) in rows
            ]

    # ---------- Soft-atomic preflight re-check ----------
    df_fresh = get_securities_df()
    fresh_map = {str(r["ticker"]): r for _, r in df_fresh.iterrows()}

    def recheck_edge_ok(tkr: str, side: str, K: float, T: float, sigma_pr: float) -> bool:
        r = fresh_map.get(tkr)
        if r is None:
            return False
        e, _ = edge_for_side(r, side, S_snap, T, sigma_pr)
        return e >= args.edge_min_per_ct

    all_ok = True
    for _, edge, side, tkr, d_ct, es, eb, K, T, mny, sigpr, sigh in rows:
        if not recheck_edge_ok(tkr, side, K, T, sigpr):
            all_ok = False
            break
    if not all_ok:
        return

    # ---------- Execute batch sequentially (best-effort atomicity) ----------
    # We do NOT run another rotation here; if a candidate still clamps to 0, we skip it.
    for evpd, edge, side, tkr, d_ct, es, eb, K, T, mny, sigpr, sigh in rows:
        df_live = get_securities_df()

        # Anti-churn skip (tickers rotated earlier this tick or still in cooldown)
        if tkr in last_rotated_tick and (tick_snap - last_rotated_tick[tkr]) < args.anti_churn_cooldown_ticks:
            continue

        filled = 0
        while filled < 300:  # cap sequential fills at 300
            # refresh live state each iteration
            df_live = get_securities_df()
            q = clamp_option_qty_abs(df_live, tkr, side, MAX_CT_PER_ORDER)
            if q <= 0:
                break

            # Re-check delta immediately before placing each option order — abort if out-of-band.
            # This is our last safety: do not place option trades if the ETF/options delta moved outside
            # the safe band since preflight.
            try:
                post_delta = delta_from_df(df_live, S_snap, tick_snap, sig_hedge_snap, meta)
                if DBG is not None:
                    DBG.setdefault("allocation", {}).setdefault("pre_order_delta", []).append({"ticker": tkr, "delta": post_delta})
                if abs(post_delta) > args.hedge_band_shares:
                    if DBG is not None:
                        DBG.setdefault("allocation", {})["aborted_order"] = {"ticker": tkr, "reason": "delta_out_of_band"}
                    return
            except Exception:
                return

            prev_pos = int(df_live.loc[df_live["ticker"] == tkr, "position"].fillna(0).sum()) \
                if tkr in df_live["ticker"].values else 0
            ok, _ = post_order(tkr, side, q, order_type="MARKET", ctx="ALLOCATE")
            if not ok:
                q2 = clamp_option_qty_abs(df_live, tkr, side, max(1, q // 2))
                if q2 <= 0:
                    break
                ok, _ = post_order(tkr, side, q2, order_type="MARKET", ctx="ALLOCATE_DOWNSIZE")
                if not ok:
                    break
                q = q2
            _ = wait_for_pos_change(tkr, prev_pos)
            filled += q

            if DBG is not None:
                DBG["allocation"]["executed"].append({
                    "ticker": tkr, "side": side, "qty": q,
                    "ev_per_delta": evpd, "edge": edge, "d_ct": d_ct,
                    "K": K, "T": T, "moneyness": mny,
                    "sigma_pr": sigpr, "sigma_h": sigh
                })


# --- new routine: close stale positions ---
def close_stale_positions(df_live, S, tick, sig_trade, meta):
    for _, row in df_live.iterrows():
        if not is_option_row(row):
            continue
        pos = int(row.get("position", 0) or 0)
        if pos == 0:
            continue
        info = ensure_info(meta, row, tpp_global, default_stop_global, exp_map_global)
        T = time_to_years(info.stop_tick, tick)
        e_sell, _ = edge_for_side(row, "SELL", S, T, sig_trade)
        e_buy, _  = edge_for_side(row, "BUY",  S, T, sig_trade)
        edge = max(e_sell, e_buy)
        if edge < 1.0:
            side = "SELL" if pos > 0 else "BUY"
            qty = min(abs(pos), MAX_CT_PER_ORDER)
            post_order(row["ticker"], side, qty, "MARKET", ctx="CLOSE_STALE")

# ---------------- Front expiry helper ----------------
def front_expiry_df(df_opts: pd.DataFrame, tick: int, tpp: int, default_stop: int,
                    exp_map: Dict[str, int]) -> pd.DataFrame:
    tmp = df_opts.copy()
    tmp["STOP_TICK"] = tmp.apply(lambda r: expiry_tick_from_row(r, tpp, default_stop, exp_map), axis=1)
    fut = tmp.loc[tmp["STOP_TICK"] > int(tick)]
    if len(fut) == 0:
        return pd.DataFrame(columns=df_opts.columns)
    min_stop = int(fut["STOP_TICK"].min())
    return fut.loc[fut["STOP_TICK"] == min_stop].copy()


# ---------------- Globals for helpers ----------------
exp_map_global: Dict[str, int] = {}
tpp_global: int = TICKS_PER_DAY
default_stop_global: int = TICKS_PER_DAY * 5
sig_global: SigmaState = SigmaState()

# per-tick action guards
LAST_ALLOC_TICK: Optional[int] = None
LAST_HEDGE_TICK: Optional[int] = None


# ---------------- Main session ----------------
def session():
    global CURRENT_TICK, DBG, exp_map_global, tpp_global, default_stop_global, sig_global
    global LAST_ALLOC_TICK, LAST_HEDGE_TICK

    sec0 = get_securities_df()
    exp_map: Dict[str, int] = {}
    if "ticker" in sec0.columns and "stop_period" in sec0.columns:
        for _, row in sec0.iterrows():
            tk = str(row["ticker"])
            sp = row.get("stop_period", None)
            try:
                if pd.notna(sp):
                    exp_map[tk] = int(sp)
            except:
                pass
    exp_map_global = exp_map
    sig_global = SigmaState()

    df = get_securities_df()
    case = GET("/case").json()
    tick = int(case["tick"])
    tpp = int(case.get("ticks_per_period", TICKS_PER_DAY))
    period = int(case.get("period", 1))
    default_stop = period * tpp
    tpp_global = tpp
    default_stop_global = default_stop

    # Metadata cache
    meta: Dict[str, TickerInfo] = {}
    for _, row in df.iterrows():
        if is_option_row(row):
            ensure_info(meta, row, tpp, default_stop, exp_map)

    seen_news = set()

    while not shutdown:
        case = GET("/case").json()
        tick = int(case["tick"])
        CURRENT_TICK = tick

        # emit debug at most once per target tick
        if debug_on_tick(tick):
            dbg_init(tick)
            DBG["case"] = {
                "tick": tick,
                "period": int(case.get("period", 1)),
                "ticks_per_period": int(case.get("ticks_per_period", TICKS_PER_DAY)),
                "default_stop_tick": int(default_stop_global)
            }
        else:
            DBG = None

        tpp = int(case.get("ticks_per_period", TICKS_PER_DAY))
        period = int(case.get("period", 1))
        default_stop = period * tpp
        tpp_global = tpp
        default_stop_global = default_stop

        week = week_index_from_tick(tick, tpp_global)
        sig_global.maybe_roll(week)

        # News (incremental)
        try:
            news = GET("/news").json()
            fresh = []
            for it in news:
                nid = it.get("id") or (it.get("time"), it.get("headline"))
                if nid in seen_news:
                    continue
                seen_news.add(nid)
                fresh.append(it)
            if fresh:
                sig_global.parse_news(fresh)
        except Exception:
            pass

        # Refresh market
        df = get_securities_df()

        # Underlying price (snapshot)
        try:
            u = df.loc[df["ticker"] == ETF].iloc[0]
            S = mid(u.get("bid"), u.get("ask"), u.get("last")) or float(u.get("last") or 0.0)
        except Exception:
            S = 0.0

        # Limits / positions / state for debug
        if DBG is not None:
            gross_live, net_live = live_opt_gross_net(df)
            etf_live = live_etf_pos(df)
            DBG["limits"] = {
                "opt_gross_lim": OPT_GROSS_LIM,
                "opt_net_lim": OPT_NET_LIM,
                "etf_net_wall": ETF_NET_LIM,
                "etf_max_order": ETF_MAX_ORDER,
                "gross_live": gross_live,
                "net_live": net_live
            }
            DBG["underlying"] = {"S": S, "ETF_position": etf_live}
            DBG["sigma_state"].update({
                "sigma_trade": sig_global.sigma_trade,
                "sigma_hedge": sig_global.sigma_hedge,
                "next_range": sig_global.next_range
            })
            if sig_global.sigma_trade is not None:
                Δ_trade = delta_from_df(df, S, tick, sig_global.sigma_trade, meta, breakdown_out=None)
            else:
                Δ_trade = None
            DBG["delta"]["trade_sigma"] = sig_global.sigma_trade
            DBG["delta"]["total_trade_sigma"] = Δ_trade

        # Options universe & front chain (snapshot)
        opts = df.loc[df.apply(is_option_row, axis=1)].copy()
        front = front_expiry_df(opts, tick, tpp, default_stop, exp_map) if len(opts) else pd.DataFrame()

        # Update hedging σ from front ATM IV (clamped, once per tick)
        iv_atm = None
        if len(front):
            iv_atm = estimate_atm_iv(front, S, tick)
        sig_global.update_sigma_hedge(
            implied_atm=iv_atm, tick=tick, alpha=args.hedge_sigma_alpha,
            clamp_abs=args.hedge_sigma_clamp_abs, vmin=args.hedge_sigma_min, vmax=args.hedge_sigma_max
        )
        if DBG is not None:
            DBG["atm_iv_estimate"] = iv_atm

        # ---------------- Frozen snapshot for this tick ----------------
        S_snap = S
        sig_trade_snap = sig_global.sigma_trade
        sig_hedge_snap = sig_global.sigma_hedge
        front_snap = front.copy()

        # ------------- Δ-first pre-hedge BEFORE any rotation/allocation -------------
        # Trigger hedging whenever we are outside the safe band. This ensures we do not
        # execute option trades while carrying material ETF exposure. We keep the single-hedge-per-tick
        # invariant by checking LAST_HEDGE_TICK.
        def do_single_hedge(now_df: pd.DataFrame, S_snap: float, tick_snap: int, sigma_h: float, ctx: str = "HEDGE"):
            df_live = now_df
            breakdown = []
            Δ = delta_from_df(df_live, S_snap, tick_snap, sigma_h, meta, breakdown_out=breakdown)
            if DBG is not None:
                DBG["delta"]["hedge_sigma"] = sigma_h
                DBG["delta"]["breakdown"] = breakdown
                DBG["delta"]["total_before"] = Δ
            band = dynamic_hedge_band(sigma_h)
            if abs(Δ) <= band:
                return False  # no hedge taken

            need = -int(round(Δ))
            # try to bring delta to zero, but respect per-tick and per-order caps
            max_step = min(abs(need), args.hedge_max_per_tick, ETF_MAX_ORDER)
            step = int(math.copysign(max_step, need))

            etf_live = live_etf_pos(df_live)
            # respect hard ETF wall: do not increase magnitude beyond ETF_NET_LIM
            if etf_live != 0 and abs(etf_live + step) > ETF_NET_LIM and abs(etf_live) < abs(etf_live + step):
                room = max(0, ETF_NET_LIM - abs(etf_live))
                step = int(math.copysign(min(abs(step), room), step))
            if step == 0:
                return False

            act = "BUY" if step > 0 else "SELL"
            ok, _ = post_order(ETF, act, abs(step), order_type="MARKET", ctx=ctx)
            if ok:
                prev = etf_live
                _ = wait_for_pos_change(ETF, prev)
                df_live2 = get_securities_df()
                Δ_after = delta_from_df(df_live2, S_snap, tick_snap, sigma_h, meta)
                if DBG is not None:
                    DBG["hedge_steps"].append({"action": act, "qty": abs(step),
                                               "etf_after": live_etf_pos(df_live2), "Δ_after": Δ_after})
                    DBG["delta"]["total_after"] = Δ_after
                return True
            return False

        # Always check delta before allocation/rotation and hedge if outside the band.
        if LAST_HEDGE_TICK != tick and sig_hedge_snap is not None:
            Δ_now = delta_from_df(df, S_snap, tick, sig_hedge_snap, meta)
            # Trigger pre-hedge if outside the small safe band. This prevents fines for being unhedged.
            if abs(Δ_now) > args.hedge_band_shares:
                did = do_single_hedge(df, S_snap, tick, sig_hedge_snap, ctx="HEDGE_PRE_DELTA_CHECK")
                if did:
                    LAST_HEDGE_TICK = tick  # consume the one hedge for this tick

        # Trading (only if we have pricing sigma and a front chain) — ONCE per tick
        if sig_trade_snap is not None and S_snap > 0 and len(front_snap) and LAST_ALLOC_TICK != tick:
            allocate_with_snapshot(front_snap, meta, S_snap, tick, sig_trade_snap, sig_hedge_snap)
            LAST_ALLOC_TICK = tick

        # Post-allocation hedge (only if we didn't already pre-hedge)
        if LAST_HEDGE_TICK != tick and sig_hedge_snap is not None:
            did = do_single_hedge(get_securities_df(), S_snap, tick, sig_hedge_snap, ctx="HEDGE")
            if did:
                LAST_HEDGE_TICK = tick

        # Close stale options each tick
        df_live2 = get_securities_df()
        close_stale_positions(df_live2, S_snap, tick, sig_trade_snap, meta)

        # Emit debug (once)
        if DBG is not None:
            dbg_emit_if_needed()

        time.sleep(args.cooldown)


# ---------------- Runner ----------------
if __name__ == "__main__":
    try:
        while not shutdown:
            try:
                session()
            except SimulationInactive:
                time.sleep(5.0)
            except Exception as e:
                if (CURRENT_TICK in DEBUG_TICKS) and (CURRENT_TICK not in DUMPED_TICKS):
                    print("[FATAL]", repr(e))
                time.sleep(1.0)
    except SystemExit:
        pass

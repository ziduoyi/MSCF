"""
RIT Market Simulator — Algorithmic ETF Arbitrage (Improved Baseline)
- Dynamic edge calculation (depth-aware)
- Hybrid execution (limit vs market)
- Risk-aware (ETF counts double)
- Tender profitability check
- Cancel/replace stale limit orders
- Robust API handling
"""

from __future__ import annotations
import time
import requests
from typing import Dict, List, Tuple, Optional

# ===================== CONFIG =====================

API = "http://localhost:9999/v1"
API_KEY = "Rotman"                       # confirm with your server
HDRS = {"X-API-Key": API_KEY}            # capitalization matters

# Instruments
CAD, USD, BULL, BEAR, RITC = "CAD", "USD", "BULL", "BEAR", "RITC"

# Fees / rebates (per share)
FEE_TAKER = 0.02     # MARKET or crossing LIMIT (take liquidity)
REBATE_MAKER = 0.01  # resting LIMIT that gets hit (provide liquidity)

# Hard limits (competition rules)
MAX_SIZE_EQUITY = 10_000     # per order for BULL/BEAR/RITC
MAX_SIZE_FX     = 10_000_000
MAX_GROSS       = 300_000    # gross exposure cap
MAX_NET_POS     = 200_000     # net exposure cap (ETF counts double)
pending_triplets: List[List[Tuple[str, str, int, int]]] = []

# Strategy parameters
PARAMS = dict(
    loop_sleep_s       = 0.5,     # faster loop than baseline
    max_depth_levels   = 100,     # depth levels to use
    maker_edge_og      = 0.5,
    taker_edge_og      = 0.10,
    edge_mult          = 1.0,
    mult_cap           = 2.0,
    hedge_self_ration  = 0.5,     # portion of tender to self-hedge (rest basket hedge)
    hedge_basket_ratio = 0.3,     # portion of tender to hedge with basket (rest self-hedge)
    maker_edge_thresh  = 0.10,    # edge threshold for limit orders
    taker_edge_thresh  = 0.20,    # edge threshold for market orders
    limit_extras       = 0.00,    # extra price offset for limits
    edge_decay_factor  = 0.5,     # smaller edges → smaller trades
    min_child_qty      = 20,
    max_child_qty      = 10_000,  # ≤ per-order cap
    tender_edge        = 0.15,     # min edge to accept tender
    cancel_before_new  = True,     # cancel stale limits each loop
    log_heartbeats     = False,
    # Net-hedge settings
    net_hedge_trigger_frac = 0.15,   # fraction of MAX_NET_POS considered 'quite significant'
    net_hedge_min_coverage = 0.6,    # if open limits cover less than this fraction, add more
    net_hedge_order_price_slack = 0.0, # price offset for limit hedges (0 means at top-of-book)
    # Transformer quick-path settings
    transformer_enabled = True,
    transformer_edge_mult = 2.0,
    near_capacity_frac = 0.95,
    transformer_max_try_qty = 5000,
)

# ===================== SESSION / API HELPERS =====================

s = requests.Session()
s.headers.update(HDRS)
s.timeout = 1.5  # seconds

def _rate_limit_sleep(resp, default=0.2):
    """Sleep ONLY when rate-limited. Uses Retry-After header or JSON {'wait': s}."""
    secs: Optional[float] = None
    try:
        secs = float(resp.headers.get("Retry-After", ""))
    except Exception:
        secs = None
    if secs is None:
        try:
            j = resp.json()
            if isinstance(j, dict) and "wait" in j:
                secs = float(j["wait"])
        except Exception:
            pass
    if secs is None:
        secs = default
    time.sleep(max(0.0, secs))

def _get(url: str, **params):
    for _ in range(6):
        try:
            r = s.get(url, params=params, timeout=1.5)
            if r.status_code == 429:
                _rate_limit_sleep(r)
                continue
            if r.ok:
                return r.json()
            if 500 <= r.status_code < 600:
                continue  # retry transient server errors (no sleep)
            break        # other 4xx: don't retry
        except requests.RequestException:
            continue      # quick retry, no sleep
    raise RuntimeError(f"GET failed: {url} {params}")

def _post(url: str, **params):
    for _ in range(6):
        try:
            r = s.post(url, params=params, timeout=1.5)
            if r.status_code == 429:
                _rate_limit_sleep(r)
                continue
            if r.ok:
                return r.json() if "application/json" in r.headers.get("Content-Type","") else {"ok": True}
            if 500 <= r.status_code < 600:
                continue  # retry transient server errors (no sleep)
            break        # other 4xx: don't retry
        except requests.RequestException:
            continue      # quick retry, no sleep
    return None

def _delete(url: str):
    try:
        r = s.delete(url, timeout=1.5)
        return r.ok
    except requests.RequestException:
        return False

# ===================== DATA ACCESS =====================

def get_tick_status() -> Tuple[int, str]:
    j = _get(f"{API}/case")
    return int(j["tick"]), j["status"]

def get_book(ticker: str) -> Dict:
    return _get(f"{API}/securities/book", ticker=ticker)

def top_of_book(ticker: str) -> Tuple[float, float]:
    book = get_book(ticker)
    bid = float(book["bids"][0]["price"]) if book["bids"] else 0.0
    ask = float(book["asks"][0]["price"]) if book["asks"] else 1e12
    return bid, ask

def qt_of_top(ticker: str) -> Tuple[int, int]:
    book = get_book(ticker)
    bid = int(book["bids"][0]["quantity"]) if book["bids"] else 0
    ask = int(book["asks"][0]["quantity"]) if book["asks"] else 0
    return bid, ask

def executable_value(side: str, ticker: str, qty: int, levels: int) -> Tuple[float, int]:
    """
    Depth-aware executable cost/value.
    side='BUY' => lift asks
    side='SELL' => hit bids
    Returns: total cash spent/received, and filled qty
    """
    book = get_book(ticker)
    ladder = book["asks"] if side == "BUY" else book["bids"]
    total, filled = 0.0, 0
    for lvl in ladder[:min(levels, len(ladder))]:
        px = float(lvl["price"])
        sz = int(lvl["quantity"])
        take = min(qty - filled, sz)
        if take <= 0:
            break
        total += take * px
        filled += take
    return total, filled

def positions_map() -> Dict[str,int]:
    secs = _get(f"{API}/securities")
    out = {p["ticker"]: int(p.get("position",0)) for p in secs}
    for k in (BULL, BEAR, RITC, USD, CAD):
        out.setdefault(k, 0)
    return out

def list_open_orders() -> List[Dict]:
    return _get(f"{API}/orders", status="OPEN")

def cancel_all_limits():
    for o in list_open_orders():
        if o.get("type") == "LIMIT" and o.get("status") == "OPEN":
            _delete(f"{API}/orders/{o['order_id']}")

def get_order(order_id: int) -> Dict:
    return _get(f"{API}/orders/{order_id}")

def net_position() -> int:
    """Return the net exposure counting ETF double as in gross/net definitions."""
    pos = positions_map()
    return pos[BULL] + pos[BEAR] + (pos[RITC] * 2)

def open_limit_coverage() -> Dict[str,int]:
    """
    Inspect open LIMIT orders and compute how much of net exposure they would cover.
    Returns dict with keys: 'buy_coverage' (amount of net that would be reduced by BUY limits),
    'sell_coverage' (amount of net that would be reduced by SELL limits).
    Note: BUY limits increase long exposure when filled; to reduce net if we're net short we want BUY limits,
    and vice versa.
    """
    buys = 0
    sells = 0
    for o in list_open_orders():
        if o.get("type") != "LIMIT":
            continue
        tk = o.get("ticker")
        act = o.get("action")
        q = int(o.get("quantity", 0)) - int(o.get("quantity_filled", 0))
        if q <= 0:
            continue
        # convert instrument quantities to net impact (ETF counts double)
        mult = 2 if tk == RITC else 1
        if act == "BUY":
            buys += q * mult
        else:
            sells += q * mult
    return {"buy_coverage": buys, "sell_coverage": sells}

def place_net_limit_hedges():
    """
    If net exposure is significant and outstanding open limit coverage is insufficient,
    place additional limit orders to hedge the remaining net exposure.
    """
    net = net_position()
    trigger = int(PARAMS.get("net_hedge_trigger_frac", 0.15) * MAX_NET_POS)
    if abs(net) < trigger:
        return False

    cov = open_limit_coverage()
    buy_cov = cov["buy_coverage"]
    sell_cov = cov["sell_coverage"]

    # If net > 0 we're net long — need SELL coverage to reduce net
    if net > 0:
        needed = net - sell_cov
        if needed <= 0:
            return False
        # If coverage fraction already sufficient, skip
        frac = sell_cov / max(1, net)
        if frac >= PARAMS.get("net_hedge_min_coverage", 0.6):
            return False
        # place one or several limit orders to sell to cover remaining net
        # We'll place at top-of-book bid to be more aggressive
        bid, _ask = top_of_book(BULL)
        b_price = bid + PARAMS.get("net_hedge_order_price_slack", 0.0)
        bid_be, _ask_be = top_of_book(BEAR)
        be_price = bid_be + PARAMS.get("net_hedge_order_price_slack", 0.0)

        # split needed across BULL and BEAR roughly equally (ETF counts double)
        per_leg = max(1, int((needed // 2)))
        per_leg = min(per_leg, PARAMS.get("max_child_qty", 10000))

        # respect risk
        if not risk_ok(-per_leg, -per_leg, +0):
            per_leg //= 2
            if per_leg <= 0:
                return False

        place_limit(BULL, "SELL", per_leg, b_price)
        place_limit(BEAR, "SELL", per_leg, be_price)
        return True

    else:
        # net < 0 => net short => need BUY coverage
        needed = -net - buy_cov
        if needed <= 0:
            return False
        frac = buy_cov / max(1, -net)
        if frac >= PARAMS.get("net_hedge_min_coverage", 0.6):
            return False

        _bid, ask = top_of_book(BULL)
        b_price = ask - PARAMS.get("net_hedge_order_price_slack", 0.0)
        _bid_be, ask_be = top_of_book(BEAR)
        be_price = ask_be - PARAMS.get("net_hedge_order_price_slack", 0.0)

        per_leg = max(1, int((needed // 2)))
        per_leg = min(per_leg, PARAMS.get("max_child_qty", 10000))

        if not risk_ok(+per_leg, +per_leg, 0):
            per_leg //= 2
            if per_leg <= 0:
                return False

        place_limit(BULL, "BUY", per_leg, b_price)
        place_limit(BEAR, "BUY", per_leg, be_price)
        return True

# ===================== RISK =====================

def get_gross():
    pos = positions_map()
    gross = abs(pos[BULL]) + abs(pos[BEAR]) + abs(pos[RITC])*2
    return gross

def gross_and_net(pos: Dict[str,int]) -> Tuple[int,int]:
    # ETF counts double toward both gross and net
    gross = abs(pos[BULL]) + abs(pos[BEAR]) + abs(pos[RITC])*2
    net   = pos[BULL] + pos[BEAR] + (pos[RITC]*2)
    return gross, net

def risk_ok(add_bull=0, add_bear=0, add_ritc=0) -> bool:
    pos = positions_map()
    pos[BULL] += add_bull
    pos[BEAR] += add_bear
    pos[RITC] += add_ritc
    gross, net = gross_and_net(pos)
    return (gross <= MAX_GROSS) and (-MAX_NET_POS <= net <= MAX_NET_POS)

# ===================== ORDERS =====================

def place_market(ticker: str, action: str, qty: int):
    """
    Split equity orders into <= MAX_SIZE_EQUITY clips. Avoid double-sending.
    """
    if qty <= 0:
        return None
    if ticker in (USD, CAD):
        return _post(f"{API}/orders", ticker=ticker, type="MARKET", quantity=qty, action=action)

    # Split loop for equities
    remaining = int(qty)
    last_resp = None
    while remaining > 0:
        clip = min(remaining, MAX_SIZE_EQUITY)
        last_resp = _post(f"{API}/orders", ticker=ticker, type="MARKET", quantity=clip, action=action)
        remaining -= clip
    return last_resp

def place_limit(ticker: str, action: str, qty: int, price: float):
    qty = int(max(0, min(qty, MAX_SIZE_EQUITY)))
    if qty == 0:
        return None
    return _post(f"{API}/orders", ticker=ticker, type="LIMIT", quantity=qty, price=price, action=action)

def place_limit_triplet(bull_params, bear_params, ritc_params):
    """
    Place 3 limit orders together and track them as a triplet.
    bull_params = ("SELL", qty, price)
    bear_params = ("SELL", qty, price)
    ritc_params = ("BUY", qty, price)
    """
    bull_resp = place_limit(BULL, bull_params[0], bull_params[1], bull_params[2])
    bear_resp = place_limit(BEAR, bear_params[0], bear_params[1], bear_params[2])
    ritc_resp = place_limit(RITC, ritc_params[0], ritc_params[1], ritc_params[2])

    if bull_resp and bear_resp and ritc_resp:
        pending_triplets.append([
            (BULL, bull_params[0], bull_params[1], bull_resp["order_id"]),
            (BEAR, bear_params[0], bear_params[1], bear_resp["order_id"]),
            (RITC, ritc_params[0], ritc_params[1], ritc_resp["order_id"]),
        ])

def check_and_hedge_triplets():
    """
    Monitor all triplets; if any leg fills, bring the other two up to the same filled qty.
    (This keeps legs matched; it is not a separate hedge.)
    """
    if not pending_triplets:
        return

    for triplet in pending_triplets:
        quants = [
            get_order(triplet[0][3])["quantity_filled"],
            get_order(triplet[1][3])["quantity_filled"],
            get_order(triplet[2][3])["quantity_filled"],
        ]
        target = max(quants)
        if target <= 0:
            continue
        for i, (tk, act, _qty, oid) in enumerate(triplet):
            need = target - quants[i]
            if need > 0:
                place_market(tk, act, need)

# ===================== TENDERS =====================

def get_tenders() -> List[Dict]:
    return _get(f"{API}/tenders")

def ritc_net():
    pos = positions_map()
    r = int(pos.get(RITC, 0))   # +long / -short
    return 2 * r

def eval_and_maybe_accept_tender():
    offers = get_tenders()
    if not offers:
        return

    usd_bid, usd_ask = top_of_book(USD)

    for t in offers:
        tid   = t["tender_id"]
        side  = t.get("action")  # exchange perspective
        size  = int(t["quantity"])
        price = float(t["price"])

        side = "BUY" if side == "SELL" else "SELL"
        best_edge = None
        best_hedge = None
        best_hedge_actions: List[Tuple[str, str, int]] = []

        levels = PARAMS.get("max_depth_levels")

        # ---------------------------
        # Self-hedge option
        # ---------------------------
        opp_side = "SELL" if side == "SELL" else "BUY"  # opposite of your tender trade
        cash, filled = executable_value(opp_side, RITC, size, levels)
        if filled >= size:
            if side == "BUY":   # exchange buys -> you SELL -> you’re short
                tender_cad = price * usd_bid * size
                ref_cad    = -cash * usd_ask
                edge = ((tender_cad + ref_cad) / size) - FEE_TAKER
                hedge_actions = [(RITC, "BUY", size)]  # buy ETF back
            else:               # exchange sells -> you BUY -> you’re long
                tender_cad = -price * usd_ask * size
                ref_cad    = cash * usd_bid
                edge = ((tender_cad + ref_cad) / size) - FEE_TAKER
                hedge_actions = [(RITC, "SELL", size)]  # sell ETF

            best_edge, best_hedge, best_hedge_actions = edge, "Self", hedge_actions

        # Priority self-hedge
        min_edge_needed = PARAMS["tender_edge"]

        if best_edge is not None and best_edge >= min_edge_needed:
            print(f"[TENDER] Accepted {side} size={size} hedge={best_hedge} edge≈{best_edge:.3f}")
            # execute hedge immediately
            m = -1 if side == "BUY" else 1
            if risk_ok(0, 0, m * size):
                _post(f"{API}/tenders/{tid}")  # accept tender
                for tk_, act_, q_ in best_hedge_actions:
                    place_market(tk_, act_, q_)
                    print(f"[HEDGE] {act_} {q_} {tk_}")
            else:
                for tk_, act_, q_ in best_hedge_actions:
                    place_market(tk_, act_, q_)
                    print(f"[HEDGE] {act_} {q_} {tk_}")
                _post(f"{API}/tenders/{tid}")  # accept tender
            return

        # ---------------------------
        # ETF tender ↔ basket hedge
        # ---------------------------
        if side == "BUY":  # exchange buys ETF -> you SELL ETF -> hedge BUY basket
            sz = size
            while sz > 0 and not risk_ok(sz, sz, -sz):
                sz //= 2
            bull_cost, bf = executable_value("BUY", BULL, sz, levels)
            bear_cost, ef = executable_value("BUY", BEAR, sz, levels)
            ritc_cost, rf = executable_value("BUY", RITC, size - sz, levels)

            tender_cad = price * usd_bid * size
            ref_cad    = -(bull_cost + bear_cost + ritc_cost)
            edge = ((tender_cad + ref_cad) / size)  - (3*sz + (size - sz))*FEE_TAKER
            hedge_actions = [(RITC, "BUY", size - sz),(BULL, "BUY", sz), (BEAR, "BUY", sz)]
            if best_edge is None or edge > best_edge:
                best_edge, best_hedge, best_hedge_actions = edge, "Basket", hedge_actions
        else:  # exchange sells ETF -> you BUY ETF -> hedge SELL basket
            sz = size
            while sz > 0 and not risk_ok(-sz, -sz, +sz):
                sz //= 2
            bull_rev, bf = executable_value("SELL", BULL, sz, levels)
            bear_rev, ef = executable_value("SELL", BEAR, sz, levels)
            ritc_rev, rf = executable_value("SELL", RITC, size - sz, levels)

            tender_cad = -price * usd_ask * size
            ref_cad    = bull_rev + bear_rev + ritc_rev
            edge = ((tender_cad + ref_cad) / size) - 3*FEE_TAKER
            hedge_actions = [(RITC, "SELL", size - sz),(BULL, "SELL", sz), (BEAR, "SELL", sz)]
            if best_edge is None or edge > best_edge:
                best_edge, best_hedge, best_hedge_actions = edge, "Basket", hedge_actions

        # ---------------------------
        # Final decision
        # ---------------------------

        min_edge_needed = PARAMS["tender_edge"]

        if best_edge is not None and best_edge >= min_edge_needed:
            print(f"[TENDER] Accepted {side} size={size} hedge={best_hedge} edge≈{best_edge:.3f}")
            # execute hedge immediately
            m = -1 if side == "BUY" else 1
            if risk_ok(0, 0, m * size):
                _post(f"{API}/tenders/{tid}")  # accept tender
                for tk_, act_, q_ in best_hedge_actions:
                    place_market(tk_, act_, q_)
                    print(f"[HEDGE] {act_} {q_} {tk_}")
            else:
                for tk_, act_, q_ in best_hedge_actions:
                    place_market(tk_, act_, q_)
                    print(f"[HEDGE] {act_} {q_} {tk_}")
                _post(f"{API}/tenders/{tid}")  # accept tender
        else:
            print(f"[TENDER] Skipped {side} edge≈{best_edge:.3f}" if best_edge is not None else
                  f"[TENDER] Skipped {side} (insufficient liquidity)")

# ===================== ARBITRAGE =====================

def compute_edges(qty: int) -> Tuple[float, float]:
    levels = PARAMS["max_depth_levels"]

    # Basket in CAD
    bull_sell, _ = executable_value("SELL", BULL, qty, levels)
    bear_sell, _ = executable_value("SELL", BEAR, qty, levels)
    bull_buy , _ = executable_value("BUY",  BULL, qty, levels)
    bear_buy , _ = executable_value("BUY",  BEAR, qty, levels)

    # ETF in USD
    usd_bid, usd_ask = top_of_book(USD)
    ritc_sell_usd, _ = executable_value("SELL", RITC, qty, levels)
    ritc_buy_usd , _ = executable_value("BUY",  RITC, qty, levels)
    ritc_sell_cad = ritc_sell_usd * usd_bid
    ritc_buy_cad  = ritc_buy_usd  * usd_ask

    edge1 = ((bull_sell + bear_sell - ritc_buy_cad) / max(1, qty)) - 3*FEE_TAKER   # basket rich
    edge2 = ((ritc_sell_cad - (bull_buy + bear_buy)) / max(1, qty)) - 3*FEE_TAKER # ETF rich
    return edge1, edge2

def dynamic_child_qty(edge: float, temp: int) -> int:
    e0 = min(max(edge - PARAMS["maker_edge_thresh"], 0.0),
             max(PARAMS["taker_edge_thresh"] - PARAMS["maker_edge_thresh"], 1e-9))
    denom = max(PARAMS["taker_edge_thresh"] - PARAMS["maker_edge_thresh"], 1e-9)
    scale = PARAMS["edge_decay_factor"] + (1 - PARAMS["edge_decay_factor"]) * (e0 / denom)
    qty = int(scale * temp)
    return max(PARAMS["min_child_qty"], min(qty, temp))

def dynamic_edge_maker():
    gross = get_gross()
    PARAMS["edge_mult"] = 1 + (gross / MAX_GROSS) * (PARAMS["mult_cap"] - 1)
    PARAMS["maker_edge_thresh"] = PARAMS["maker_edge_og"] * PARAMS["edge_mult"]
    PARAMS["taker_edge_thresh"] = PARAMS["taker_edge_og"] * PARAMS["edge_mult"]

# ====== Converter helpers (adjust endpoints if your API differs) ======
CONVERT_BLOCK = 10_000
CONVERT_FEE_PER_BLOCK = 1500.0
CONVERT_FEE_PER_SHARE = CONVERT_FEE_PER_BLOCK / CONVERT_BLOCK  # 0.15

def converter_create(qty: int):
    """
    Create RITC from BULL+BEAR (qty must be multiple of 10k).
    NOTE: If your API uses a different endpoint or params, adjust here.
    """
    assert qty % CONVERT_BLOCK == 0 and qty > 0
    return _post(f"{API}/converters/etf_create", quantity=qty)

def converter_redeem(qty: int):
    """
    Redeem RITC into BULL+BEAR (qty must be multiple of 10k).
    """
    assert qty % CONVERT_BLOCK == 0 and qty > 0
    return _post(f"{API}/converters/etf_redeem", quantity=qty)

def gross_slack() -> int:
    pos = positions_map()
    gross = abs(pos[BULL]) + abs(pos[BEAR]) + 2*abs(pos[RITC])
    return max(0, MAX_GROSS - gross)

def can_create_blocks(pos) -> int:
    """ Max 10k-blocks you can create from inventory (needs long BULL & long BEAR). """
    return max(0, min(pos.get(BULL,0), pos.get(BEAR,0)) // CONVERT_BLOCK)

def can_redeem_blocks(pos) -> int:
    """ Max 10k-blocks you can redeem from inventory (needs long RITC). """
    return max(0, pos.get(RITC,0) // CONVERT_BLOCK)

# ====== Use transformers near capacity ======
def maybe_transform_near_cap(edge_basket_rich: float,
                             edge_etf_rich: float,
                             want_qty: int,
                             near_slack: int = 15_000,
                             extra_cushion: float = 0.02) -> bool:
    """
    Try to realize the arb with Converters when you're near gross capacity.
    Uses *existing inventory only* so gross doesn't increase.
    """
    # Only kick in when near capacity
    if gross_slack() >= near_slack:
        return False

    pos = positions_map()
    did_something = False

    # How many blocks we aim for given want_qty and inventory
    target_blocks = max(1, want_qty // CONVERT_BLOCK)

    # ---- Case A: ETF rich (RITC over basket) -> CREATE then SELL RITC
    need_edge = CONVERT_FEE_PER_SHARE + FEE_TAKER + extra_cushion  # ~0.17 + cushion
    if edge_etf_rich >= need_edge:
        blocks = min(target_blocks, can_create_blocks(pos))
        if blocks > 0:
            qty = blocks * CONVERT_BLOCK
            if converter_create(qty):
                place_market(RITC, "SELL", qty)
                did_something = True
                pos = positions_map()

    # ---- Case B: Basket rich (basket over ETF) -> REDEEM then SELL basket
    need_edge = CONVERT_FEE_PER_SHARE + 3*FEE_TAKER + PARAMS["maker_edge_thresh"]  # ~0.19 + cushion
    if edge_basket_rich >= need_edge:
        blocks = min(target_blocks, can_redeem_blocks(pos))
        if blocks > 0:
            qty = blocks * CONVERT_BLOCK
            if converter_redeem(qty):
                place_market(BULL, "SELL", qty)
                place_market(BEAR, "SELL", qty)
                did_something = True
    return did_something

def hybrid_execute(edge1: float, edge2: float, qty_basket: int, qty_etf: int):
    """
    Execute arb with direction-aware quantities:
    - edge1 (basket rich): SELL BULL+BEAR, BUY RITC using qty_basket
    - edge2 (ETF rich):    BUY BULL+BEAR, SELL RITC using qty_etf
    """
    traded = False

    # Basket rich
    q = dynamic_child_qty(edge1, qty_basket)
    if q > 0:
        if edge1 >= PARAMS["maker_edge_thresh"] and risk_ok(-q, -q, +q):
            place_market(BULL, "SELL", q)
            place_market(BEAR, "SELL", q)
            place_market(RITC, "BUY", q)
            traded = True
        elif risk_ok(-q, -q, +q):
            b_bid, b_ask = top_of_book(BULL)
            be_bid, be_ask = top_of_book(BEAR)
            r_bid, r_ask = top_of_book(RITC)
            need = PARAMS["maker_edge_thresh"] - edge1 + PARAMS["limit_extras"]
            place_limit_triplet(
                ("SELL", q, b_ask + need),
                ("SELL", q, be_ask + need),
                ("BUY",  q, r_bid - need)
            )
            traded = True

    # ETF rich
    q = dynamic_child_qty(edge2, qty_etf)
    if q > 0:
        if edge2 >= PARAMS["maker_edge_thresh"] and risk_ok(+q, +q, -q):
            place_market(BULL, "BUY", q)
            place_market(BEAR, "BUY", q)
            place_market(RITC, "SELL", q)
            traded = True
        elif risk_ok(+q, +q, -q):
            b_bid, b_ask = top_of_book(BULL)
            be_bid, be_ask = top_of_book(BEAR)
            r_bid, r_ask = top_of_book(RITC)
            need = PARAMS["maker_edge_thresh"] - edge2 + PARAMS["limit_extras"]
            place_limit_triplet(
                ("BUY",  q, b_bid - need),
                ("BUY",  q, be_bid - need),
                ("SELL", q, r_ask + need)
            )
            traded = True

    return traded

def flatten_usd_to_cad():
    """
    Convert any residual USD position into CAD by trading the USD instrument.
    Long USD -> SELL USD (receive CAD)
    Short USD -> BUY USD (pay CAD)
    """
    try:
        pos = positions_map()
    except Exception:
        return

    usd_pos = int(pos.get(USD, 0))
    if usd_pos == 0:
        return

    action = "SELL" if usd_pos > 0 else "BUY"
    remaining = abs(usd_pos)
    clip = int(min(remaining, 25_000_000))
    place_market(USD, action, clip)

def try_transformer_path(edge1: float, edge2: float) -> bool:
    """
    When near gross capacity but edge is very high, attempt a convert-like quick path using market orders.
    Returns True if any market sequence was executed.
    """
    if not PARAMS.get("transformer_enabled", False):
        return False

    gross = get_gross()
    if gross < PARAMS.get("near_capacity_frac", .850) * MAX_GROSS:
        return False

    t_mult = PARAMS.get("transformer_edge_mult", 2.0)
    taker_thresh = PARAMS.get("taker_edge_thresh", 0.20) * t_mult

    qty = min(PARAMS.get("transformer_max_try_qty", 5000), PARAMS.get("max_child_qty", 10000))

    # Basket-rich path: SELL BULL+BEAR, BUY RITC
    if edge1 >= taker_thresh:
        while qty > 0 and not risk_ok(-qty, -qty, +qty):
            qty //= 2
        if qty <= 0:
            return False
        print(f"[TRANSFORMER] Executing basket-rich market sequence qty={qty} edge={edge1:.3f}")
        place_market(BULL, "SELL", qty)
        place_market(BEAR, "SELL", qty)
        place_market(RITC, "BUY", qty)
        return True

    # ETF-rich path: BUY BULL+BEAR, SELL RITC
    if edge2 >= taker_thresh:
        while qty > 0 and not risk_ok(+qty, +qty, -qty):
            qty //= 2
        if qty <= 0:
            return False
        print(f"[TRANSFORMER] Executing ETF-rich market sequence qty={qty} edge={edge2:.3f}")
        place_market(BULL, "BUY", qty)
        place_market(BEAR, "BUY", qty)
        place_market(RITC, "SELL", qty)
        return True

    return False

# ===================== MAIN LOOP =====================

def main():
    tick, status = get_tick_status()
    print("⏳ Waiting for case to start...")
    while status != "ACTIVE":
        time.sleep(0.5)
        tick, status = get_tick_status()
    print(f"🚀 Case started at tick={tick}")
    while status == "ACTIVE":
        if tick > 275:
            check_and_hedge_triplets()
            cancel_all_limits()
            pending_triplets.clear()
            flatten_usd_to_cad()
            time.sleep(0.5)
            tick, status = get_tick_status()
            continue

        # 1. Tender evaluation
        eval_and_maybe_accept_tender()
        check_and_hedge_triplets()
        if PARAMS["cancel_before_new"]:
            cancel_all_limits()
            pending_triplets.clear()

        # 2. Compute arbitrage edges (direction-aware qtys to avoid residual net)
        try:
            b_bid_q, b_ask_q   = qt_of_top(BULL)
            be_bid_q, be_ask_q = qt_of_top(BEAR)
            r_bid_q, r_ask_q   = qt_of_top(RITC)

            # ETF rich (buy basket @ asks, sell ETF @ bid)
            qty_etf_rich    = min(b_ask_q, be_ask_q, r_bid_q)

            # Basket rich (sell basket @ bids, buy ETF @ ask)
            qty_basket_rich = min(b_bid_q, be_bid_q, r_ask_q)

            # Use a common conservative qty to *measure* edges
            measure_qty = max(1, min(qty_etf_rich, qty_basket_rich))
            e1, e2 = compute_edges(measure_qty)
        except Exception as e:
            print(f"[ERR] compute_edges: {e}")
            time.sleep(PARAMS["loop_sleep_s"])
            tick, status = get_tick_status()
            continue

        # 3. Execute if profitable
        want_qty = (MAX_GROSS - get_gross()) // 4
        if not maybe_transform_near_cap(e1, e2, want_qty):
            _ = hybrid_execute(e1, e2, qty_basket_rich, qty_etf_rich)


        dynamic_edge_maker()

        # 3b. Net-coverage hedging: if net is significant and open limits don't cover it, add limits
        try:
            place_net_limit_hedges()
        except Exception as e:
            print(f"[NETHEDGE] error: {e}")

        # 4. Heartbeat log (optional)

        # 5. Pause and refresh
        time.sleep(PARAMS["loop_sleep_s"])
        tick, status = get_tick_status()

if __name__ == "__main__":
    main()

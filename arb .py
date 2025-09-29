"""
Algorithm with Tenders (Patched)
- Core ETF <-> Basket arbitrage
- Tender evaluation + acceptance (only when profitable)
- FIX: removed stray pass in place_limit_triplet
- FIX: qty selection uses proper bid/ask sizes
- FIX: risk_ok works on a copy of positions
- FIX: thresholds maker_edge < taker_edge
- ADD: heartbeat print
"""

import time, requests
from typing import Dict, List, Tuple

API = "http://localhost:9999/v1"
API_KEY = "Rotman"
HDRS = {"X-API-Key": API_KEY}

CAD, USD, BULL, BEAR, RITC = "CAD", "USD", "BULL", "BEAR", "RITC"
FEE_TAKER = 0.02
REBATE_MAKER = 0.01

MAX_SIZE_EQUITY = 10_000
MAX_SIZE_FX     = 10_000_000
MAX_GROSS       = 300_000
MAX_NET_POS     = 200_000

PARAMS = dict(
    loop_sleep_s       = 0.25,
    max_depth_levels   = 3,
    maker_edge_og      = 0.08,
    taker_edge_og      = 0.16,
    edge_mult          = 1.0,
    mult_cap           = 2.0,
    tender_edge        = 0.15,
    min_child_qty      = 1000,
    max_child_qty      = 10000,
    cancel_before_new  = True,
    log_heartbeats     = True,
)

s = requests.Session()
s.headers.update(HDRS)

# ------------------ API Helpers ------------------

def _rate_limit_sleep(resp, default=0.2):
    secs = None
    try:
        secs = float(resp.headers.get("Retry-After", ""))
    except Exception:
        pass
    if secs is None: secs = default
    time.sleep(secs)

def _get(url: str, **params):
    for _ in range(6):
        try:
            r = s.get(url, params=params, timeout=1.5)
            if r.status_code == 429:
                _rate_limit_sleep(r); continue
            if r.ok: return r.json()
            if 500 <= r.status_code < 600: continue
            break
        except requests.RequestException:
            continue
    raise RuntimeError(f"GET failed: {url} {params}")

def _post(url: str, **params):
    for _ in range(6):
        try:
            r = s.post(url, params=params, timeout=1.5)
            if r.status_code == 429:
                _rate_limit_sleep(r); continue
            if r.ok: return r.json() if "application/json" in r.headers.get("Content-Type","") else {"ok": True}
            if 500 <= r.status_code < 600: continue
            break
        except requests.RequestException:
            continue
    return None

def _delete(url: str):
    try: return s.delete(url, timeout=1.5).ok
    except requests.RequestException: return False

def get_tick_status() -> Tuple[int,str]:
    j = _get(f"{API}/case")
    return int(j["tick"]), j["status"]

def get_book(ticker: str) -> Dict: return _get(f"{API}/securities/book", ticker=ticker)

def top_of_book(ticker: str) -> Tuple[float,float]:
    book = get_book(ticker)
    bid = float(book["bids"][0]["price"]) if book["bids"] else 0.0
    ask = float(book["asks"][0]["price"]) if book["asks"] else 1e12
    return bid, ask

def top_sizes(ticker: str) -> Tuple[int,int]:
    book = get_book(ticker)
    bid_sz = int(book["bids"][0]["quantity"]) if book["bids"] else 0
    ask_sz = int(book["asks"][0]["quantity"]) if book["asks"] else 0
    return bid_sz, ask_sz

def positions_map() -> Dict[str,int]:
    secs = _get(f"{API}/securities")
    out = {p["ticker"]: int(p.get("position",0)) for p in secs}
    for k in (BULL,BEAR,RITC,USD,CAD): out.setdefault(k,0)
    return out

def gross_and_net(pos: Dict[str,int]) -> Tuple[int,int]:
    gross = abs(pos[BULL])+abs(pos[BEAR])+2*abs(pos[RITC])
    net   = pos[BULL]+pos[BEAR]+2*pos[RITC]
    return gross, net

def get_gross() -> int: return gross_and_net(positions_map())[0]

def risk_ok(add_bull=0, add_bear=0, add_ritc=0) -> bool:
    pos = dict(positions_map())
    pos[BULL]+=add_bull; pos[BEAR]+=add_bear; pos[RITC]+=add_ritc
    gross, net = gross_and_net(pos)
    return (gross<=MAX_GROSS) and (-MAX_NET_POS<=net<=MAX_NET_POS)

# ------------------ Orders ------------------

def place_market(ticker: str, action: str, qty: int):
    if qty<=0: return
    rem = int(qty)
    while rem>0:
        clip = min(rem, MAX_SIZE_EQUITY if ticker in (BULL,BEAR,RITC) else MAX_SIZE_FX)
        _post(f"{API}/orders", ticker=ticker, type="MARKET", quantity=clip, action=action)
        rem -= clip

def place_limit(ticker: str, action: str, qty: int, price: float):
    q = int(max(0,min(qty,MAX_SIZE_EQUITY)))
    if q==0: return None
    return _post(f"{API}/orders", ticker=ticker, type="LIMIT", quantity=q, price=price, action=action)

# ------------------ Arbitrage Edges ------------------

def edge_and_qty_basket_rich()->Tuple[float,int]:
    usd_bid,usd_ask=top_of_book(USD)
    b_bid_sz,_=top_sizes(BULL); be_bid_sz,_=top_sizes(BEAR); _,r_ask_sz=top_sizes(RITC)
    q=min(b_bid_sz,be_bid_sz,r_ask_sz,PARAMS["max_child_qty"])
    if q<=0: return 0.0,0
    b_bid,_=top_of_book(BULL); be_bid,_=top_of_book(BEAR); _,r_ask=top_of_book(RITC)
    ritc_cost=r_ask*usd_ask
    edge=(b_bid+be_bid-ritc_cost)-3*FEE_TAKER
    return edge,q

def edge_and_qty_etf_rich()->Tuple[float,int]:
    usd_bid,usd_ask=top_of_book(USD)
    _,b_ask_sz=top_sizes(BULL); _,be_ask_sz=top_sizes(BEAR); r_bid_sz,_=top_sizes(RITC)
    q=min(b_ask_sz,be_ask_sz,r_bid_sz,PARAMS["max_child_qty"])
    if q<=0: return 0.0,0
    _,b_ask=top_of_book(BULL); _,be_ask=top_of_book(BEAR); r_bid,_=top_of_book(RITC)
    ritc_rev=r_bid*usd_bid
    edge=(ritc_rev-(b_ask+be_ask))-3*FEE_TAKER
    return edge,q

def hybrid_execute(e1,q1,e2,q2):
    traded=False
    if e1>=PARAMS["maker_edge_og"] and q1>0:
        q=min(q1,PARAMS["max_child_qty"])
        if risk_ok(-q,-q,+q):
            place_market(BULL,"SELL",q); place_market(BEAR,"SELL",q); place_market(RITC,"BUY",q); traded=True
    if e2>=PARAMS["maker_edge_og"] and q2>0:
        q=min(q2,PARAMS["max_child_qty"])
        if risk_ok(+q,+q,-q):
            place_market(BULL,"BUY",q); place_market(BEAR,"BUY",q); place_market(RITC,"SELL",q); traded=True
    return traded

# ------------------ Tenders ------------------

def get_tenders() -> List[Dict]:
    try:
        return _get(f"{API}/tenders")
    except Exception:
        return []

def eval_and_maybe_accept_tender():
    offers = get_tenders()
    if not offers:
        return
    usd_bid, usd_ask = top_of_book(USD)
    for t in offers:
        tid   = t["tender_id"]
        side0 = t.get("action")      # "BUY" or "SELL" (exchange perspective)
        size  = int(t["quantity"])
        price = float(t["price"])

        # Flip perspective: if exchange wants to BUY, we SELL
        side = "SELL" if side0 == "BUY" else "BUY"

        edge_ps = 0.0
        if side == "BUY":
            ritc_bid,_ = top_of_book(RITC)
            hedge_val = ritc_bid * usd_bid
            tender_val = -price * usd_ask
            edge_ps = (hedge_val + tender_val)/max(1,size) - FEE_TAKER
        else:
            _,ritc_ask = top_of_book(RITC)
            hedge_val = -ritc_ask * usd_ask
            tender_val = +price * usd_bid
            edge_ps = (hedge_val + tender_val)/max(1,size) - FEE_TAKER

        if edge_ps >= PARAMS["tender_edge"]:
            print(f"[TENDER] Accepting {tid} side={side} size={size} edge={edge_ps:.4f}")
            _post(f"{API}/tenders/{tid}")
            # Hedge with opposite ETF trade
            place_market(RITC, "SELL" if side=="BUY" else "BUY", size)

# ------------------ Main Loop ------------------

def main():
    tick,status=get_tick_status()
    print("⏳ Waiting for case to start...")
    while status!="ACTIVE":
        time.sleep(0.25); tick,status=get_tick_status()
    print(f"🚀 Case started at tick={tick}")
    while status=="ACTIVE":
        # 1) Tenders
        eval_and_maybe_accept_tender()

        # 2) ETF vs Basket arb
        e1,q1=edge_and_qty_basket_rich(); e2,q2=edge_and_qty_etf_rich()
        traded=hybrid_execute(e1,q1,e2,q2)

        if PARAMS["log_heartbeats"]:
            print(f"tick={tick} e1={e1:.4f}@{q1} e2={e2:.4f}@{q2} traded={traded}")
        time.sleep(PARAMS["loop_sleep_s"]); tick,status=get_tick_status()

if __name__=="__main__": main()

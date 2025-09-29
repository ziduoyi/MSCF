import requests, time

API = "http://localhost:9999/v1"
API_KEY = "Rotman"
HDRS = {"X-API-Key": API_KEY}

def get_positions():
    r = requests.get(f"{API}/securities", headers=HDRS)
    r.raise_for_status()
    return r.json()

def post_order(ticker, side, qty):
    while True:
        r = requests.post(f"{API}/orders", headers=HDRS, params={
            "ticker": ticker,
            "type": "MARKET",
            "quantity": qty,
            "action": side
        })
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "1"))
            print(f"Rate limited. Waiting {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.ok

def clear_portfolio():
    secs = get_positions()
    for sec in secs:
        tkr = sec["ticker"]
        pos = sec.get("position", 0)
        if pos == 0:
            continue
        if pos > 0:
            side = "SELL"
            qty = pos
        else:
            side = "BUY"
            qty = -pos
        print(f"Flattening {tkr}: {side} {qty}")
        # Some positions may be > max trade size; loop until done
        while qty > 0:
            lot = min(qty, 100 if "RTM" in tkr else 10000)
            post_order(tkr, side, lot)
            qty -= lot

if __name__ == "__main__":
    clear_portfolio()
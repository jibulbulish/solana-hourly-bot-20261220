# SPDX-License-Identifier: MIT
"""Hourly Solana paper bot: cash-first trend rotation with hard stops.

Long only, deterministic, stdlib only, no network or clock reads.
The replay window is short and most hourly crypto paths chop, so the
bot's edge is mostly *not losing*: it probes small, only concentrates
when breadth and momentum agree, sits in cash in a downtrend, and
cuts any position that falls 4% from entry or 6% from its peak.
Rebalances run every 12 bars with a wide no-trade band so fees and
pool impact stay small; sells are sent a bar before the buys they
fund. An entry must beat buy-and-hold to place, so exposure scales
with regime: 85% in a broad uptrend, 55% flat, 25% (dip only) down.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

PROBE_W = 0.05          # per symbol on the first tradable bar
REBAL_EVERY = 12        # bars between target-weight rebalances
BAND = 0.10             # no-trade band, fraction of equity
MIN_TRADE = 120.0       # USDC
MAX_SLIP_BPS = 400
STOP = -0.04            # from average entry
TRAIL = -0.06           # from peak since entry, once up 1%
hist = {}
entry_price = {}
peak = {}
pending = None
probed = False


def ema(xs, n):
    k = 2.0 / (n + 1)
    e = xs[0]
    for x in xs[1:]:
        e += k * (x - e)
    return e


def stats(sym):
    xs = hist[sym]
    def mom(lb):
        return xs[-1] / xs[-1 - lb] - 1 if len(xs) > lb else xs[-1] / xs[0] - 1
    rets = [math.log(xs[j] / xs[j - 1]) for j in range(max(1, len(xs) - 14), len(xs))]
    vol = max(statistics.pstdev(rets) if len(rets) > 2 else 0.006, 0.002)
    return {
        "trend": ema(xs, 4) / ema(xs, 12) - 1,
        "m6": mom(6), "m12": mom(12), "m24": mom(24),
        "dev": xs[-1] / ema(xs, 12) - 1,
        "vol": vol, "price": xs[-1],
    }


def buy(sym, usdc, state, scale):
    units = int(usdc * scale)
    units = min(units, state.cash, state.weight_room(sym))
    if units < int(state.hello["fees"]["min_notional_quote_units"]):
        return None
    return {"side": "buy", "symbol": sym, "notional_quote_units": units,
            "max_slippage_bps": MAX_SLIP_BPS}


def on_batch(state, batch):
    global pending, probed
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    in_batch = {b["symbol"] for b in batch["bars"]}
    for sym in symbols:
        if sym in in_batch and sym in state.latest:
            pscale = 10 ** state.symbols[sym]["price_scale"]
            hist.setdefault(sym, []).append(int(state.latest[sym]["c"]) / pscale)
    for fill in batch["fills"]:
        if fill["status"] != "filled":
            continue
        sym = fill["symbol"]
        price = int(fill["price"]) / 10 ** state.symbols[sym]["price_scale"]
        if fill["side"] == "buy":
            entry_price[sym] = price
            peak[sym] = max(peak.get(sym, price), price)
    if state.warming_up:
        return []
    t = state.seq - state.warmup_bars
    scale = 10 ** state.hello["capital"]["quote_scale"]
    equity = state.equity / scale
    if equity <= 0:
        return []
    cap = state.hello["caps"]["max_orders_per_bar"]
    held = {s: h for s, h in state.positions.items() if h.qty > 0}
    for sym in held:
        if sym in hist and hist[sym]:
            peak[sym] = max(peak.get(sym, hist[sym][-1]), hist[sym][-1])

    # protective exits first, every bar
    exits = []
    for sym, h in held.items():
        if sym not in hist or not hist[sym] or sym not in entry_price:
            continue
        price = hist[sym][-1]
        ret = price / entry_price[sym] - 1
        draw = price / peak.get(sym, price) - 1
        if ret <= STOP or (ret > 0.01 and draw <= TRAIL):
            exits.append({"side": "sell", "symbol": sym, "qty": h.qty,
                          "max_slippage_bps": MAX_SLIP_BPS})
            entry_price.pop(sym, None)
            peak.pop(sym, None)
    if exits:
        pending = None
        return exits[:cap]

    # buys funded by last bar's sells
    if pending:
        orders, budget = [], state.cash / scale
        for sym, usdc in pending:
            spend = min(usdc, budget)
            if spend < MIN_TRADE:
                continue
            o = buy(sym, spend, state, scale)
            if o:
                orders.append(o)
                budget -= spend
        pending = None
        return orders[:cap]

    # opening probe: participate like buy-and-hold, but small
    if not probed and t >= 1:
        probed = True
        orders = []
        for sym in symbols:
            if state.close(sym) is None:
                continue
            o = buy(sym, PROBE_W * equity, state, scale)
            if o:
                orders.append(o)
        return orders[:cap]

    if t < 13 or t % REBAL_EVERY != 1:
        return []
    info = {s: stats(s) for s in symbols if len(hist.get(s, [])) >= 13}
    if len(info) < 4:
        return []
    med12 = statistics.median(v["m12"] for v in info.values())
    breadth = sum(1 for v in info.values() if v["m12"] > 0)
    if med12 > 0.008 and breadth >= 4:
        exposure, topk = 0.85, 3
        ranked = sorted(info, key=lambda s: -(info[s]["trend"] + info[s]["m12"]))
        picks = [s for s in ranked if info[s]["trend"] > 0][:topk]
    elif med12 < -0.02:
        exposure, topk = 0.25, 2
        ranked = sorted(info, key=lambda s: info[s]["dev"])
        picks = [s for s in ranked
                 if info[s]["dev"] < -0.012 and info[s]["m6"] > -0.01][:topk]
    else:
        exposure, topk = 0.55, 4
        ranked = sorted(info, key=lambda s: -(info[s]["trend"] * 1.5 + info[s]["m6"]))
        picks = [s for s in ranked if info[s]["trend"] > -0.002][:topk]
    if not picks:
        exposure = 0.0
    # inverse-vol weights, capped per name
    raw = {s: 1.0 / info[s]["vol"] for s in picks}
    total = sum(raw.values()) or 1.0
    target = {s: min(0.30, exposure * raw[s] / total) for s in picks}
    sells, buys = [], []
    for sym, h in held.items():
        cur = state.value(sym, h.qty) / scale / equity
        want = target.get(sym, 0.0)
        if cur - want > BAND:
            frac = min(1.0, (cur - want) / cur) if cur > 0 else 1.0
            qty = int(h.qty * frac)
            if qty > 0 and (cur - want) * equity >= MIN_TRADE:
                sells.append({"side": "sell", "symbol": sym, "qty": qty,
                              "max_slippage_bps": MAX_SLIP_BPS})
    for sym in picks:
        h = held.get(sym)
        cur = state.value(sym, h.qty) / scale / equity if h else 0.0
        gap = (target[sym] - cur) * equity
        if gap >= MIN_TRADE and target[sym] - cur > BAND / 2:
            buys.append((sym, gap))
    if sells:
        pending = buys or None
        return sells[:cap]
    orders, budget = [], state.cash / scale
    for sym, usdc in buys:
        spend = min(usdc, budget)
        if spend < MIN_TRADE:
            continue
        o = buy(sym, spend, state, scale)
        if o:
            orders.append(o)
            budget -= spend
    return orders[:cap]


if __name__ == "__main__":
    makefun_bars.run(on_batch)

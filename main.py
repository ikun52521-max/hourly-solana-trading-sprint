#!/usr/bin/env python3
"""Hourly Solana rotation bot for the make.fun bars-replay/v1 harness.

Idea, in one breath: every six hours, rank the seven assets by a blend of
their recent hourly returns (short horizons count most), keep only the
leaders that are actually rising, and size the whole book by how healthy
the median asset looks. A falling market gets a small book, a rising one
gets a full book, and any holding that gives back 4% from its best close
since entry is sold and benched for twelve hours. Deterministic, standard
library only, no network, no clock, no randomness: the same bars always
produce the same orders, which the harness requires of its two runs.
"""

import json
import math
import sys

SLIPPAGE_BPS = 300
REBALANCE_EVERY = 6
TRADE_BAND = 0.06          # ignore target drift smaller than 6% of equity
MAX_WEIGHT = 0.24          # harness cap is 25% per symbol; stay under it
TRAIL_STOP = 0.96          # sell after a 4% fall from the peak close
BENCH_BARS = 12
MIN_NOTIONAL = 5_000_000   # 5 USDC in quote units; harness minimum is 1


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.closes = {s: [] for s in self.symbols}
        self.intrabar = {}
        self.peaks = {}
        self.benched_until = {}
        self.peak_equity = None
        self.orders_sent = 0
        self.next_id = 1
        self.seq = -1

    # -- market data helpers -------------------------------------------------
    def ret(self, symbol, hours):
        """Return over the last `hours` closes, or None if not enough bars."""
        hist = self.closes[symbol]
        if len(hist) <= hours or hist[-1 - hours] <= 0:
            return None
        return hist[-1] / hist[-1 - hours] - 1.0

    def volatility(self, symbol):
        hist = self.closes[symbol][-25:]
        if len(hist) < 4:
            return 0.0
        steps = [math.log(hist[i] / hist[i - 1]) for i in range(1, len(hist))]
        mean = sum(steps) / len(steps)
        return math.sqrt(sum((x - mean) ** 2 for x in steps) / len(steps))

    def score(self, symbol):
        """Blended momentum: 3h/6h/12h/24h returns, lightly vol-penalised."""
        if len(self.closes[symbol]) < 2:
            return self.intrabar.get(symbol, 0.0)
        total, weight = 0.0, 0.0
        for hours, w in ((3, 0.35), (6, 0.30), (12, 0.20), (24, 0.15)):
            r = self.ret(symbol, hours)
            if r is not None:
                total += w * r
                weight += w
        if weight == 0:
            r = self.ret(symbol, 1)
            return r if r is not None else 0.0
        return total / weight - 0.25 * self.volatility(symbol)

    def market_health(self):
        """Median 12h return (shorter early on): the tide the book rides."""
        for hours in (12, 6, 3, 1):
            vals = [self.ret(s, hours) for s in self.symbols]
            vals = sorted(v for v in vals if v is not None)
            if len(vals) >= 4:
                return vals[len(vals) // 2]
        vals = sorted(self.intrabar.get(s, 0.0) for s in self.symbols)
        return vals[len(vals) // 2]

    def exposure(self, health):
        if health > 0.01:
            return 0.92
        if health > -0.005:
            return 0.60
        if health > -0.025:
            return 0.22
        return 0.08

    # -- account helpers -----------------------------------------------------
    def position_value(self, symbol, qty, latest):
        meta = self.meta[symbol]
        price = latest.get(symbol)
        if price is None or qty <= 0:
            return 0
        return qty * price * 10 ** self.quote_scale // 10 ** (
            meta["qty_scale"] + meta["price_scale"])

    def targets(self, equity, held=()):
        ranked = sorted(self.symbols, key=lambda s: (-self.score(s), s))
        health = self.market_health()
        budget = self.exposure(health)
        if self.seq < 6:
            budget = min(budget, 0.36)        # thin history: start half-size
        if self.peak_equity and equity < 0.88 * self.peak_equity:
            budget *= 0.5                      # deep drawdown: halve the book
        # Hysteresis: a holding still near the top is kept, not churned out
        # for a marginally stronger name; new money needs a clear signal.
        limit = 4 if health > 0.01 else 3
        picks = [s for s in ranked[:5]
                 if s in held and self.score(s) > -0.002
                 and self.seq >= self.benched_until.get(s, -1)]
        for s in ranked:
            if len(picks) >= limit:
                break
            r6 = self.ret(s, 6)
            if (s not in picks and self.score(s) > 0.003
                    and (r6 is None or r6 > 0)
                    and self.seq >= self.benched_until.get(s, -1)):
                picks.append(s)
        picks = picks[:limit]
        if not picks:
            return {}
        # Weight by score, but never let one name dominate the book.
        raw = {s: max(self.score(s), 0.001) for s in picks}
        total = sum(raw.values())
        out = {}
        for s in picks:
            share = 0.5 / len(picks) + 0.5 * raw[s] / total
            out[s] = min(MAX_WEIGHT, budget * share)
        return out

    def cid(self):
        value = "o%d" % self.next_id
        self.next_id += 1
        return value

    # -- one batch -----------------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        latest = {}
        for bar in batch["bars"]:
            sym = bar["symbol"]
            close, open_ = int(bar["c"]), int(bar["o"])
            self.closes[sym].append(close)
            self.intrabar[sym] = close / open_ - 1.0 if open_ > 0 else 0.0
            latest[sym] = close
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        if equity <= 0:
            return []
        self.peak_equity = max(self.peak_equity or equity, equity)
        held = {p["symbol"]: int(p["qty"]) for p in account["positions"]}
        orders = []

        # Trailing stops run every bar, rebalance or not.
        stopped = set()
        for sym, qty in held.items():
            close = self.closes[sym][-1] if self.closes[sym] else None
            if close is None:
                continue
            self.peaks[sym] = max(self.peaks.get(sym, close), close)
            if close < TRAIL_STOP * self.peaks[sym]:
                orders.append({"side": "sell", "client_id": self.cid(), "symbol": sym, "qty": str(qty),
                               "max_slippage_bps": SLIPPAGE_BPS})
                stopped.add(sym)
                self.benched_until[sym] = self.seq + BENCH_BARS
                self.peaks.pop(sym, None)
        for sym in list(self.peaks):
            if sym not in held:
                self.peaks.pop(sym, None)

        if self.seq % REBALANCE_EVERY != 0:
            self.orders_sent += len(orders)
            return orders

        # Late in the window, make sure the minimum-trades guardrail is met.
        band = TRADE_BAND
        if self.seq >= 48 and self.orders_sent < 10:
            band = 0.015

        want = self.targets(equity, held)
        for sym in self.symbols:
            if sym in stopped:
                continue
            qty = held.get(sym, 0)
            value = self.position_value(sym, qty, latest)
            goal = int(want.get(sym, 0.0) * equity)
            drift = goal - value
            if drift < -band * equity and qty > 0:
                sell_qty = qty if goal == 0 else max(1, qty * (-drift) // value)
                orders.append({"side": "sell", "client_id": self.cid(), "symbol": sym,
                               "qty": str(min(sell_qty, qty)),
                               "max_slippage_bps": SLIPPAGE_BPS})
            elif drift > band * equity and sym in latest:
                room = int(MAX_WEIGHT * equity) - value
                spend = min(drift, room, int(cash * 0.98))
                if spend >= MIN_NOTIONAL:
                    orders.append({"side": "buy", "client_id": self.cid(), "symbol": sym,
                                   "notional_quote_units": str(spend),
                                   "max_slippage_bps": SLIPPAGE_BPS})
                    cash -= spend
        self.orders_sent += len(orders)
        return orders[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders}, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()

"""
Market simulator: an agent-based prediction market you can run thousands of times.

Each market has hidden "true odds" that move as news arrives (a Brownian motion that decides
the outcome at the close). An LMSR market maker always quotes a price. Simulated traders arrive
at random and trade by simple rules:

  informed       see the true odds with some error and bet when the price looks wrong
  noise          bet a random side, a random amount
  longshot       buy whichever side is cheap (under 20 cents), like a lottery ticket
  momentum       buy whatever has risen over the last few steps

Your bot trades every step with one strategy (--bot):
  sell_longshots, buy_longshots, momentum, fade, informed, none
or your own: write a function in this file (see STRATEGIES) and pass its name.

It reports who made money (each trader type, your bot, the market maker, fees), whether prices
were honest (calibration), and how fast prices found the truth. Everything is seeded: the same
--seed gives the same run.

Usage
  python market_simulator.py
  python market_simulator.py --scenario lottery --bot sell_longshots --markets 1000
  python market_simulator.py --sweep --bot fade          # every scenario, 5 seeds each

Scenarios: balanced, smart, lottery, momentum, fees, thin (or set the crowd yourself:
--informed 30 --noise 40 --longshot 10 --momentum 5 --error 0.08 --b 150 --fee 0.07).

Outputs: a printed report, plus sim_out/summary.csv and sim_out/calibration.csv.
Pure Python, no data downloads. Results describe these simulated traders, not real ones.
"""

import argparse
import csv
import math
import os
import random

SCENARIOS = {
    "balanced": dict(informed=20, error=0.10, noise=40, longshot=15, momentum=10, rate=3, b=100, fee=0.0),
    "smart":    dict(informed=60, error=0.05, noise=10, longshot=0,  momentum=0,  rate=3, b=100, fee=0.0),
    "lottery":  dict(informed=10, error=0.10, noise=20, longshot=50, momentum=5,  rate=3, b=100, fee=0.0),
    "momentum": dict(informed=10, error=0.10, noise=20, longshot=5,  momentum=50, rate=3, b=100, fee=0.0),
    "fees":     dict(informed=20, error=0.10, noise=40, longshot=15, momentum=10, rate=3, b=100, fee=0.07),
    "thin":     dict(informed=20, error=0.10, noise=40, longshot=15, momentum=10, rate=1, b=30,  fee=0.0),
}
TYPES = ["informed", "noise", "longshot", "momentum"]
LOOKBACK = 5            # steps used by momentum traders and the momentum bots
BOT_CAP = 50            # most your bot spends in one market


# =====================================================================
# LMSR market maker
# =====================================================================

def lse(a, b):
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def cost_fn(qy, qn, b):
    return b * lse(qy / b, qn / b)


def price_yes(qy, qn, b):
    return 1 / (1 + math.exp((qn - qy) / b))


def shares_for(qy, qn, b, yes, points):
    """Shares that cost exactly `points` (bisection on the LMSR cost)."""
    base = cost_fn(qy, qn, b)
    cost = (lambda s: cost_fn(qy + s, qn, b) - base) if yes else (lambda s: cost_fn(qy, qn + s, b) - base)
    lo, hi = 0.0, 1.0
    while cost(hi) < points and hi < 1e7:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cost(mid) < points else (lo, mid)
    return lo


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# =====================================================================
# your bot's strategies: f(view) -> (side, points) or None
#   view: price (YES), past (YES price LOOKBACK steps ago), truth (true odds, only for the
#   informed bot), cash, room (points left to spend in this market), rng
# =====================================================================

def bot_sell_longshots(v):
    if v["price"] < 0.10:
        return ("no", 5)
    if v["price"] > 0.90:
        return ("yes", 5)


def bot_buy_longshots(v):
    if v["price"] < 0.10:
        return ("yes", 5)
    if v["price"] > 0.90:
        return ("no", 5)


def bot_momentum(v):
    d = v["price"] - v["past"]
    if d > 0.04:
        return ("yes", 10)
    if d < -0.04:
        return ("no", 10)


def bot_fade(v):
    d = v["price"] - v["past"]
    if d > 0.04:
        return ("no", 10)
    if d < -0.04:
        return ("yes", 10)


def bot_informed(v):
    q = min(0.99, max(0.01, v["truth"] + v["rng"].gauss(0, 0.05)))
    p = v["price"]
    if q > p + 0.05:
        return ("yes", min(25, v["cash"] * 0.25 * (q - p) / (1 - p)))
    if q < p - 0.05:
        return ("no", min(25, v["cash"] * 0.25 * (p - q) / p))


def bot_none(v):
    return None


STRATEGIES = {"sell_longshots": bot_sell_longshots, "buy_longshots": bot_buy_longshots,
              "momentum": bot_momentum, "fade": bot_fade, "informed": bot_informed, "none": bot_none}


# =====================================================================
# the simulation
# =====================================================================

def simulate(markets=300, steps=60, rate=3, b=100, fee=0.0, informed=20, error=0.10, noise=40,
             longshot=15, momentum=10, bot="sell_longshots", seed=7):
    rng = random.Random(seed)
    strategy = STRATEGIES[bot]
    pop = [{"type": t, "cash": 1000.0} for t, n in zip(TYPES, (informed, noise, longshot, momentum)) for _ in range(n)]
    you = {"cash": 1000.0, "trades": 0, "cost": 0.0, "paid": 0.0}
    type_cost = dict.fromkeys(TYPES, 0.0)
    type_paid = dict.fromkeys(TYPES, 0.0)
    mm = fees = 0.0
    n_trades = 0
    cal = [[0, 0.0, 0] for _ in range(10)]            # n, sum of prices, YES wins
    disc = [[0, 0.0, 0.0] for _ in range(10)]         # n, market error, best possible error
    equity = [1000.0]

    def poisson(lam):
        k, p, limit = 0, 1.0, math.exp(-lam)
        while True:
            p *= rng.random()
            if p <= limit:
                return k
            k += 1

    for _ in range(markets):
        c = rng.gauss(0, 0.9)
        w = qy = qn = 0.0
        pos = {}                                       # trader index (or "you") -> [yes, no]
        spent_you = 0.0
        hist, truth = [], []

        def trade(who, key, yes, points):
            nonlocal qy, qn, mm, fees, n_trades
            points = min(points, who["cash"])
            if points < 0.5:
                return
            s = shares_for(qy, qn, b, yes, points)
            avg = points / s
            f = fee * s * avg * (1 - avg)
            if points + f > who["cash"]:
                return
            if yes:
                qy += s
            else:
                qn += s
            who["cash"] -= points + f
            mm += points
            fees += f
            n_trades += 1
            pos.setdefault(key, [0.0, 0.0])[0 if yes else 1] += s
            if key == "you":
                who["trades"] += 1
                who["cost"] += points + f
            else:
                type_cost[who["type"]] += points + f
            return points

        for st in range(steps):
            t = st / steps
            true_p = phi((w - c) / math.sqrt(1 - t))
            p = price_yes(qy, qn, b)
            hist.append(p)
            truth.append(true_p)
            for _ in range(poisson(rate) if pop else 0):
                i = rng.randrange(len(pop))
                tr = pop[i]
                p = price_yes(qy, qn, b)
                kind = tr["type"]
                if kind == "informed":
                    q = min(0.99, max(0.01, true_p + rng.gauss(0, error)))
                    if q > p + 0.03:
                        trade(tr, i, True, min(60, tr["cash"] * 0.25 * (q - p) / (1 - p)))
                    elif q < p - 0.03:
                        trade(tr, i, False, min(60, tr["cash"] * 0.25 * (p - q) / p))
                elif kind == "noise":
                    trade(tr, i, rng.random() < 0.5, 1 - math.log(1 - rng.random()) * 8)
                elif kind == "longshot":
                    if p < 0.2:
                        trade(tr, i, True, 2 + rng.random() * 8)
                    elif p > 0.8:
                        trade(tr, i, False, 2 + rng.random() * 8)
                    elif rng.random() < 0.3:
                        trade(tr, i, rng.random() < 0.5, 2 + rng.random() * 8)
                else:
                    d = p - hist[max(0, len(hist) - 1 - LOOKBACK)]
                    if d > 0.03:
                        trade(tr, i, True, 10)
                    elif d < -0.03:
                        trade(tr, i, False, 10)
            if spent_you < BOT_CAP:
                p = price_yes(qy, qn, b)
                view = {"price": p, "past": hist[max(0, len(hist) - 1 - LOOKBACK)], "truth": true_p,
                        "cash": you["cash"], "room": BOT_CAP - spent_you, "rng": rng}
                order = strategy(view)
                if order:
                    side, pts = order
                    done = trade(you, "you", side == "yes", min(pts, BOT_CAP - spent_you))
                    spent_you += done or 0
            w += rng.gauss(0, math.sqrt(1 / steps))

        out = 1 if w > c else 0
        for st, (p, tp) in enumerate(zip(hist, truth)):
            k = min(9, int(p * 10))
            cal[k][0] += 1
            cal[k][1] += p
            cal[k][2] += out
            d = min(9, int(st / steps * 10))
            disc[d][0] += 1
            disc[d][1] += (p - out) ** 2
            disc[d][2] += (tp - out) ** 2
        for key, (ys, ns) in pos.items():
            pay = ys if out else ns
            mm -= pay
            if key == "you":
                you["cash"] += pay
                you["paid"] += pay
            else:
                pop[key]["cash"] += pay
                type_paid[pop[key]["type"]] += pay
        equity.append(you["cash"])

    counts = dict(zip(TYPES, (informed, noise, longshot, momentum)))
    types = []
    for t in TYPES:
        if counts[t]:
            members = [x for x in pop if x["type"] == t]
            pnl = type_paid[t] - type_cost[t]
            types.append({"type": t, "traders": counts[t], "pnl": pnl, "per_trader": pnl / counts[t],
                          "ahead": sum(1 for x in members if x["cash"] > 1000)})
    return {"types": types, "market_maker": mm, "fees": fees, "trades": n_trades,
            "bot": {"pnl": you["paid"] - you["cost"], "risked": you["cost"], "trades": you["trades"]},
            "calibration": cal, "discovery": disc, "equity": equity,
            "worst_case_mm": -b * math.log(2) * markets}


# =====================================================================
# reporting
# =====================================================================

def report(r, label=""):
    out = [f"Simulation {label}".rstrip(), f"{r['trades']:,} trades"]
    out.append(f"\n  {'who':18} {'traders':>8} {'P&L':>11} {'per trader':>11} {'ahead':>8}")
    for t in r["types"]:
        out.append(f"  {t['type']:18} {t['traders']:8} {t['pnl']:11,.0f} {t['per_trader']:11,.0f} {t['ahead']:>4}/{t['traders']}")
    out.append(f"  {'market maker':18} {1:8} {r['market_maker']:11,.0f} {'':>11} (worst case {r['worst_case_mm']:,.0f})")
    out.append(f"  {'fees (exchange)':18} {'':8} {r['fees']:11,.0f}")
    bot = r["bot"]
    ret = bot["pnl"] / bot["risked"] * 100 if bot["risked"] else 0
    out.append(f"  {'your bot':18} {1:8} {bot['pnl']:11,.0f}   {bot['trades']} trades, {ret:+.1f}% on {bot['risked']:,.0f} risked")
    out.append("\n  calibration (price vs how often YES won)")
    for i, (n, ps, wins) in enumerate(r["calibration"]):
        if n:
            out.append(f"    {i * 10:>3}-{i * 10 + 10:<3}c  n={n:7,}  avg price {ps / n:.3f}  won {wins / n:.3f}")
    out.append("\n  price discovery (Brier error by tenth of the market's life; lower is better)")
    out.append("    market  " + " ".join(f"{m / n:.3f}" for n, m, _ in r["discovery"] if n))
    out.append("    best    " + " ".join(f"{bst / n:.3f}" for n, _, bst in r["discovery"] if n))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, default="balanced")
    ap.add_argument("--bot", choices=STRATEGIES, default="sell_longshots")
    ap.add_argument("--markets", type=int, default=300)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep", action="store_true", help="every scenario x 5 seeds, summary only")
    for k in ("informed", "noise", "longshot", "momentum"):
        ap.add_argument(f"--{k}", type=int, help=f"number of {k} traders (overrides the scenario)")
    for k in ("error", "b", "fee", "rate"):
        ap.add_argument(f"--{k}", type=float, help=f"override the scenario's {k}")
    a = ap.parse_args()

    os.makedirs("sim_out", exist_ok=True)
    rows = []
    runs = [(s, seed) for s in SCENARIOS for seed in range(1, 6)] if a.sweep else [(a.scenario, a.seed)]
    for scen, seed in runs:
        cfg = dict(SCENARIOS[scen])
        for k in ("informed", "noise", "longshot", "momentum", "error", "b", "fee", "rate"):
            if getattr(a, k) is not None:
                cfg[k] = getattr(a, k)
        for k in ("informed", "noise", "longshot", "momentum"):
            cfg[k] = int(cfg[k])
        r = simulate(markets=a.markets, steps=a.steps, bot=a.bot, seed=seed, **cfg)
        row = {"scenario": scen, "seed": seed, "bot": a.bot, "bot_pnl": round(r["bot"]["pnl"], 1),
               "bot_risked": round(r["bot"]["risked"], 1), "market_maker": round(r["market_maker"], 1),
               "fees": round(r["fees"], 1), **{f"{t['type']}_pnl": round(t["pnl"], 1) for t in r["types"]}}
        rows.append(row)
        if not a.sweep:
            print(report(r, f"({scen}, bot={a.bot}, seed={seed}, {a.markets} markets)"))
            with open(os.path.join("sim_out", "calibration.csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["bucket", "n", "avg_price", "yes_rate"])
                for i, (n, ps, wins) in enumerate(r["calibration"]):
                    if n:
                        wr.writerow([f"{i * 10}-{i * 10 + 10}c", n, round(ps / n, 4), round(wins / n, 4)])
    if a.sweep:
        print(f"Your bot ({a.bot}) across scenarios, 5 seeds each:")
        for scen in SCENARIOS:
            rs = [x for x in rows if x["scenario"] == scen]
            pnl = sum(x["bot_pnl"] for x in rs)
            risk = sum(x["bot_risked"] for x in rs)
            wins = sum(1 for x in rs if x["bot_pnl"] > 0)
            print(f"  {scen:10} P&L {pnl:9,.0f} on {risk:9,.0f} risked ({pnl / risk * 100 if risk else 0:+.1f}%), "
                  f"profitable in {wins}/5 seeds")
    keys = list(dict.fromkeys(k for x in rows for k in x))
    with open(os.path.join("sim_out", "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()

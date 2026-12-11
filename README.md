# Prediction market simulator

An agent-based prediction market in one Python file, with no dependencies and no data to download.

Each market has hidden true odds that move as news arrives. An LMSR market maker always quotes a price. Simulated traders arrive at random:

| Trader | Behaviour |
|---|---|
| Informed | sees the true odds with some error, bets when the price looks wrong |
| Noise | bets a random side, a random amount |
| Longshot | buys whatever is cheap, like a lottery ticket |
| Momentum | buys whatever has been rising |

You add a bot with a strategy, run hundreds of markets, and see who made money, whether prices were honest (calibration), and how fast they found the truth. Every run is seeded, and every run's profits and losses add up to exactly zero.

```
python market_simulator.py
python market_simulator.py --scenario lottery --bot sell_longshots
python market_simulator.py --sweep --bot fade          # every scenario, 5 seeds each
```

Scenarios: `balanced`, `smart`, `lottery`, `momentum`, `fees`, `thin`. Or set the crowd yourself: `--informed 30 --noise 40 --longshot 10 --momentum 5 --error 0.08 --b 150 --fee 0.07`.

## Add your own strategy

```python
def bot_my_idea(v):
    # v: price (YES), past (price a few steps ago), cash, room (points left this market)
    if v["price"] < 0.2 and v["price"] > v["past"]:
        return ("yes", 10)          # side and points to spend, or None to pass

STRATEGIES["my_idea"] = bot_my_idea
```

Then `python market_simulator.py --sweep --bot my_idea`. A strategy that only wins in one scenario or one seed usually isn't robust.

## What it shows (try these)

- `--scenario lottery --bot sell_longshots` vs `--bot buy_longshots`: the same market, opposite sides of the longshot bias.
- `--scenario momentum --bot fade`: when momentum chasers overshoot, fading them can pay.
- `--fee 0.07`: watch thin edges disappear.

Sample output is in `examples/`.

## Want to test on real markets?

This simulator is the free part of the [Prediction Market Research Kit](https://dylancook8.gumroad.com/l/research-kit), which adds backtests that run on settled Kalshi markets at real bid/ask prices with fees and out-of-sample holdouts, a makers-vs-takers analysis, weather-market tools, and a guide to the seven ways backtests lie.

MIT licensed. Research and education only, not financial advice. Built by Dylan Cook, quantitative finance at Stevens Institute of Technology.

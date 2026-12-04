# Market-Making Simulator: Avellaneda–Stoikov, Adverse Selection, RL

A NumPy simulator of a single-asset market maker that reproduces Avellaneda–Stoikov (2008), measures what inventory-aware quoting buys over a fixed spread, adds informed order flow, and benchmarks a tabular Q-learning agent against the exact dynamic-programming optimum. Main findings: inventory skew halves PnL dispersion (Sharpe 5.2 → 10.0) but does not address adverse selection, which is a negative expected value per fill and is fixed only by pricing it into the spread; and the RL agent's +7.8 reward edge over A-S under informed flow comes mostly from exploiting a simulator mechanic, not from a strategy that transfers.

Chinese write-up with per-milestone detail: [README.md](README.md).

## Model

- Mid price: arithmetic random walk, $S_{t+1} = S_t + \sigma\sqrt{\Delta t}\,\varepsilon_t$.
- Fills: each side fills independently each step with probability $\lambda(\delta)\Delta t$, $\lambda(\delta) = A e^{-k\delta}$, one unit per fill.
- Parameters from the paper: $S_0=100$, $\sigma=2$, $\Delta t=0.005$, 200 steps ($T=1$), $A=140$, $k=1.5$.
- PnL is mark-to-market (cash + $q \cdot S$). "Sharpe" = mean / std of terminal PnL across paths (not annualised).
- Adverse selection (`InformedMarket`): each fill is informed with probability π; the mid then jumps permanently by κ against the market maker. Expected cost per fill $c = \pi\kappa$.

## Core results

| Question | Setup | Result | Reference |
|---|---|---|---|
| Does the simulator match the paper? | A-S γ=0.1 vs symmetric spread with the same average half-spread (δ=0.746); 2000 paths | A-S **65.0 ± 6.5**; symmetric 68.3 ± 13.2 | Paper Table 1: **64.95 ± 6.52**; 68.44 ± 13.43 |
| What does inventory control buy? | Same run; all strategies share random numbers | Sharpe 9.98 vs 5.19; mean max drawdown 1.07 vs 5.62; mean \|q_T\| 2.4 vs 6.6 | A-S gives up ~5% of mean PnL |
| Adverse selection (π=0.5, κ=2, c=1) | 2000 paths | Fixed δ=0.746: **−4.0 ± 79.4** (spread captured +68.2, inventory MTM −72.2). A-S: 23.1 ± 16.3. A-S widened by c: 23.1 ± **9.9** | Without informed flow: 67.8 ± 13.8 (fixed), 64.8 ± 6.8 (A-S) |
| RL vs DP optimum, plain market | Reward = ΔPnL − 0.01·q²; exact expected reward | Q-learning **60.9**; A-S 61.0 | DP optimum on the same action grid: **62.0** |
| RL vs DP optimum, informed market | Same | Q-learning **27.4**; A-S 18.8; A-S + c 19.6 | DP optimum: **29.4** |
| Do the RL gains transfer? | Same policies scored under a control model: fixed loss c per fill, independent of inventory direction | Q-learning **−1.4**; A-S + c 10.9 | DP optimum (re-solved): 11.4 |

Takeaways:

1. **Inventory risk is a variance problem; adverse selection is a mean problem.** A-S skews quotes by $q\gamma\sigma^2(T-t)$ to keep inventory near zero, which cuts dispersion but leaves every fill's expected value at δ − c. Under informed flow the fixed spread still captures the same spread (+68.2) and loses it all on inventory marked to market.
2. **The fix is in the spread, not the skew.** Maximising $(\delta - c)e^{-k\delta}$ gives $\delta^* = c + 1/k$: the optimal half-spread shifts out by exactly c. In the fixed-spread δ sweep the empirical optimum moves from 0.67 to ≈1.5 (slightly below 1.67 because simultaneous bid and ask fills cancel their impacts).
3. **RL matches A-S where A-S is near-optimal and beats it where the simulator can be exploited.** In the plain market the DP ceiling is only 1.0 above A-S and the agent ties A-S. In the informed market the agent's edge disappears under the control model (−1.4 vs 10.9 for A-S + c), i.e. it learned the simulator's rules.

![A-S vs fixed spread](experiments/figures/m5_compare.png)

*A-S (γ=0.1) vs a fixed spread with the same average half-spread, 2000 paths. Terminal PnL (top left), terminal inventory (top right), inventory paths under identical randomness (bottom left), A-S quote skew following inventory on one path (bottom right).*

![Adverse selection](experiments/figures/m6_adverse_selection.png)

*Informed flow (κ=2). Mean PnL vs informed share π (top left); PnL split into spread captured vs inventory mark-to-market at π=0.5 (top right); fixed-spread mean PnL vs δ, with the optimum shifting from 1/k toward c + 1/k (bottom left); terminal PnL distributions (bottom right).*

## Why the numbers can be trusted

- **Paper replication.** A-S and the symmetric benchmark match Avellaneda–Stoikov Table 1 within Monte Carlo error (65.0 ± 6.5 vs 64.95 ± 6.52).
- **Common random numbers.** Random draws do not depend on the quotes, so every strategy in a comparison sees identical price paths and fill draws; differences come from the strategy alone.
- **38 unit tests**, including terminal variance = σ²·T, empirical fill rate = $Ae^{-k\delta}\Delta t$, zero-volatility PnL = δ × fills exactly, PnL = spread captured + inventory MTM, and the RL environment reproducing the vectorised simulator path by path.
- **Exact values for RL.** `mm_sim/dp.py` computes each deterministic policy's expected reward and the optimal policy by dynamic programming (checked against Monte Carlo), so RL comparisons carry no sampling noise and the DP ceiling rules out an evaluation leak (agent 27.4 < optimum 29.4).
- **RL evaluation protocol.** 5 training seeds per market (seed-to-seed std of test reward 0.19 plain, 0.26 informed); 1000 held-out test episodes (seeds 100000–100999) used once, identical for all strategies. Paired difference vs A-S: −0.14 (SE ≈ 0.13) plain, +7.8 (SE ≈ 0.5) informed.

## How to reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # numpy, matplotlib, pytest
.venv/bin/python -m pytest -q                                         # 38 tests
```

| Experiment | Command | Output |
|---|---|---|
| Fixed-spread baseline | `.venv/bin/python experiments/m3_fixed_spread.py` | `experiments/figures/m3_fixed_spread.png` |
| A-S vs fixed spread, γ sweep | `.venv/bin/python experiments/m5_compare.py` | `m5_compare.png`, `m5_gamma_sweep.png` |
| Adverse selection | `.venv/bin/python experiments/m6_adverse_selection.py` | `m6_adverse_selection.png` |
| RL environment baselines | `.venv/bin/python experiments/m7_env_demo.py` | table in terminal |
| Q-learning: train + evaluate | `.venv/bin/python experiments/rl1_q_learning.py` | `rl_training_curves.png`, `rl_policy.png`; a few minutes on a 10-process pool |
| Q-learning: re-evaluate without retraining | `.venv/bin/python experiments/rl1_q_learning.py --eval-only` | reuses the Q-tables a training run wrote to `experiments/results/rl/` (not committed; run training first) |
| Interactive quoting game (human vs A-S) | `.venv/bin/python play.py` (`--informed`, `--seed N`, `--hint`) | terminal game; bot score references: `experiments/game_benchmarks.py` |
| Real-data calibration (Binance BTCUSDT/ETHUSDT) | `python data/download_binance.py` then `.venv/bin/python experiments/calibrate_real.py` | `calibration_real.png`; ~60 MB of data downloaded to `data/cache/` (not committed) |

Seeds are fixed in each script; a fresh clone reproduces the numbers above exactly. Code: `mm_sim/market.py` (price and fills), `strategies.py` (fixed, A-S, widened), `simulator.py` (vectorised loop), `metrics.py`, `env.py` / `vec_env.py` (gym-style env), `rl.py` (double Q-learning), `dp.py` (exact DP).

## Real-data calibration

Binance spot aggTrades for BTCUSDT and ETHUSDT, 2026-11-28 to 11-30 (4.2M trades); units are bps and seconds. A virtual quote at ref ± δ is re-posted every second (ref = median of the last 5 trade prices; the spread is one tick) and counts as filled when a taker trade reaches it.

- **Parameters.** σ = 0.5–1.0 bps/√s, k = 0.9–1.5 per bp, A = 0.11–0.26 per s. Over a one-hour session, σ√T·k = 49, versus 3 under the paper's parameters: inventory risk dominates spread income.
- **A-S vs fixed spread holds, more strongly.** Re-running M5 with BTC parameters: Sharpe 6.05 vs 0.67 at γ = 0.001 (paper parameters: 9.98 vs 5.19).
- **Adverse selection holds, but widening by a constant c does not fix it.** The 10-second markout is −1.2 to −1.7 bps per fill at every δ from 0.25 to 4 bps for both symbols (−0.97 to −1.40 day by day at δ = 1 bp). Re-quoting every 0.1 s or every 10 s instead of every 1 s still loses 1.15–2.33 bps per fill, so the loss does not come from slow re-quoting. In A-S a fill at δ leaves the mid unchanged; in the data the price has to travel δ to reach the quote, then moves about 1.2 bps further. So c(δ) ≈ δ + 1.2 rather than a constant. The constant-c model predicts +91 bps·units/hour at its optimum δ* = 2.09 bps; the data gives −143 at δ = 2 and is negative at every δ.

![Real-data calibration](experiments/figures/calibration_real.png)

*Fill intensity with exponential fit for 0.5 / 1 / 5 s windows (top left); markout vs horizon (top right); expected hourly PnL of a fixed spread, model vs data (bottom left); A-S vs fixed spread with BTC-calibrated parameters (bottom right).*

## Limitations

- **Adverse-selection model.** In `InformedMarket` the direction of the post-fill jump is set by which side filled, and informed traders are attracted by a closer quote exactly as uninformed ones are. When A-S is long it moves its ask closer → more ask fills → more upward jumps → the remaining long inventory gains. Part of A-S's smaller loss relative to the fixed spread is therefore an artefact of the model. Real informed traders know the direction before they trade, independent of the market maker's inventory, and inventory skew does not help against them.
- **Consequence for RL.** The Q-learning agent was trained in this environment and exploits the same mechanic: it skews more steeply than the DP optimum to close inventory into same-side jumps. Under the flat-cost control model (fixed loss c per fill), A-S + c is near-optimal (10.9 vs 11.4) and the agent scores −1.4. The informed-market result shows what a policy trained in a simulator can exploit, not a tradable edge.
- **Calibration data.** Trades only, no order book: the mid is a proxy and queue position is unknown. The fill rule assumes the front of the queue, which is optimistic, because touch-and-bounce fills are the profitable ones. No fees. Fills are not Poisson: k falls from 1.41 to 0.74 as the window grows from 0.5 to 5 s, so A and k are reported for a 1 s re-quote interval. Three days, two crypto spot symbols.
- **Hyperparameter selection.** RL hyperparameters were chosen with training seed 0 and the DP exact values, which is an effectively infinite validation set available only in a simulator. Test seeds were used once.

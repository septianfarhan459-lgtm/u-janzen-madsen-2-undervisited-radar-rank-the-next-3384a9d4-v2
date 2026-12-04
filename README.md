# Undervisited Radar: Rank the Next Roblox Breakout

Entry for make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500 total,
1st $151). The program reads one JSON snapshot of Roblox game records from
the input dir and writes a ranked shortlist (at most 10 game ids under
25,000 total visits) expected to pass 100,000 visits within the following
30 days.

## How it works

An ensemble of three rankers, combined by percentile rank:

1. **Logistic model** on 21 per-game features (growth shape, staying power,
   week drift), fitted offline on the 12 public practice snapshots.
   The strongest signals are the log-linear growth slope on nonzero days,
   the last-3-day level, and the platform drift.
2. **Smooth-growth score**: R² × log(last-3-day mean) + slope. Steady
   growers score high; one-day spikes score low.
3. **30-day projection**: last-3-day mean extrapolated at the fitted log
   slope (clamped to [-0.1, 0.35]) over 30 days, divided by the visits
   still needed to reach 100k.

Slope and R² are shrunk toward 0 when few nonzero days exist
(shrink = (nz − 1) / (nz + 2)): a 2-day launch fits a perfect line through
two points, so without shrinkage those launches crowd out real growers.
Brand-new 1-day launches still get a real chance (they broke out in 6/52
practice cases), via their level, favorites share and session length.

Two structural rules, both read off the practice set:

- **Spike veto**: a game that fell 50%+ from its 14-day peak never broke
  out (0/590), and neither did any game with a single-day jump of 5×+
  (0/238). Their logistic probability is pinned near zero.
- **No-breakout weeks**: the platform drift (median last-3-days /
  first-3-days of the 14-day window over established games) cleanly
  separates the week kinds — no-breakout weeks sit at drift ≤ 0.79,
  every breakout week at ≥ 0.89. Below 0.84 the program outputs an empty
  list, which is the only passing answer on a no-breakout week.

List length is chosen by maximising the expected DCG score under the
logistic probabilities, so quiet weeks get short lists and viral weeks
get the full 10.

## Verification (clean-room rebuild, verified with an independent scorer
implementing the DCG formula from competition.yaml, all 13 public examples)

| case | score | bar | result |
| ---- | ----- | --- | ------ |
| ex1  | 1.0000 | 1.0 | pass |
| p01  | 0.3869 | 0.4 | fail |
| p02  | 0.4693 | 0.4 | pass |
| p03  | 0.7654 | 0.4 | pass |
| p04  | 0.6992 | 0.4 | pass |
| p05  | 0.6367 | 0.4 | pass |
| p06  | 0.7349 | 0.4 | pass |
| p07  | 0.7001 | 0.4 | pass |
| p08  | 0.9266 | 0.4 | pass |
| p09  | 0.9052 | 0.4 | pass |
| p10  | 1.0000 | 1.0 | pass |
| p11  | 1.0000 | 1.0 | pass |
| p12  | 1.0000 | 1.0 | pass |

Practice mean 0.7687 (0.7865 over all 13 examples); 12/13 pass.
Leave-one-case-out estimate before the final fit was 0.7323 / 11 of 12,
so the model generalises rather than memorising the practice set. p01
is the one miss: one of its two breakouts is a 3-day-old launch whose
daily visits were already declining at the snapshot (an unpredictable
late riser).

Runtime: ~0.2 s per case (cap 2 s).
Deterministic: two runs produce byte-identical outputs. Pure Node.js
stdlib, no network, no randomness.

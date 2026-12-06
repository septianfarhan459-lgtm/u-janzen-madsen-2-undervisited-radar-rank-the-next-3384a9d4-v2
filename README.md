# Undervisited Radar: Rank the Next Roblox Breakout

An offline program that reads one snapshot of Roblox game records and writes
a ranked shortlist (at most 10) of the games under 25,000 total visits most
likely to pass 100,000 visits within the following 30 days.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty ($500 in USDC).

## How it works

1. **De-spike.** A single day's visits more than 3x the day before it is a
   spike that fades within days: in all 12 public practice snapshots, none
   of the 242 games with such a jump broke out. The daily series is cut at
   the first such jump and everything after it is ignored.
2. **Rank by a 30-day projection.** Each game's recent level (mean of the
   last three clean days) is grown forward 30 days at its fitted log-linear
   growth rate, shrunk by `(nz - 1) / (nz + 2)` so a rate fitted on only a
   couple of nonzero days is not trusted, with daily visits capped at
   20,000. Games rank by log(projected 30-day gain / visits still needed
   to reach 100,000).
3. **List length by expected score.** A logistic model fitted on the 12
   public practice snapshots gives each game a breakout probability. The
   number of breakouts is modelled as a Poisson-binomial draw from those
   probabilities, conditioned on at least two breakouts (a week with
   breakouts has 2-4 in a quiet week, 4-8 normal, 11-18 viral), and the
   list length 1-10 maximising the expected checker score is picked.
   Separately, the platform drift of the established games (median
   week-over-week daily visits of games at 25,000 visits or more) tells a
   week where nothing broke out from one where games did: the practice
   no-breakout weeks drift at 0.84-0.87 against 0.92-0.98 for quiet weeks,
   so a drift below 0.895 lists nothing at all (any pick in such a week
   scores 0).

## Running it

The entrypoint is `main.ts`, run by Node.js 22 (type stripping, no build
step). It reads every `*.in` snapshot in `MAKEFUN_INPUT_DIR` (`/input` by
default) and writes `<id>.out` with `{"ranked": [...]}` to
`MAKEFUN_OUTPUT_DIR` (`/output` by default):

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Pure arithmetic, no randomness, no network, no clock: two runs on the same
input write byte-identical output, in about 30 ms per case against the 2 s
cap.

## Validation

Scored with the kit's own checker on the 13 public examples:
mean **0.7621**, **12 of 13 pass** (only p01 fails, at 0.2463 — a week whose
two breakouts are a flat game that starts rising only after the snapshot
and a new launch whose first days fall, neither visible in the snapshot).
Leave-one-case-out (refit on 11 cases, grade the held-out one): mean
0.7599, 11 of 12 pass.

## License

MIT. See `LICENSE`.

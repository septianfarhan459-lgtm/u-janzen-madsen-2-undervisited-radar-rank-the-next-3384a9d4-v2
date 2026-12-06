// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within 30 days.
//
// How it works, in three parts:
//
// 1. De-spike. A single day's visits more than 3x the day before it is a spike
//    that fades within days: in all 12 public practice snapshots, not one of
//    the 242 games with such a jump broke out. So the daily series is cut at
//    the first such jump and everything after it is ignored; the level and
//    trend are read from the days before the spike.
//
// 2. Rank by a 30-day projection. Each game's recent level (mean of the last
//    three clean days) is grown forward 30 days at its fitted log-linear
//    growth rate, shrunk by (nz - 1) / (nz + 2) so a rate fitted on only a
//    couple of nonzero days is not trusted, with daily visits capped at
//    20,000. Games are ranked by log(projected 30-day gain / visits still
//    needed to reach 100,000). A fitted logistic model (weights below,
//    fitted on the 12 public practice snapshots) supplies a breakout
//    probability per game, used only to decide how many games to list.
//
// 3. List length by expected score. The number of breakouts in a week is
//    modelled as a Poisson-binomial draw from the per-game probabilities,
//    conditioned on at least two breakouts (a week with breakouts has 2-4 in
//    a quiet week, 4-8 normal, 11-18 viral, by the simulation's design), and
//    the list length 1..10 maximising the expected checker score is picked.
//    Separately, the platform drift of the established games (median
//    last-week / first-week daily visits of games at 25,000 visits or more)
//    tells a week where nothing broke out from one where games did: the
//    practice no-breakout weeks drift at 0.84-0.87, quiet weeks at 0.92-0.98,
//    so a drift below 0.895 lists nothing at all (any pick in such a week
//    scores 0).
//
// The program reads every *.in snapshot in MAKEFUN_INPUT_DIR (/input) and
// writes <id>.out with {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (/output).
// Pure arithmetic, no randomness, no network, no clock: two runs on the same
// input write byte-identical output.
//
// Validation on the kit's 13 public examples, scored with the kit's own
// checker (examples/reference/checker/pack/main.ts): mean 0.7621, 12 of 13
// pass at their bars (only p01 fails at 0.2463, a week whose two breakouts
// are a flat game that starts rising only after the snapshot and a new
// launch whose first days fall — neither is visible in the snapshot).
// Leave-one-case-out (refit the logistic on 11 cases, grade the held-out
// one): mean 0.7599, 11 of 12 pass. About 30 ms per case against the 2 s cap.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";

const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const HORIZON_DAYS = 30;
const MAX_PICKS = 10;
const DAILY_CAP_RANK = 20000; // cap on projected daily visits, ranking projection
const DAILY_CAP_PROB = 6000; // cap on projected daily visits, probability features
const SPIKE_RATIO = 3; // a day >= 3x the day before it is a spike
const SPIKE_FLOOR = 5; // ...provided the day before it had at least 5 visits
const DRIFT_CENTRE = 0.895; // drift below this lists nothing
const DRIFT_SCALE = 0.012;
const DCG = Array.from({ length: MAX_PICKS }, (_, i) => 1 / Math.log2(i + 2));

// Logistic model fitted on the 12 public practice snapshots (features are
// standardised with MU/SD, then scored with W and BIAS). It is used only to
// estimate each game's breakout probability for the list-length choice.
const BIAS = -6.488627;
const W = [
  0.514331, 0.554234, 0.330449, -0.18329, -0.463338, 1.264486, -0.367528,
  0.039535, 0.364968, 0.560946, -0.237327, 0.485379, 0.144443, 0.162196,
  -0.21486, 0.31595, -0.029609, -0.251861, 0.776921, -0.224252, -0.210142,
  -0.048466, 0.134917,
];
const MU = [
  4.552017, 4.585749, 4.448811, 0.002502, 0.111798, 0.001884, 0.412718,
  0.655092, 0.052467, 2.459892, 3.572775, -3.493768, 0.010915, 8.0567,
  0.819754, 0.033732, 0.406831, 0.758242, -0.003871, 0.104086, 0.316955,
  -2.427641, 0.967496,
];
const SD = [
  1.451108, 1.480233, 1.401951, 0.09139, 0.210253, 0.054698, 0.351081,
  1.391705, 0.029847, 0.620091, 1.581743, 1.479766, 1.765038, 1.745118,
  0.293257, 0.234359, 0.324861, 0.164091, 0.129143, 0.305372, 0.945719,
  1.315078, 0.109446,
];

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 1;
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Cut the series at the first spike jump; a spike is a day at least 3x the
// day before it (the day before having at least 5 visits, so tiny counts do
// not count). A jump from zero is a launch, not a spike.
function cleanSeries(d: number[]): {
  series: number[];
  spiked: boolean;
  jump: number;
} {
  for (let i = 1; i < d.length; i++) {
    if (d[i - 1] >= SPIKE_FLOOR && d[i] >= SPIKE_RATIO * d[i - 1]) {
      return { series: d.slice(0, i), spiked: true, jump: d[i] / d[i - 1] };
    }
  }
  return { series: [...d], spiked: false, jump: 0 };
}

// Log-linear fit of log(daily) on the nonzero days: slope and R^2.
function logFit(d: number[]): { slope: number; r2: number } {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) {
      xs.push(i);
      ys.push(Math.log(d[i]));
    }
  }
  if (xs.length < 2) return { slope: 0, r2: 0 };
  const mx = mean(xs);
  const my = mean(ys);
  let sxy = 0;
  let sxx = 0;
  for (let k = 0; k < xs.length; k++) {
    sxy += (xs[k] - mx) * (ys[k] - my);
    sxx += (xs[k] - mx) * (xs[k] - mx);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  let ssTot = 0;
  let ssRes = 0;
  for (let k = 0; k < xs.length; k++) {
    ssTot += (ys[k] - my) * (ys[k] - my);
    const fit = my + slope * (xs[k] - mx);
    ssRes += (ys[k] - fit) * (ys[k] - fit);
  }
  return { slope, r2: ssTot > 0 ? 1 - ssRes / ssTot : 0 };
}

// Log-linear fit of log(daily + 1) over every day of the series.
function slopeAll(d: number[]): number {
  const n = d.length;
  if (n < 2) return 0;
  const ys = d.map((x) => Math.log(x + 1));
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

// Projected 30-day gain: the level grown at the (shrunk) daily log rate,
// daily visits capped.
function project(level: number, rate: number, cap: number): number {
  let total = 0;
  let day = level;
  const s = clamp(rate, -0.05, 0.35);
  for (let t = 0; t < HORIZON_DAYS; t++) {
    total += day;
    day = Math.min(cap, day * Math.exp(s));
  }
  return total;
}

function sigmoid(z: number): number {
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

// Median week-over-week drift of the established games: the platform's own
// drift for this week. Falls back to 1 (flat) when there are none.
function weekDrift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    if (g.visits >= ELIGIBLE_VISITS && d.length >= 14) {
      ratios.push((mean(d.slice(7)) + 5) / (mean(d.slice(0, 7)) + 5));
    }
  }
  return median(ratios);
}

// The 23 features the logistic model takes, in the order its weights expect.
function features(
  g: Game,
  drift: number,
): { x: number[]; rankScore: number } {
  const d0 = g.daily_visits;
  const v = g.visits;
  const { series: d, spiked, jump } = cleanSeries(d0);
  const n = d.length;
  const take = (k: number) => Math.max(1, Math.min(k, n));
  const last3 = mean(d.slice(-take(3)));
  const last1 = d[n - 1];
  const last7 = mean(d.slice(-take(7)));
  const first7 = mean(d.slice(0, take(7)));
  const nz = d.filter((x) => x > 0).length;
  const { slope, r2 } = logFit(d);
  const shrunk = nz >= 1 ? slope * ((nz - 1) / (nz + 2)) : 0;
  const growth = (last7 + 5) / (first7 + 5);
  const mxd = d.length === 0 ? 0 : Math.max(...d);
  const need = (BREAKOUT_VISITS - v) / HORIZON_DAYS;
  const projProb = project(last3, shrunk, DAILY_CAP_PROB);
  const projRank = project(last3, shrunk, DAILY_CAP_RANK);
  let imax = 0;
  for (let i = 1; i < n; i++) if (d[i] > d[imax]) imax = i;
  const after =
    imax < n - 1 ? mean(d.slice(imax + 1)) : mxd;
  const decline = after / Math.max(1, mxd);
  const x = [
    Math.log(last3 + 1),
    Math.log(last1 + 1),
    Math.log(last7 + 1),
    slope,
    slopeAll(d),
    shrunk,
    Math.max(0, r2),
    Math.log(growth),
    g.favorites / Math.max(1, v),
    Math.log(Math.max(1e-9, g.avg_session_min)),
    Math.log(Math.max(1, g.days_since_release)),
    Math.log((last3 + 1) / need),
    Math.log((projProb + 1) / need),
    Math.log(projProb + 1),
    nz / 14,
    Math.log((last1 + 1) / (last3 + 1)),
    Math.log((mxd + 1) / (last3 + 1)),
    decline,
    Math.log(drift),
    spiked ? 1 : 0,
    spiked ? Math.log(jump + 1) : 0,
    Math.log((v + projProb + 1) / BREAKOUT_VISITS),
    n / 14,
  ];
  return { x, rankScore: Math.log((projRank + 1) / need) };
}

function breakoutProbability(x: number[]): number {
  let z = BIAS;
  for (let i = 0; i < W.length; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
  return sigmoid(z);
}

// Distribution of min(T, 10), T the number of breakouts, from the per-game
// probabilities (Poisson-binomial, dynamic programming over the games).
function breakoutCountDist(probs: number[]): number[] {
  const dp = new Array<number>(MAX_PICKS + 1).fill(0);
  dp[0] = 1;
  for (const p of probs) {
    const next = new Array<number>(MAX_PICKS + 1).fill(0);
    for (let m = 0; m <= MAX_PICKS; m++) {
      if (dp[m] === 0) continue;
      next[m] += dp[m] * (1 - p);
      next[Math.min(MAX_PICKS, m + 1)] += dp[m] * p;
    }
    for (let m = 0; m <= MAX_PICKS; m++) dp[m] = next[m];
  }
  return dp;
}

// Pick the list length 1..10 that maximises the expected checker score,
// with the breakout count conditioned on a breakout week (at least two
// breakouts; at least one when fewer than two games are eligible at all).
function chooseLength(ranked: string[], probs: Map<string, number>): number {
  const all = [...probs.values()];
  const dist = breakoutCountDist(all);
  const tmin = all.length >= 2 ? 2 : 1;
  let tot = 0;
  for (let m = tmin; m <= MAX_PICKS; m++) tot += dist[m];
  if (tot <= 0) {
    if (ranked.length === 0) return 0;
    const best = Math.max(...all);
    return best >= 0.05 ? 1 : 0;
  }
  const cond = dist.map((d, m) => (m >= tmin ? d / tot : 0));
  const top = ranked.slice(0, MAX_PICKS).map((id) => probs.get(id) ?? 0);
  let bestK = 1;
  let bestE = -1;
  for (let k = 1; k <= Math.min(MAX_PICKS, ranked.length); k++) {
    let gain = 0;
    for (let i = 0; i < k; i++) gain += top[i] * DCG[i];
    let expected = 0;
    for (let m = tmin; m <= MAX_PICKS; m++) {
      if (cond[m] === 0) continue;
      let ideal = 0;
      for (let i = 0; i < Math.max(k, m); i++) ideal += DCG[i];
      expected += (cond[m] * gain) / ideal;
    }
    if (expected > bestE) {
      bestE = expected;
      bestK = k;
    }
  }
  return bestK;
}

function rankSnapshot(snapshot: unknown): string[] {
  if (
    snapshot === null ||
    typeof snapshot !== "object" ||
    !Array.isArray((snapshot as { games?: unknown }).games)
  ) {
    return [];
  }
  const raw = (snapshot as { games: unknown[] }).games;
  const games: Game[] = [];
  for (const g of raw) {
    if (g === null || typeof g !== "object") continue;
    const gg = g as Record<string, unknown>;
    const daily = gg.daily_visits;
    if (
      typeof gg.id !== "string" ||
      typeof gg.visits !== "number" ||
      !Number.isFinite(gg.visits) ||
      !Array.isArray(daily) ||
      daily.length === 0 ||
      daily.some((x) => typeof x !== "number" || !Number.isFinite(x))
    ) {
      continue;
    }
    games.push({
      id: gg.id,
      visits: gg.visits,
      favorites:
        typeof gg.favorites === "number" && Number.isFinite(gg.favorites)
          ? gg.favorites
          : 0,
      avg_session_min:
        typeof gg.avg_session_min === "number" &&
        Number.isFinite(gg.avg_session_min)
          ? gg.avg_session_min
          : 0,
      days_since_release:
        typeof gg.days_since_release === "number" &&
        Number.isFinite(gg.days_since_release)
          ? gg.days_since_release
          : 1,
      daily_visits: daily as number[],
    });
  }

  const drift = weekDrift(games);
  // A week where nothing broke out: list nothing, any pick scores 0.
  const weekHasBreakouts =
    1 / (1 + Math.exp(-(drift - DRIFT_CENTRE) / DRIFT_SCALE)) >= 0.5;
  if (!weekHasBreakouts) return [];

  const eligible = games.filter((g) => g.visits < ELIGIBLE_VISITS);
  if (eligible.length === 0) return [];

  const probs = new Map<string, number>();
  const scored: { id: string; rankScore: number }[] = [];
  for (const g of eligible) {
    const { x, rankScore } = features(g, drift);
    probs.set(g.id, breakoutProbability(x));
    scored.push({ id: g.id, rankScore });
  }
  scored.sort((a, b) =>
    b.rankScore !== a.rankScore
      ? b.rankScore - a.rankScore
      : a.id < b.id
        ? -1
        : a.id > b.id
          ? 1
          : 0,
  );
  const ranked = scored.map((s) => s.id);
  const k = chooseLength(ranked, probs);
  return ranked.slice(0, k);
}

function main(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  let files: string[];
  try {
    files = readdirSync(INPUT_DIR)
      .filter((f) => f.endsWith(".in"))
      .sort();
  } catch (e) {
    process.stderr.write(
      `cannot read input dir ${INPUT_DIR}: ${e instanceof Error ? e.message : String(e)}\n`,
    );
    process.exitCode = 1;
    return;
  }
  for (const file of files) {
    const id = file.slice(0, -".in".length);
    const outPath = join(OUTPUT_DIR, `${id}.out`);
    try {
      const snapshot = JSON.parse(
        readFileSync(join(INPUT_DIR, file), "utf8"),
      ) as unknown;
      const ranked = rankSnapshot(snapshot);
      writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`);
    } catch {
      writeFileSync(outPath, '{"ranked":[]}\n');
    }
  }
}

main();

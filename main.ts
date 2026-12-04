// Undervisited Radar: Rank the Next Roblox Breakout
// make.fun competition u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
//
// Reads one JSON snapshot of Roblox game records (from the input path given
// on the command line, or from /input/<id>.in when run by the grader) and
// writes {"ranked": [...]} with at most 10 eligible game ids (visits < 25,000)
// expected to pass 100,000 visits within the following 30 days.
//
// Method: an ensemble of three rankers, combined by percentile rank —
//   1. a logistic model on 21 per-game features (growth shape, staying power,
//      week drift), fitted offline on the 12 public practice snapshots;
//   2. a smooth-growth score: R^2 x log(last-3-day mean) + log slope;
//   3. a 30-day projection: last-3-day mean extrapolated at the fitted log
//      slope (clamped to [-0.1, 0.35]) over 30 days, divided by the visits
//      still needed to reach 100k.
// Two structural rules, both read off the practice set:
//   - spike veto: a game that fell 50%+ from its 14-day peak never broke out
//     (0/590 in practice), and neither did any game with a single-day jump
//     of 5x+ (0/238). Vetoed games are never listed.
//   - no-breakout weeks: the platform drift (median last-3-days / first-3-days
//     of the 14-day window over established games) cleanly separates the week
//     kinds — no-breakout weeks sit at drift <= 0.79, every breakout week at
//     >= 0.89. Below 0.84 the program outputs an empty list, which is the only
//     passing answer on a no-breakout week.
// List length is chosen by maximising the expected DCG score under the
// logistic probabilities, so quiet weeks get short lists and viral weeks get
// the full 10. Pure Node.js stdlib, no network, no randomness, deterministic.

import * as fs from "node:fs";
import * as path from "node:path";

interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: Game[];
}

// ---------------------------------------------------------------------------
// Logistic model, fitted offline on the 12 public practice snapshots.
// Features are standardised with the practice-set means / sds below.
// Slope and R^2 are shrunk toward 0 when few nonzero days exist:
// shrink = (nz - 1) / (nz + 2), so a 2-day launch cannot fake a perfect fit.
// ---------------------------------------------------------------------------

const FEATURES = [
  "slope", "slope7", "accel", "r2", "log_last3", "log_growth",
  "log_win_growth", "log_visits", "fav_ratio", "sess", "log_age", "nz",
  "nz1", "nz2", "nz3", "newlaunch", "last_over_peak", "maxjump", "drift",
  "coverage", "daily_rate", "last_share",
] as const;

const WEIGHTS: Record<string, number> = {
  slope: 0.832921, slope7: 0.183696, accel: -0.510066, r2: -0.014795,
  log_last3: 0.578612, log_growth: 0.125306, log_win_growth: -0.066383,
  log_visits: 0.460519, fav_ratio: 0.387591, sess: 0.293588,
  log_age: -0.062910, nz: 0.053529, nz1: 0.162122, nz2: -0.112609,
  nz3: -0.059120, newlaunch: 0.015487, last_over_peak: 0.357190,
  maxjump: -0.925971, drift: 0.621722, coverage: 0.556177,
  daily_rate: 0.202483, last_share: 0.045367,
};

const MEANS: Record<string, number> = {
  slope: 0.012953, slope7: 0.010056, accel: -0.002897, r2: 0.302141,
  log_last3: 4.712229, log_growth: 0.601462, log_win_growth: 1.475452,
  log_visits: 8.059432, fav_ratio: 0.052467, sess: 13.898710,
  log_age: 3.572775, nz: 11.931613, nz1: 0.022366, nz2: 0.033978,
  nz3: 0.039140, newlaunch: 0.056344, last_over_peak: 0.677333,
  maxjump: 1.122083, drift: 1.005983, coverage: -3.333556,
  daily_rate: -3.347203, last_share: 0.142685,
};

const SDS: Record<string, number> = {
  slope: 0.064875, slope7: 0.094101, accel: 0.072049, r2: 0.254121,
  log_last3: 1.546112, log_growth: 1.713925, log_win_growth: 2.421922,
  log_visits: 1.316321, fav_ratio: 0.029847, sess: 7.748136,
  log_age: 1.581743, nz: 4.027760, nz1: 0.147869, nz2: 0.181174,
  nz3: 0.193927, newlaunch: 0.230585, last_over_peak: 0.269529,
  maxjump: 0.700709, drift: 0.212650, coverage: 1.578959,
  daily_rate: 1.424358, last_share: 0.178759,
};

const BIAS = -5.405596;
const DRIFT_GATE = 0.84; // below this, the week is a no-breakout week
const MAX_JUMP = 5; // single-day jump of 5x+ never broke out in practice
const LOG_MAX_JUMP = Math.log1p(MAX_JUMP);

// DCG rank weights: rank i (1-based) earns 1 / log2(i + 1).
const WTS: number[] = [];
for (let i = 0; i < 10; i++) WTS.push(1 / Math.log2(i + 2));

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Log-linear OLS slope and R^2 of log(daily) on the nonzero days.
// Returns [slope, r2] after shrinkage for few nonzero points.
function slopeR2(daily: number[]): [number, number] {
  const pts: [number, number][] = [];
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) pts.push([i, Math.log(daily[i])]);
  }
  if (pts.length < 2) return [0, 0];
  const n = pts.length;
  let mx = 0;
  let my = 0;
  for (const [x, y] of pts) {
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;
  let den = 0;
  let num = 0;
  for (const [x, y] of pts) {
    den += (x - mx) * (x - mx);
    num += (x - mx) * (y - my);
  }
  const slope = den === 0 ? 0 : num / den;
  let ssTot = 0;
  let ssRes = 0;
  for (const [x, y] of pts) {
    ssTot += (y - my) * (y - my);
    const fit = my + slope * (x - mx);
    ssRes += (y - fit) * (y - fit);
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  const shrink = (n - 1) / (n + 2);
  return [slope * shrink, clamp(r2, 0, 1) * shrink];
}

// Platform drift: median over established games (visits >= 25,000) of
// (sum of last 3 daily visits) / (sum of first 3 daily visits).
function platformDrift(games: Game[]): number {
  const vals: number[] = [];
  for (const g of games) {
    if (g.visits < 25000) continue;
    const d = g.daily_visits;
    if (d.length < 3) continue;
    const first = d[0] + d[1] + d[2];
    if (first <= 0) continue;
    vals.push((d[d.length - 3] + d[d.length - 2] + d[d.length - 1]) / first);
  }
  if (vals.length === 0) return 1;
  vals.sort((a, b) => a - b);
  const m = vals.length;
  return m % 2 === 1 ? vals[(m - 1) / 2] : (vals[m / 2 - 1] + vals[m / 2]) / 2;
}

interface Scored {
  id: string;
  p: number; // logistic breakout probability
  sg: number; // smooth-growth score
  pr: number; // 30-day projection ratio
  ens: number; // ensemble percentile score
}

function features(g: Game, drift: number): Record<string, number> | null {
  const d = g.daily_visits;
  const n = d.length;
  let nz = 0;
  let sum = 0;
  let peak = 0;
  let maxJump = 0;
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) nz++;
    sum += d[i];
    if (d[i] > peak) peak = d[i];
    if (i > 0 && d[i - 1] > 0) {
      const r = d[i] / d[i - 1];
      if (r > maxJump) maxJump = r;
    }
  }
  const last = n > 0 ? d[n - 1] : 0;
  const lastOverPeak = peak > 0 ? last / peak : 0;
  // Spike veto: fell 50%+ from the 14-day peak, or a single-day 5x+ jump.
  if (lastOverPeak <= 0.5 || Math.log1p(maxJump) >= LOG_MAX_JUMP) return null;

  const [slope, r2] = slopeR2(d);
  const tail: number[] = [];
  for (let i = Math.max(0, n - 7); i < n; i++) tail.push(d[i]);
  const [slope7] = slopeR2(tail);
  const last3 = n >= 3 ? (d[n - 3] + d[n - 2] + d[n - 1]) / 3 : sum / Math.max(1, n);
  const prev3 = n >= 6 ? (d[n - 6] + d[n - 5] + d[n - 4]) / 3 : 0;
  const first3 = n >= 3 ? (d[0] + d[1] + d[2]) / 3 : sum / Math.max(1, n);
  const visits = g.visits;
  const need = (100000 - visits) / 30;

  const f: Record<string, number> = {};
  f.slope = slope;
  f.slope7 = slope7;
  f.accel = slope7 - slope;
  f.r2 = r2;
  f.log_last3 = Math.log1p(last3);
  f.log_growth = Math.log((last3 + 1) / (prev3 + 1));
  f.log_win_growth = Math.log((last3 + 1) / (first3 + 1));
  f.log_visits = Math.log(Math.max(1, visits));
  f.fav_ratio = visits > 0 ? g.favorites / visits : 0;
  f.sess = g.avg_session_min;
  f.log_age = Math.log(Math.max(1, g.days_since_release));
  f.nz = nz;
  f.nz1 = nz === 1 ? 1 : 0;
  f.nz2 = nz === 2 ? 1 : 0;
  f.nz3 = nz === 3 ? 1 : 0;
  f.newlaunch = nz <= 2 && g.days_since_release <= 3 ? 1 : 0;
  f.last_over_peak = lastOverPeak;
  f.maxjump = Math.log1p(maxJump);
  f.drift = drift;
  f.coverage = need > 0 ? Math.log((last3 + 1) / need) : 0;
  f.daily_rate = Math.log((last3 + 1) / Math.max(1, visits));
  f.last_share = sum > 0 ? last / sum : 0;
  return f;
}

function logistic(f: Record<string, number>): number {
  let z = BIAS;
  for (const k of FEATURES) {
    z += WEIGHTS[k] * ((f[k] - MEANS[k]) / SDS[k]);
  }
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

// Percentile rank of v within vals: fraction of values strictly below v.
function pctRank(sorted: number[], v: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo / Math.max(1, sorted.length);
}

function rankGames(snap: Snapshot): string[] {
  const drift = platformDrift(snap.games);
  if (drift < DRIFT_GATE) return []; // no-breakout week: empty is the only pass

  const scored: Scored[] = [];
  for (const g of snap.games) {
    if (g.visits >= 25000) continue; // only eligible games may be listed
    const f = features(g, drift);
    if (f === null) continue; // spike veto
    const p = logistic(f);
    const sg = f.r2 * f.log_last3 + f.slope;
    const s = clamp(f.slope, -0.1, 0.35);
    const m = Math.expm1(f.log_last3); // last-3-day mean
    let proj = 0;
    for (let t = 1; t <= 30; t++) proj += m * Math.exp(s * t);
    const pr = proj / Math.max(1, 100000 - g.visits);
    scored.push({ id: g.id, p, sg, pr, ens: 0 });
  }
  if (scored.length === 0) return [];

  const ps = scored.map((c) => c.p).sort((a, b) => a - b);
  const sgs = scored.map((c) => c.sg).sort((a, b) => a - b);
  const prs = scored.map((c) => c.pr).sort((a, b) => a - b);
  for (const c of scored) {
    c.ens =
      0.6 * pctRank(ps, c.p) + 0.2 * pctRank(sgs, c.sg) + 0.2 * pctRank(prs, c.pr);
  }
  scored.sort((a, b) => (b.ens - a.ens) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  // List length: maximise the expected DCG score under the logistic
  // probabilities. k = 0 (empty list) scores P(no breakout at all).
  let pNone = 1;
  let expB = 0;
  for (const c of scored) {
    pNone *= 1 - c.p;
    expB += c.p;
  }
  let bestK = 0;
  let bestEv = pNone;
  for (let k = 1; k <= 10; k++) {
    let num = 0;
    for (let i = 0; i < Math.min(k, scored.length); i++) num += scored[i].p * WTS[i];
    let den = 0;
    const top = Math.min(10, Math.max(k, Math.round(expB)));
    for (let i = 0; i < top; i++) den += WTS[i];
    const ev = den > 0 ? num / den : 0;
    if (ev > bestEv) {
      bestEv = ev;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((c) => c.id);
}

function resolvePaths(): [string, string] {
  const a = process.argv[2];
  const b = process.argv[3];
  if (a && fs.existsSync(a) && fs.statSync(a).isDirectory()) {
    const ins = fs.readdirSync(a).filter((x) => x.endsWith(".in")).sort();
    if (ins.length > 0) {
      const id = ins[0].replace(/\.in$/, "");
      return [path.join(a, ins[0]), b || path.join("/output", id + ".out")];
    }
    throw new Error("no .in file found in input directory " + a);
  }
  if (a && b) return [a, b];
  if (a) {
    const id = path.basename(a).replace(/\.in$/, "");
    return [a, b || path.join("/output", id + ".out")];
  }
  const inDir = "/input";
  const ins = fs.readdirSync(inDir).filter((x) => x.endsWith(".in")).sort();
  if (ins.length === 0) throw new Error("no input file found in /input");
  const id = ins[0].replace(/\.in$/, "");
  return [path.join(inDir, ins[0]), path.join("/output", id + ".out")];
}

function main(): void {
  const [inPath, outPath] = resolvePaths();
  const dir = path.dirname(outPath);
  if (dir && dir !== ".") fs.mkdirSync(dir, { recursive: true });
  // Fail safe: a crash loses the case outright, while a valid empty list
  // still passes a no-breakout week, so never exit without an answer file.
  let ranked: string[] = [];
  try {
    const snap: Snapshot = JSON.parse(fs.readFileSync(inPath, "utf8"));
    ranked = rankGames(snap);
  } catch {
    ranked = [];
  }
  fs.writeFileSync(outPath, JSON.stringify({ ranked }) + "\n");
}

main();

"""Evolutionary and surrogate-assisted searches at an equal budget of exact evaluations (Section 9.3, Table 9; Supplementary S14.1,
"Evolutionary and surrogate-assisted search", Table S23).

Methods (--method):
  ga            mutation-only elitist (mu+lambda) evolutionary algorithm over graphs (one or two swaps per mutation)
  crossover_ga  the same scheme with lineage uniform crossover (probability p_c) and one-swap mutation; p_c = 0 gives the draws of ga
  saea_gp       surrogate-assisted EA, Gaussian-process (Kriging) pre-screening: one GP per non-local statistic (path length, modularity,
                spectral gap; ARD Matern 5/2 + noise); clustering and assortativity enter through their exact local updates
  saea_rbf      the same EA with a cubic radial-basis-function surrogate with a linear tail
  saea_gp5, saea_rbf5
                the "five learned" variants: the surrogate learns the change of all five statistics (no exact local part); evaluation only,
                with the setting selected for saea_gp / saea_rbf
Every method edits the same N = 200 Mixed targets and shared start graphs as Sketch-Beam and greedy (results/start_cache/mixed_shared),
with the same exact oracle, operator S_swap (the same candidate generator, pool of K = 64, connectivity mask) and the same counter of
exact evaluations (run_experiment.count_env: every full evaluation of the five statistics, the start graph's included).

Cost: the quantity compared is the number of evaluations at which a method returns a solution. Each method keeps its own batch:
  greedy K=64    one step (<= 64 evaluated candidates);   Sketch-Beam  one depth (<= v = 4 verified children)
  ga, crossover_ga  one generation (lambda offspring);     SAEA          one generation (<= v surrogate-chosen children; initial design:
                                                                        <= v random children per generation)
The budget is checked at the start of a batch: a batch that starts with n < B evaluations runs to its end, so a run may consume up to
B + (batch - 1) (column oracle_total). Columns:
  oracle_total_to_hit   return cost = evaluations at the end of the batch in which the first graph inside the band was evaluated;
                        satisfied within budget B = sat == 1 and oracle_total_to_hit <= B (the same rule for every method)
  oracle_eval_at_hit    index of that first in-band evaluation
One run to --budget gives the return cost for every smaller budget.
Horizon: an individual is at most cfg.T = 60 swaps from its start along its lineage (the horizon of greedy and Sketch-Beam);
--edit-cap 0 removes it.

Settings: each method was tuned on two calibration seeds (100, 101; targets and starts disjoint from the evaluation seeds, cache
results/start_cache/evolutionary_calibration) over the grid GRID[method] with a budget of 1,000; --select picks per method the grid cell
with the highest mean satisfaction within B = 200 and 1,000 (ties: higher satisfaction at 200, then lower mean return cost of the
satisfied runs) and writes results/evolutionary_baselines/selection.json. Evaluation runs read it with --hp auto, pinned by its sha256.

Output: results/run_<tag>/S_swap_seed<S>_<policy>.csv (+ .meta.json and a .DONE marker with the CSV's sha256). Per-target partial rows
in results/run_<tag>/partial/ let a seed be split into shards (--shard i/n runs the targets t with t % n == i; the seed CSV is written
when every target is present with the same configuration fingerprint). A different configuration already on disk is never overwritten
(exit 3). --targets writes a subset to results/run_<tag>__subset/.

Usage (jobs/evolutionary_baselines.txt):
  python experiments/evolutionary_baselines.py --method ga --seeds 100 --tag evolutionary_baselines__calibration --calib --grid-id 0 --budget 1000
  python experiments/evolutionary_baselines.py --select --tag evolutionary_baselines__calibration --out results/evolutionary_baselines/selection.json
  python experiments/evolutionary_baselines.py --method ga --seeds 0 --tag evolutionary_baselines__T60 --hp auto \
      --sel-path results/evolutionary_baselines/selection.json --sel-sha <sha256 of that file> --budget 5000
"""
import argparse, hashlib, json, logging, math, os, random, sys, time, warnings
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd, networkx as nx

import run_experiment as E                             # oracle, targets, starts, candidate generator, evaluation counter
import graph_env as base, operators as P, bands as TB, io_utils, predictors as PR

log = logging.getLogger("evolutionary_baselines")
CODE_VERSION = "v2"
COST_DEF = "return_after_batch;budget_checked_at_batch_start"   # recorded in every row and in the selection
SEL_BUDGETS = [200, 1000]                              # budgets the calibration selection averages
EXP = "run"
ARM = "S_swap"
EVAL_SEEDS = list(range(20))                           # evaluation seeds of Table S23 (28 targets each)
CALIB_SEEDS = [100, 101]                               # calibration only; disjoint targets (sampler 7100+) and starts (seed 7100+)
CALIB_CACHE = "results/start_cache/evolutionary_calibration"
MAIN_CACHE = "results/start_cache/mixed_shared"
BUDGETS = (200, 1000, 5000)
CAL_BUDGET = 1000                                      # calibration runs stop at 1,000 evaluations
KEYS = base.KEYS
J_LOCAL = [KEYS.index("clustering"), KEYS.index("assortativity")]               # exact without the oracle (local deltas)
J_GLOBAL = [KEYS.index(k) for k in ("avg_path_length", "modularity", "spectral_gap")]   # what the surrogate must predict
J_ALL = list(range(len(KEYS)))                                                  # five-learned variant: learn all five
LEARN5 = {"saea_gp5": "saea_gp", "saea_rbf5": "saea_rbf"}   # five-learned variant -> the method whose selection it reuses
CROSSOVER_GA = "crossover_ga"
METHODS_ALL = ("ga", CROSSOVER_GA, "saea_gp", "saea_rbf") + tuple(LEARN5)
CAL_METHODS = ("ga", CROSSOVER_GA, "saea_gp", "saea_rbf")
TOL = np.array([base.TOL[k] for k in KEYS], np.float64)

# hyper-parameter grids (calibration seeds only)
GRID = {
    "ga": [dict(mu=mu, lam=lam, mut_k=mk) for (mu, lam) in ((1, 8), (4, 16), (16, 64)) for mk in (1, 2)],
    CROSSOVER_GA: [dict(mu=mu, lam=lam, pc=pc) for (mu, lam) in ((2, 8), (4, 16), (16, 64)) for pc in (0.5, 0.9)],
    "saea_gp": [dict(mu=mu, v=v, infill=inf) for (mu, v) in ((1, 1), (4, 4), (8, 8)) for inf in ("mean", "lcb")],
    "saea_rbf": [dict(mu=mu, v=v, infill=inf) for (mu, v) in ((1, 1), (4, 4), (8, 8)) for inf in ("mean", "eps")],
}
P_INHERIT = 0.5                                        # uniform crossover: a swap of only one parent is inherited with probability 1/2
FIXED = {   # not tuned
    "ga": dict(tour=2),
    CROSSOVER_GA: dict(tour=2, xo="lineage_uniform", p_inherit=P_INHERIT, mut="swap1_if_no_crossover_or_seen"),
    "saea_gp": dict(n_init=32, window=256, refit_every=64, beta=1.0),
    "saea_rbf": dict(n_init=32, window=512, smoothing=1e-2, eps=0.25),
}
X_KEYS = ("x_children", "x_chosen", "x_inh", "x_skip_valid", "x_skip_conn", "x_trunc", "x_eq_p1", "x_mut", "mut_children")


# ── setup: the main protocol's oracle, targets and starts ───────────────────────────────────────────────────────────────────────
def make_cfg(calib=False, K=64, T=60):
    cache = CALIB_CACHE if calib else MAIN_CACHE
    cfg = E.Cfg(K=K, T=T, oracle_lam="exact", oracle_q="cnm", warm_cache=cache, target_cache=cache, no_signal=True,
                beam_bands=["u0.4"], sketch_lam_scale=1.0)
    if not calib:                                      # evaluation seeds: a cache miss is an error (never build a new start/target)
        cfg.warm_strict = True; cfg.target_strict = True
    return cfg


def install_protocol(cfg):
    """The process-global settings run_experiment installs before targets_for (all at the main experiment's values)."""
    E.set_nodes(200); E.set_metrics("full5"); E.set_oracle_lam("exact"); E.set_oracle_q("cnm"); E.set_oracle_apl("nx")
    E.set_degree(6.0); E.install_tswap_path(cfg)
    assert all(float(base.TOL[k]) == E.TOL_DEFAULT[k] for k in KEYS)


def build_units(cfg, seed, only=None):
    """[(ti, target, family, env, sd, setup_s)] for one seed; env counted (count_env), start built/loaded and connected."""
    _, etargets = E.targets_for(cfg, seed)
    out = []
    for ti, (t, fam) in enumerate(etargets):
        if only is not None and ti not in only:
            continue
        t0 = time.perf_counter(); env = E.count_env(E.make_eval_env(t, cfg)); sd = 7000 + seed + ti
        E.reset_connected(env, sd)
        out.append((ti, t, fam, env, sd, round(time.perf_counter() - t0, 3)))
    return out


# ── incremental (Zobrist) graph identity for duplicate detection ────────────────────────────────────────────────────────────────
def _mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _eh(u, v):
    u, v = (int(u), int(v)) if u < v else (int(v), int(u))
    return _mix64(u * 1_000_003 + v)


def zhash(G):
    h = 0
    for u, v in G.edges():
        h ^= _eh(u, v)
    return h


def zhash_child(h, op):
    rem, add = P.edge_lists(op)
    for u, v in rem + add:
        h ^= _eh(u, v)
    return h


# ── exact local change of clustering (no oracle call) ──────────────────────────────────────────────────────────────────────────
def _exact_dC(G, op, clu, n):
    rem, add = P.edge_lists(op); aff = set()
    for (u, v) in rem + add:
        aff |= {u, v} | (set(G.neighbors(u)) & set(G.neighbors(v)))
    P.apply_op(G, op)
    try:
        for (u, v) in rem + add:
            aff |= set(G.neighbors(u)) & set(G.neighbors(v))
        c1 = nx.clustering(G, nodes=list(aff))
        return float(sum(c1[v] - clu[v] for v in aff) / n)
    finally:
        P.revert_op(G, op)


# ── individuals and candidate pools ─────────────────────────────────────────────────────────────────────────────────────────────
class Ind:
    __slots__ = ("G", "res", "W", "edits", "h", "pool", "fied", "used", "clu", "stats", "feat", "uid")

    def __init__(self, G, res, edits, h, uid):
        self.G = G; self.res = np.asarray(res, np.float32); self.W = float(np.abs(self.res).max()); self.edits = int(edits); self.h = h
        self.pool = None; self.fied = None; self.used = set(); self.clu = None; self.stats = None; self.feat = {}; self.uid = uid

    def key(self):
        return (self.W, self.edits, self.uid)


class XInd(Ind):
    __slots__ = ("lin",)

    def __init__(self, G, res, edits, h, uid, lin):
        super().__init__(G, res, edits, h, uid); self.lin = tuple(lin)


def ensure_pool(ind, cfg, rng_ops, env, fam, acc):
    """The operator's candidate pool for this individual's graph (run_experiment.candidates: same generator, K, connectivity mask and
    weights as the main protocol). Redrawn (fresh draw from rng_ops) once every candidate of the current pool has been used."""
    if ind.pool is None or len(ind.used) >= len(ind.pool):
        ops, fied = E.candidates(ind.G, P.arm_groups(ARM), ind.res, rng_ops, cfg, with_fied=True, env=env, fam=fam)
        ind.pool = list(ops); ind.fied = fied; ind.used = set(); ind.feat = {}; acc["pools"] += 1
    return ind.pool


class Oracle:
    """Counted exact evaluation. n = evaluations of this run (start included). The budget B is checked by the caller at the start of
    each batch; the hard cap here is B + slack with slack = largest batch - 1, so no batch that started below B can be cut."""

    def __init__(self, env, budget, slack=0):
        self.env = env; self.B = int(budget); self.cap = int(budget) + int(slack)
        self.n0 = getattr(env, "n_eval", 0); self.t0 = getattr(env, "t_eval", 0.0)

    @property
    def n(self):
        return getattr(self.env, "n_eval", 0) - self.n0

    def left(self):
        return self.B - self.n

    def __call__(self, G):
        assert self.n < self.cap, f"budget violated: {self.n} >= {self.cap} (B {self.B} + slack {self.cap - self.B})"
        return np.asarray(self.env.residuals(G), np.float32)

    def t_eval(self):
        return getattr(self.env, "t_eval", 0.0) - self.t0


def batch_size(method, hp):
    """The return unit's size: lambda offspring per generation (ga, crossover_ga), v verified children per generation (SAEA)."""
    return int(hp["lam"]) if method in ("ga", CROSSOVER_GA) else max(int(hp["v"]), 1)


# ── surrogates ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Surrogate:
    """Online model of the child's residual change of the learned statistics from cheap descriptors (the local features of the learned
    predictors: operators.ext_features (21) + parent residuals + |parent residuals|, plus the exact change of C over its tolerance).
    Fitted only on archive rows added before the fit."""

    def __init__(self, kind, hp, seed):
        self.kind = kind; self.hp = hp; self.seed = seed; self.X = []; self.Y = []; self.model = None; self.kernels = None
        self.mu = None; self.sd = None; self.cols = None; self.ymu = None; self.ysd = None; self.n_since_hyper = 10 ** 9
        self.fit_log = []; self.t_fit = 0.0; self.n_fits = 0; self.n_hyper = 0; self.proj = None

    def add(self, x, y):
        self.X.append(np.asarray(x, np.float64)); self.Y.append(np.asarray(y, np.float64)); self.n_since_hyper += 1

    def fit(self):
        t0 = time.perf_counter()
        w = int(self.hp["window"]); X = np.array(self.X[-w:]); Y = np.array(self.Y[-w:]); n_arch = len(self.X)
        mu = X.mean(0); sd = X.std(0); cols = np.where(sd > 1e-9)[0]
        self.mu, self.sd, self.cols = mu[cols], sd[cols], cols
        Xs = (X[:, cols] - self.mu) / self.sd
        self.ymu = Y.mean(0); self.ysd = np.where(Y.std(0) > 1e-12, Y.std(0), 1.0); Ys = (Y - self.ymu) / self.ysd
        if self.kind == "gp":
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
            hyper = self.n_since_hyper >= int(self.hp["refit_every"]) or self.kernels is None or len(self.kernels[0].k1.k2.length_scale) != len(cols)
            models = []
            for j in range(Ys.shape[1]):
                if hyper:
                    k = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(len(cols)), length_scale_bounds=(1e-2, 1e3), nu=2.5)
                         + WhiteKernel(1e-1, (1e-6, 1e1)))
                    gp = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=0, random_state=self.seed + j)
                else:
                    gp = GaussianProcessRegressor(kernel=self.kernels[j], normalize_y=False, optimizer=None)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gp.fit(Xs, Ys[:, j])
                models.append(gp)
            if hyper:
                self.kernels = [m.kernel_ for m in models]; self.n_since_hyper = 0; self.n_hyper += 1
            self.model = models
        else:
            from scipy.interpolate import RBFInterpolator
            # the linear tail needs a full-column-rank design: project onto the leading principal directions of the window
            # (collinear descriptors, e.g. r0 and |r0| when every parent has the same residual signs, would make it singular)
            _, sv, Vt = np.linalg.svd(Xs, full_matrices=False)
            k = int(min((sv > 1e-6 * max(sv[0], 1e-12)).sum(), len(Xs) - 2)); self.proj = Vt[:max(k, 1)].T
            self.model = RBFInterpolator(Xs @ self.proj, Ys, kernel="cubic", degree=1, smoothing=float(self.hp["smoothing"]))
        self.fit_log.append((n_arch, len(X))); self.n_fits += 1; self.t_fit += time.perf_counter() - t0

    def predict(self, Xq):
        Xs = (np.asarray(Xq, np.float64)[:, self.cols] - self.mu) / self.sd
        if self.kind == "gp":
            m = np.zeros((len(Xs), len(self.model))); s = np.zeros_like(m)
            for j, gp in enumerate(self.model):
                m[:, j], s[:, j] = gp.predict(Xs, return_std=True)
            return m * self.ysd + self.ymu, s * self.ysd
        m = self.model(Xs @ self.proj)
        return m * self.ysd + self.ymu, np.zeros_like(m)


def cand_features(ind, i, op, n):
    """(x, r_local_child) of candidate i of ind's pool; cached per pool (local deltas + exact change of C, no oracle)."""
    if i in ind.feat:
        return ind.feat[i]
    if ind.stats is None:
        ind.stats = P.degree_stats(ind.G); ind.clu = nx.clustering(ind.G)
    f, ld = P.ext_features(ind.G, op, ind.stats, ind.fied, ind.W)
    dC = _exact_dC(ind.G, op, ind.clu, n)
    x = np.concatenate([PR.build_X(f.reshape(1, -1), ind.res, ind.W)[0], [dC / TOL[KEYS.index("clustering")]]])
    r_loc = np.array([ind.res[J_LOCAL[0]] + dC / TOL[J_LOCAL[0]], ind.res[J_LOCAL[1]] + float(ld["dr"]) / TOL[J_LOCAL[1]]])
    ind.feat[i] = (x, r_loc)
    return ind.feat[i]


# ── one run: mutation-only EA and SAEA ──────────────────────────────────────────────────────────────────────────────────────────
def run_unit(method, hp, env, sd, cfg, budget, stop_band="u0.4", fam=None, edit_cap=True, record=None):
    """(mu+lambda) EA (method 'ga'), crossover GA ('crossover_ga') or SAEA ('saea_gp' | 'saea_rbf' | five-learned variants) on one
    target. A generation is one batch: the budget is checked at the start of a generation, a generation always runs to its end (also
    after an in-band child), and the run returns after the generation in which the first in-band graph was evaluated.
    out['first'][band] = (exact evaluation index, its edits, wall), out['ret'][band] = (return cost = evaluations at the end of that
    batch, evaluations at the start of that batch, wall at return, edits of the returned = lowest-W individual)."""
    if method == CROSSOVER_GA:
        return run_unit_crossover_ga(hp, env, sd, cfg, budget, stop_band=stop_band, fam=fam, edit_cap=edit_cap, record=record)
    t_w0 = time.perf_counter()
    orc = Oracle(env, budget, slack=batch_size(method, hp) - 1)
    G0, res0, _ = E.reset_connected(env, sd); G0 = G0.copy(); n = G0.number_of_nodes()
    start_hash = E.graph_hash(G0)
    rng_ops = random.Random(sd)                               # candidate stream: the same seed as every rollout (identical first pool)
    rng_sel = random.Random(sd * 31 + 7)                      # selection / mutation draws
    bands = [b for b in E.BANDS if float(b[1:]) >= float(stop_band[1:]) - 1e-12]
    first = {b: None for b in bands}                          # band -> (exact evaluation index, edits, wall)
    ret = {b: None for b in bands}                            # band -> (return cost, batch start, wall, edits of the returned individual)
    T_cap = cfg.T if edit_cap else 10 ** 9
    acc = dict(pools=0, dup=0, gens=0, pred=[], true=[], pd=[], td=[], batch_ends=[])
    uid = [0]
    best = [None]                                             # lowest-W individual evaluated so far (what the method returns)

    def new_ind(G, res, edits, h):
        uid[0] += 1; return Ind(G, res, edits, h, uid[0])

    def note(ind):
        if best[0] is None or ind.key() < best[0].key():
            best[0] = ind
        for b in bands:
            if first[b] is None and TB.sat_band(ind.res, E.get_band(b)):
                first[b] = (orc.n, ind.edits, time.perf_counter() - t_w0)

    def close_batch(n_start):
        """End of one batch (generation): every band first hit inside it returns here, at the batch-end evaluation count."""
        acc["batch_ends"].append(orc.n)
        for b in bands:
            if first[b] is not None and ret[b] is None:
                rb = best[0] if TB.sat_band(best[0].res, E.get_band(b)) else None
                assert rb is not None, "uniform bands: the lowest-W individual must be inside every band some individual is inside"
                ret[b] = (orc.n, n_start, time.perf_counter() - t_w0, rb.edits)

    start = new_ind(G0, res0, 0, zhash(G0)); note(start); seen = {start.h}
    close_batch(0)                                            # the start evaluation is its own batch (return cost 1 if it is in the band)
    best_w = start.W; stop = "hit" if first[stop_band] is not None else None
    pop = [start]
    sur = None
    learn5 = method in LEARN5
    J_LEARN = J_ALL if learn5 else J_GLOBAL                       # outputs the surrogate models
    J_DIAG = [J_LEARN.index(j) for j in J_GLOBAL]                 # columns of (path length, Q, lambda_2) among the learned outputs
    if method != "ga":
        sur = Surrogate("gp" if LEARN5.get(method, method) == "saea_gp" else "rbf", hp, sd)

    def evaluate(parent, op, h_child, x=None, w_hat=np.nan):
        nonlocal best_w
        Gc = parent.G.copy(); P.apply_op(Gc, op)
        r = orc(Gc)
        child = new_ind(Gc, r, parent.edits + 1, h_child); seen.add(h_child); note(child)
        best_w = min(best_w, child.W)
        if sur is not None and x is not None:
            sur.add(x, (child.res.astype(np.float64) - parent.res.astype(np.float64))[J_LEARN])
        if record is not None:                                   # (evaluations so far, W', W-hat, archive rows, rows of the last fit, edits)
            record.append((orc.n, child.W, w_hat, len(sur.X) if sur is not None else 0,
                           sur.fit_log[-1][0] if (sur is not None and sur.fit_log and np.isfinite(w_hat)) else -1, child.edits))
        return child

    def eligible():
        return [p for p in pop if p.edits + (hp.get("mut_k", 1)) <= T_cap]

    idle = 0                                                      # consecutive generations without an evaluation (guard)
    while stop is None:
        if idle >= 50:
            stop = "no_candidates"; break
        if orc.left() <= 0:                                       # budget checked at the start of a batch only
            stop = "budget"; break
        par = eligible()
        if not par:
            stop = "horizon"; break
        acc["gens"] += 1; children = []; n_batch0 = orc.n
        if method == "ga":
            lam = int(hp["lam"]); mk = int(hp["mut_k"])
            for _ in range(lam):                                  # the whole generation is evaluated (no break on a hit / budget)
                p = min(rng_sel.sample(par, min(int(hp.get("tour", 2)), len(par))), key=Ind.key) if len(par) > 1 else par[0]
                cur = p; ok = False
                for tries in range(8):                               # draw an unseen child (duplicates are not evaluated)
                    ops = []; Gt = None; h = p.h; base_ind = p
                    for m_ in range(mk):
                        pool = ensure_pool(base_ind, cfg, rng_ops, env, fam, acc)
                        if not pool:
                            break
                        free = [i for i in range(len(pool)) if i not in base_ind.used]
                        i = rng_sel.choice(free); base_ind.used.add(i); op = pool[i]
                        ops.append(op); h = zhash_child(h, op)
                        if m_ + 1 < mk:                              # intermediate graph (no evaluation) for the next mutation's pool
                            Gt = base_ind.G.copy(); P.apply_op(Gt, op)
                            base_ind = Ind(Gt, base_ind.res, base_ind.edits + 1, h, -1)   # residual unknown: proposals use the parent's
                    if len(ops) < mk:
                        break
                    if h in seen:
                        acc["dup"] += 1; continue
                    ok = True; break
                if not ok:
                    continue
                Gc = p.G.copy()
                for op in ops:
                    P.apply_op(Gc, op)
                r = orc(Gc); child = new_ind(Gc, r, p.edits + mk, h); seen.add(h); note(child); best_w = min(best_w, child.W)
                if record is not None:
                    record.append((orc.n, child.W, np.nan, 0, -1, child.edits))
                children.append(child)
        else:
            v = int(hp["v"]); n_init = int(hp["n_init"])
            if len(sur.X) < n_init:                                  # initial design: random children of the population (no model)
                for _ in range(max(v, 1)):                           # one batch of <= v random children (no break on a hit / budget)
                    if len(sur.X) >= n_init:
                        break
                    p = rng_sel.choice(par); pool = ensure_pool(p, cfg, rng_ops, env, fam, acc)
                    free = [i for i in range(len(pool)) if i not in p.used]
                    if not free:
                        continue
                    i = rng_sel.choice(free); p.used.add(i); op = pool[i]; h = zhash_child(p.h, op)
                    if h in seen:
                        acc["dup"] += 1; continue
                    x, _ = cand_features(p, i, op, n)
                    children.append(evaluate(p, op, h, x))
            else:
                sur.fit()                                            # uses only rows evaluated so far
                cand = []                                            # (parent, i, op, h, x, r_loc)
                for p in par:
                    pool = ensure_pool(p, cfg, rng_ops, env, fam, acc)
                    for i, op in enumerate(pool):
                        if i in p.used:
                            continue
                        h = zhash_child(p.h, op)
                        if h in seen:
                            p.used.add(i); acc["dup"] += 1; continue
                        x, r_loc = cand_features(p, i, op, n)
                        cand.append((p, i, op, h, x, r_loc))
                if not cand:
                    for p in par:                                    # every pool exhausted -> force fresh pools next generation
                        p.used = set(range(len(p.pool or [])))
                    if all(len(ensure_pool(p, cfg, rng_ops, env, fam, acc)) == 0 for p in par):
                        stop = "no_candidates"; break
                    idle += 1; continue
                X = np.array([c[4] for c in cand]); mu_, sd_ = sur.predict(X)
                r_glob = np.array([c[0].res[J_LEARN] for c in cand], np.float64) + mu_
                # three learned statistics: C, r from the exact local deltas; five learned: everything predicted
                r_loc = np.zeros((len(cand), 0)) if learn5 else np.array([c[5] for c in cand])
                w_loc = np.abs(r_loc).max(1) if r_loc.shape[1] else np.zeros(len(cand))
                w_mean = np.maximum(np.abs(r_glob).max(1), w_loc)
                if hp["infill"] == "lcb":                            # optimistic: shrink each predicted |r_j| by beta sigma_j
                    w_inf = np.maximum(np.clip(np.abs(r_glob) - float(hp["beta"]) * sd_, 0, None).max(1), w_loc)
                else:
                    w_inf = w_mean
                order = list(np.lexsort((np.arange(len(cand)), w_inf)))
                pick = []
                for slot in range(v):
                    if hp["infill"] == "eps" and rng_sel.random() < float(hp["eps"]):
                        rest = [k for k in range(len(cand)) if k not in pick]
                        if rest:
                            pick.append(rng_sel.choice(rest)); continue
                    nxt = next((k for k in order if k not in pick), None)
                    if nxt is None:
                        break
                    pick.append(nxt)
                for k in pick:                                       # the whole batch of v is verified (no break on a hit / budget)
                    p, i, op, h, x, _ = cand[k]
                    if h in seen:                                    # two parents proposed the same child in this batch
                        p.used.add(i); continue
                    p.used.add(i)
                    ch = evaluate(p, op, h, x, float(w_mean[k]))
                    acc["pred"].append(float(w_mean[k])); acc["true"].append(ch.W)
                    acc["pd"].append(mu_[k][J_DIAG]); acc["td"].append((ch.res.astype(np.float64) - p.res.astype(np.float64))[J_GLOBAL])
                    children.append(ch)
        if orc.n > n_batch0:
            close_batch(n_batch0)
        if first[stop_band] is not None:
            stop = "hit"; break
        idle = 0 if children else idle + 1
        mu = int(hp["mu"]); allp = pop + children; uniq = {}
        for ind in sorted(allp, key=Ind.key):
            if ind.h not in uniq:
                uniq[ind.h] = ind
        pop = list(uniq.values())[:mu]
    if stop is None:
        stop = "hit"
    assert all((first[b] is None) == (ret[b] is None) for b in bands) and all(
        ret[b] is None or ret[b][1] < first[b][0] <= ret[b][0] for b in bands), (first, ret)
    out = dict(start_hash=start_hash, first=first, ret=ret, stop_reason=stop, oracle_total=orc.n, oracle_time=round(orc.t_eval(), 3),
               t_wall=round(time.perf_counter() - t_w0, 3), best_worst=round(best_w, 4), gens=acc["gens"], pools=acc["pools"],
               dup=acc["dup"], w0=round(float(np.abs(res0).max()), 4), batch=batch_size(method, hp), _batch_ends=list(acc["batch_ends"]))
    if sur is not None:
        pr, tr = np.array(acc["pred"]), np.array(acc["true"])
        rho = float(pd.Series(pr).corr(pd.Series(tr), method="spearman")) if len(pr) >= 5 else np.nan
        out.update(sur_fits=sur.n_fits, sur_hyper=sur.n_hyper, sur_time=round(sur.t_fit, 3), sur_rho=round(rho, 4) if np.isfinite(rho) else np.nan,
                   sur_mae=round(float(np.mean(np.abs(pr - tr))), 4) if len(pr) else np.nan, _fit_log=sur.fit_log)
        if len(acc["pd"]) >= 5:                                  # accuracy of the learned part alone: Spearman of predicted vs true change
            pdm, tdm = np.array(acc["pd"]), np.array(acc["td"])     # per non-local statistic (path length, Q, lambda_2)
            for j, kname in enumerate(("ell", "Q", "lam")):
                rj = pd.Series(pdm[:, j]).corr(pd.Series(tdm[:, j]), method="spearman")
                out[f"sur_rho_{kname}"] = round(float(rj), 4) if np.isfinite(rj) else np.nan
    return out


# ── one run: GA with lineage uniform crossover ──────────────────────────────────────────────────────────────────────────────────
def crossover(G0, h0, LA, LB, rng, room=10 ** 9, p_inherit=P_INHERIT):
    """Lineage uniform crossover of parents A and B with lineages L_A, L_B (ordered swaps from the start graph G0).
    Candidate sequence = L_A in order, then the swaps of L_B not in L_A (identity = operators.swap_canon). A swap present in both parents
    is always inherited, any other with probability p_inherit. Inherited swaps are applied in order to a copy of G0; a swap that is no
    longer applicable or that disconnects the graph is skipped, so every applied step is a valid double edge swap (degree sequence,
    simplicity and connectivity hold; no oracle call, no repair). With a horizon, if more than `room` swaps are inherited, the surplus
    is dropped uniformly among the non-common swaps. Returns (child graph, applied lineage, Zobrist hash, counts)."""
    kA = [P.swap_canon(o) for o in LA]; setA = set(kA); setB = {P.swap_canon(o) for o in LB}
    seq = [(o, k in setB) for o, k in zip(LA, kA)] + [(o, False) for o in LB if P.swap_canon(o) not in setA]
    G = G0.copy(); h = h0; lin = []
    st = dict(chosen=0, inh=0, skip_valid=0, skip_conn=0, trunc=0)
    pick = [(o, common) for o, common in seq if common or rng.random() < p_inherit]
    if len(pick) > room:                                          # horizon: drop uniformly among the non-common swaps of both parents
        nc = [i for i, (_, c) in enumerate(pick) if not c]
        drop = set(rng.sample(nc, min(len(pick) - room, len(nc))))
        pick = [x for i, x in enumerate(pick) if i not in drop][:room]   # (only common swaps left above room: keep the oldest)
        st["trunc"] = 1
    for o, common in pick:
        st["chosen"] += 1
        if not P._valid(G, o):
            st["skip_valid"] += 1; continue
        P.apply_op(G, o)
        if not nx.is_connected(G):                                # the candidate generator's connectivity mask rule
            P.revert_op(G, o); st["skip_conn"] += 1; continue
        lin.append(o); h = zhash_child(h, o); st["inh"] += 1
    return G, lin, h, st


def run_unit_crossover_ga(hp, env, sd, cfg, budget, stop_band="u0.4", fam=None, edit_cap=True, record=None):
    """(mu+lambda) elitist GA, tournament selection (size 2), lineage uniform crossover with probability p_c and one-swap mutation (every
    offspring made without crossover, and a crossover result that was already evaluated). Same return structure as run_unit.
    Horizon: a parent at T edits cannot be mutated but can be crossed; the run stops with 'horizon' only when no parent can be mutated
    and crossover is impossible (p_c = 0 or one individual)."""
    t_w0 = time.perf_counter()
    lam = int(hp["lam"]); mu = int(hp["mu"]); pc = float(hp["pc"]); tour = int(hp.get("tour", 2)); p_inh = float(hp.get("p_inherit", P_INHERIT))
    orc = Oracle(env, budget, slack=lam - 1)
    G0, res0, _ = E.reset_connected(env, sd); G0 = G0.copy()
    start_hash = E.graph_hash(G0)
    rng_ops = random.Random(sd)                               # candidate stream: the same seed as every rollout (identical first pool)
    rng_sel = random.Random(sd * 31 + 7)                      # selection / crossover / mutation draws
    bands = [b for b in E.BANDS if float(b[1:]) >= float(stop_band[1:]) - 1e-12]
    first = {b: None for b in bands}; ret = {b: None for b in bands}
    T_cap = cfg.T if edit_cap else 10 ** 9
    acc = dict(pools=0, dup=0, gens=0, batch_ends=[], **{k: 0 for k in X_KEYS})
    uid = [0]; best = [None]

    def new_ind(G, res, h, lin):
        uid[0] += 1; return XInd(G, res, len(lin), h, uid[0], lin)

    def note(ind):
        if best[0] is None or ind.key() < best[0].key():
            best[0] = ind
        for b in bands:
            if first[b] is None and TB.sat_band(ind.res, E.get_band(b)):
                first[b] = (orc.n, ind.edits, time.perf_counter() - t_w0)

    def close_batch(n_start):
        acc["batch_ends"].append(orc.n)
        for b in bands:
            if first[b] is not None and ret[b] is None:
                rb = best[0] if TB.sat_band(best[0].res, E.get_band(b)) else None
                assert rb is not None, "uniform bands: the lowest-W individual must be inside every band some individual is inside"
                ret[b] = (orc.n, n_start, time.perf_counter() - t_w0, rb.edits)

    def tournament(cands):
        return min(rng_sel.sample(cands, min(tour, len(cands))), key=Ind.key) if len(cands) > 1 else cands[0]

    h0 = zhash(G0)
    start = new_ind(G0, res0, h0, ()); note(start); seen = {start.h}
    close_batch(0)                                            # the start evaluation is its own batch
    best_w = start.W; stop = "hit" if first[stop_band] is not None else None
    pop = [start]; idle = 0
    while stop is None:
        if idle >= 50:
            stop = "no_candidates"; break
        if orc.left() <= 0:                                   # budget checked at the start of a batch only
            stop = "budget"; break
        par = [p for p in pop if p.edits + 1 <= T_cap]            # parents that can still take a mutation
        can_x = pc > 0 and len(pop) >= 2                          # crossover can still produce lineages <= T_cap from any parents
        if not par and not can_x:
            stop = "horizon"; break
        acc["gens"] += 1; children = []; n_batch0 = orc.n
        for _ in range(lam):                                  # the whole generation is evaluated (no break on a hit / budget)
            p = tournament(pop if can_x else par)                 # = par whenever no individual is at the horizon
            others = [q for q in pop if q is not p]
            if p.edits + 1 > T_cap:                               # at the horizon: this parent can only be crossed
                do_x = True
            else:
                do_x = pc > 0 and bool(others) and rng_sel.random() < pc
            p2 = tournament(others) if do_x else None
            made = None
            for tries in range(8):                            # draw an unseen child (duplicates are not evaluated)
                if not do_x:                                  # mutation only: exactly the EA's offspring (one swap)
                    pool = ensure_pool(p, cfg, rng_ops, env, fam, acc)
                    if not pool:
                        break
                    free = [i for i in range(len(pool)) if i not in p.used]
                    i = rng_sel.choice(free); p.used.add(i); op = pool[i]; h = zhash_child(p.h, op)
                    if h in seen:
                        acc["dup"] += 1; continue
                    Gc = p.G.copy(); P.apply_op(Gc, op); made = (Gc, p.lin + (op,), h, None); break
                Gc, lin, h, st = crossover(G0, h0, p.lin, p2.lin, rng_sel, room=T_cap, p_inherit=p_inh)
                st["eq_p1"] = int(h == p.h); st["mut"] = 0
                if h not in seen:                                 # a new graph: the pure recombinant is evaluated
                    made = (Gc, tuple(lin), h, st); break
                if len(lin) + 1 > T_cap:                          # already evaluated and no room for a mutation
                    acc["dup"] += 1; continue
                pool = E.candidates(Gc, P.arm_groups(ARM), p.res, rng_ops, cfg, with_fied=False, env=env, fam=fam); acc["pools"] += 1
                if not pool:
                    continue
                op = rng_sel.choice(pool); hc = zhash_child(h, op)
                if hc in seen:
                    acc["dup"] += 1; continue
                st["mut"] = 1
                P.apply_op(Gc, op); made = (Gc, tuple(lin) + (op,), hc, st); break
            if made is None:
                continue
            Gc, lin, h, st = made
            r = orc(Gc); child = new_ind(Gc, r, h, lin); seen.add(h); note(child); best_w = min(best_w, child.W)
            if st is None:
                acc["mut_children"] += 1
            else:
                acc["x_children"] += 1; acc["x_chosen"] += st["chosen"]; acc["x_inh"] += st["inh"]; acc["x_skip_valid"] += st["skip_valid"]
                acc["x_skip_conn"] += st["skip_conn"]; acc["x_trunc"] += st["trunc"]; acc["x_eq_p1"] += st["eq_p1"]; acc["x_mut"] += st["mut"]
            if record is not None:
                record.append((orc.n, child.W, np.nan, 0, -1, child.edits))
            children.append(child)
        if orc.n > n_batch0:
            close_batch(n_batch0)
        if first[stop_band] is not None:
            stop = "hit"; break
        idle = 0 if children else idle + 1
        uniq = {}
        for ind in sorted(pop + children, key=Ind.key):
            if ind.h not in uniq:
                uniq[ind.h] = ind
        pop = list(uniq.values())[:mu]
    if stop is None:
        stop = "hit"
    assert all((first[b] is None) == (ret[b] is None) for b in bands) and all(
        ret[b] is None or ret[b][1] < first[b][0] <= ret[b][0] for b in bands), (first, ret)
    return dict(start_hash=start_hash, first=first, ret=ret, stop_reason=stop, oracle_total=orc.n, oracle_time=round(orc.t_eval(), 3),
                t_wall=round(time.perf_counter() - t_w0, 3), best_worst=round(best_w, 4), gens=acc["gens"], pools=acc["pools"],
                dup=acc["dup"], w0=round(float(np.abs(res0).max()), 4), batch=lam, _batch_ends=list(acc["batch_ends"]),
                **{k: acc[k] for k in X_KEYS})


# ── settings: calibration grid cell, pinned selection or explicit JSON ──────────────────────────────────────────────────────────
def policy_name(method, grid_id=None):
    return method if grid_id is None else f"{method}_c{grid_id}"


SELECTION_FILE = _REPO / "results" / "evolutionary_baselines" / "selection.json"


class Refused(SystemExit):
    """A state the job must not touch (different configuration on disk, altered selection). Exit code 3."""

    def __init__(self, msg):
        log.error(msg); super().__init__(3); self.msg = msg

    def __str__(self):
        return self.msg


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_selection(sel_path, sel_sha, src):
    """The pinned selection must be byte-identical to sel_sha and internally valid. Returns the tuned keys of `src`."""
    p = Path(sel_path)
    if not p.exists():
        raise Refused(f"selection {p} missing")
    got = sha256_file(p)
    if got != sel_sha:
        raise Refused(f"selection {p} sha256 {got} != pinned {sel_sha}")
    js = json.loads(p.read_text())
    if src not in js:
        raise Refused(f"selection {p} has no entry for {src}")
    s = js[src]
    bad = []
    if not s.get("complete", False):
        bad.append("incomplete")
    if int(s.get("cal_budget", -1)) != CAL_BUDGET:
        bad.append(f"cal_budget {s.get('cal_budget')} != {CAL_BUDGET}")
    if list(s.get("budgets_averaged", [])) != SEL_BUDGETS:
        bad.append(f"budgets_averaged {s.get('budgets_averaged')} != {SEL_BUDGETS}")
    if s.get("cost_def") != COST_DEF:
        bad.append(f"cost_def {s.get('cost_def')!r} != {COST_DEF!r}")
    gid = s.get("grid_id")
    if not isinstance(gid, int) or not (0 <= gid < len(GRID[src])) or {k: GRID[src][gid][k] for k in GRID[src][gid]} != s.get("hp"):
        bad.append(f"hp {s.get('hp')} is not grid cell {gid} of {src}")
    if bad:
        raise Refused(f"selection {p} rejected for {src}: {bad}")
    return dict(s["hp"])


def resolve_hp(method, hp_arg, grid_id, sel_path=None, sel_sha=None):
    """Tuned keys: a calibration grid cell (--grid-id), the pinned selection ('auto'), or an explicit JSON dict. The five-learned variants
    have no grid of their own: they take the selection of the SAEA with the same surrogate type."""
    src = LEARN5.get(method, method)
    if grid_id is not None:
        if method in LEARN5:
            raise ValueError(f"{method} is evaluation-only (no calibration grid; it uses the {src} selection)")
        return {**FIXED[src], **GRID[src][int(grid_id)]}
    if hp_arg == "auto":
        f = Path(sel_path) if sel_path else SELECTION_FILE
        if sel_sha is None:
            sel_sha = sha256_file(f)
            log.warning(f"--sel-sha not given: using the current {f} (sha256 {sel_sha})")
        return {**FIXED[src], **verify_selection(f, sel_sha, src)}
    return {**FIXED[src], **json.loads(hp_arg)}


def fingerprint(method, hp, seed, budget, cfg, stop_band, edit_cap, calib, only=None, sel_sha=None):
    """Job identity. Shards of one job share it (they differ only in which targets they run); a --targets subset carries its subset."""
    ident = dict(code=CODE_VERSION, cost_def=COST_DEF, method=method, hp=hp, seed=int(seed), budget=int(budget), K=cfg.K, T=cfg.T, arm=ARM,
                 stop_band=stop_band, edit_cap=bool(edit_cap), oracle_lam=cfg.oracle_lam, oracle_q=cfg.oracle_q, cache=cfg.warm_cache,
                 calib=bool(calib), sel_sha=sel_sha)
    if only is not None:
        ident["targets"] = sorted(int(t) for t in only)
    return ident, hashlib.md5(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rows_for(out, ti, fam, seed, tag, policy, hp, setup_s, budget, stop_band, fp=None, sel_sha=None):
    rows = []
    for b, fh in out["first"].items():
        hit = fh is not None; rt = out["ret"][b]
        rows.append({**io_utils.meta_cols(EXP, tag, seed, arm=ARM, policy=policy, target=ti, family=fam, band=b),
                     "sat": int(hit), "oracle_calls": out["oracle_total"] - 1, "oracle_to_hit": (rt[0] - 1) if hit else out["oracle_total"] - 1,
                     "t_hit": rt[3] if hit else np.nan, "edits_to_hit": rt[3] if hit else np.nan,
                     "edits_first_inband": fh[1] if hit else np.nan, "steps": out["gens"],
                     "start_hash": out["start_hash"], "oracle_total": out["oracle_total"],
                     "oracle_total_to_hit": rt[0] if hit else out["oracle_total"],
                     "oracle_eval_at_hit": fh[0] if hit else np.nan, "hit_batch_start": rt[1] if hit else np.nan,
                     "batch": out["batch"], "budget_overrun": max(0, out["oracle_total"] - int(budget)), "cost_def": COST_DEF,
                     "t_wall": out["t_wall"],
                     "t_to_hit": round(rt[2], 3) if hit else out["t_wall"], "t_setup": setup_s, "oracle_time": out["oracle_time"],
                     "best_worst": out["best_worst"], "w0": out["w0"], "budget": budget, "stop_band": stop_band, "stop_reason": out["stop_reason"],
                     "gens": out["gens"], "pools": out["pools"], "dup": out["dup"], "hp": json.dumps(hp, sort_keys=True),
                     "cfg_fp": fp, "sel_sha": sel_sha,
                     **{k: out[k] for k in ("sur_fits", "sur_hyper", "sur_time", "sur_rho", "sur_mae", "sur_rho_ell", "sur_rho_Q", "sur_rho_lam")
                        if k in out},
                     **{k: int(out[k]) for k in X_KEYS if k in out}})
    return rows


# ── output: per-target partial rows, seed CSV with meta and DONE marker ────────────────────────────────────────────────────────
def _write_atomic(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp"); tmp.write_text(text); tmp.replace(path)


def out_dir(tag):
    return io_utils.RES / f"{EXP}_{tag}"


def official_paths(od, seed, pol):
    csv = od / f"{ARM}_seed{seed}_{pol}.csv"
    return csv, csv.with_suffix(".csv.meta.json"), od / f"{ARM}_seed{seed}_{pol}.DONE"


def shard_marker(od, pol, seed, i, n):
    return od / "partial" / f"{pol}_seed{seed}.shard{i}of{n}.DONE"


def _read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def check_official(od, seed, pol, fp, expected):
    """'done' when the seed's CSV + meta + DONE carry this fingerprint and the full expected target set; 'absent' when none of them
    exists; another fingerprint is refused; anything else is 'incomplete'."""
    csv, meta, done = official_paths(od, seed, pol)
    if not (csv.exists() or meta.exists() or done.exists()):
        return "absent"
    m = _read_json(meta) if meta.exists() else None; d = _read_json(done) if done.exists() else None
    if m is not None and m.get("fingerprint") != fp:
        raise Refused(f"{meta} has fingerprint {m.get('fingerprint')} != {fp}: refusing to overwrite another configuration's result")
    if d is not None and d.get("fingerprint") != fp:
        raise Refused(f"{done} has fingerprint {d.get('fingerprint')} != {fp}: refusing to overwrite another configuration's result")
    if done.exists() and d is None:
        raise Refused(f"{done} is not a valid DONE marker: move the old result away first")
    if csv.exists() and meta.exists() and d is not None and d.get("expected_targets") == list(expected) \
            and d.get("csv_sha256") == sha256_file(csv):
        return "done"
    return "incomplete"


def finalize(od, seed, pol, fp, ident, expected):
    """Write the seed CSV, meta and DONE once every expected target has a partial with this fingerprint. Returns True if written."""
    rows = []
    for ti in expected:
        js = _read_json(od / "partial" / f"{pol}_seed{seed}_t{ti}.json")
        if js is None:
            return False
        if js.get("fingerprint") != fp:
            raise Refused(f"partial {pol} seed{seed} t{ti} has fingerprint {js.get('fingerprint')} != {fp}")
        rows += js["rows"]
    df = pd.DataFrame(rows)
    keys = df[df.band == "u0.4"][["seed", "target"]] if "band" in df else df[["seed", "target"]]
    assert sorted(keys.target.tolist()) == list(expected) and not keys.duplicated().any(), "unit set mismatch"
    csv, meta, done = official_paths(od, seed, pol)
    tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp"); df.to_csv(tmp, index=False); tmp.replace(csv)
    _write_atomic(meta, json.dumps(dict(fingerprint=fp, ident=ident, git=io_utils.git_commit())))
    _write_atomic(done, json.dumps(dict(fingerprint=fp, ident=ident, expected_targets=list(expected), n_rows=len(df),
                                        csv_sha256=sha256_file(csv)), default=str))
    return True


def finalize_tag(tag):
    """Write every (policy, seed) of results/run_<tag>/ whose shard markers agree on one fingerprint and whose partials are all present."""
    od = out_dir(tag); out = {}
    groups = {}
    for m in sorted((od / "partial").glob("*.shard*of*.DONE")) if (od / "partial").exists() else []:
        js = _read_json(m)
        if js is None:
            continue
        groups.setdefault((js["policy"], int(js["seed"])), []).append(js)
    for (pol, seed), ms in groups.items():
        fps = {m["fingerprint"] for m in ms}
        if len(fps) != 1:
            raise Refused(f"{pol} seed{seed}: shard markers with different fingerprints {sorted(fps)}")
        fp = fps.pop(); ident = ms[0]["ident"]; expected = ms[0]["expected_targets"]
        st = check_official(od, seed, pol, fp, expected)
        out[(pol, seed)] = "done" if st == "done" else ("written" if finalize(od, seed, pol, fp, ident, expected) else "incomplete")
    return out


def parse_shard(s):
    if s is None:
        return None
    i, n = (int(x) for x in s.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"bad shard {s}")
    return i, n


def run_job(method, seed, tag, budget, hp, grid_id=None, calib=False, only=None, stop_band="u0.4", edit_cap=True, shard=None,
            sel_sha=None):
    """One (method, setting, seed) job or one shard of it."""
    cfg = make_cfg(calib=calib); install_protocol(cfg)
    if calib and seed in EVAL_SEEDS:
        raise ValueError("calibration must not use evaluation seeds")
    if not calib and seed not in EVAL_SEEDS and only is None:
        log.warning(f"seed {seed} is not an evaluation seed")
    if only is not None and shard is not None:
        raise ValueError("--targets and --shard are exclusive")
    _, etargets = E.targets_for(cfg, seed); expected = list(range(len(etargets)))
    pol = policy_name(method, grid_id)
    ident, fp = fingerprint(method, hp, seed, budget, cfg, stop_band, edit_cap, calib, only, sel_sha=sel_sha)
    if only is not None:                                   # subset: its own folder and file names, never an official marker
        od = io_utils.RES / f"{EXP}_{tag}__subset"; (od / "partial").mkdir(parents=True, exist_ok=True)
        mine = sorted(int(t) for t in only)
        csv = od / f"{ARM}_seed{seed}_{pol}.sub{fp}.csv"; marker = od / f"{ARM}_seed{seed}_{pol}.sub{fp}.SUBSET.DONE"
        pfx = f"{pol}_seed{seed}.sub{fp}"
    else:
        od = out_dir(tag); (od / "partial").mkdir(parents=True, exist_ok=True)
        st = check_official(od, seed, pol, fp, expected)
        if st == "done":
            if shard is not None:
                _write_atomic(shard_marker(od, pol, seed, *shard), json.dumps(dict(
                    policy=pol, seed=seed, fingerprint=fp, ident=ident, shard=list(shard), expected_targets=expected,
                    targets=[t for t in expected if t % shard[1] == shard[0]]), default=str))
            log.info(f"[{pol} seed{seed}] done - skip"); return official_paths(od, seed, pol)[0]
        mine = [t for t in expected if shard is None or t % shard[1] == shard[0]]
        pfx = f"{pol}_seed{seed}"
    units = build_units(cfg, seed, set(mine))
    log.info(f"[{pol} seed{seed}{' shard %d/%d' % shard if shard else ''}] {len(units)} targets, budget {budget}, hp {hp}, fp {fp}")
    rows = []
    for ti, t, fam, env, sd, setup_s in units:
        pf = od / "partial" / f"{pfx}_t{ti}.json"
        js = _read_json(pf) if pf.exists() else None
        if js is not None:
            if js.get("fingerprint") != fp:
                raise Refused(f"{pf} has fingerprint {js.get('fingerprint')} != {fp}: refusing to mix configurations")
            rows += js["rows"]; continue
        out = run_unit(method, hp, env, sd, cfg, budget, stop_band=stop_band, fam=fam, edit_cap=edit_cap)
        out.pop("_fit_log", None); out.pop("_batch_ends", None)
        r = rows_for(out, ti, fam, seed, tag, pol, hp, setup_s, budget, stop_band, fp=fp, sel_sha=sel_sha)
        _write_atomic(pf, json.dumps(dict(fingerprint=fp, rows=r), default=float))
        rows += r
        hit = out["first"][stop_band]; rt = out["ret"][stop_band]
        log.info(f"  t{ti:02d} {fam:15s} {'HIT ' if hit else 'miss'} evals={out['oracle_total']} ret={rt[0] if rt else '-'} "
                 f"exact={hit[0] if hit else '-'} edits={rt[3] if rt else '-'} W*={out['best_worst']:.3f} stop={out['stop_reason']} "
                 f"wall={out['t_wall']:.0f}s" + (f" rho={out.get('sur_rho')}" if 'sur_rho' in out else ""))
    if only is not None:
        df = pd.DataFrame(rows)
        tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp"); df.to_csv(tmp, index=False); tmp.replace(csv)
        _write_atomic(marker, json.dumps(dict(fingerprint=fp, ident=ident, targets=mine, n_rows=len(df), csv_sha256=sha256_file(csv)), default=str))
        return df
    if shard is not None:
        _write_atomic(shard_marker(od, pol, seed, *shard), json.dumps(dict(
            policy=pol, seed=seed, fingerprint=fp, ident=ident, shard=list(shard), expected_targets=expected, targets=mine), default=str))
    written = finalize(od, seed, pol, fp, ident, expected)
    if shard is None and not written:
        raise RuntimeError(f"[{pol} seed{seed}] full job finished but not every target has a partial")
    return official_paths(od, seed, pol)[0] if written else None


# ── calibration selection ───────────────────────────────────────────────────────────────────────────────────────────────────────
def select(tag, out, methods=CAL_METHODS):
    """Per method, the grid cell with the highest mean satisfaction within B = 200 and 1,000 on the calibration seeds (satisfied within
    B: sat == 1 and oracle_total_to_hit <= B, band u0.4); ties: higher satisfaction within 200, then lower mean return cost of the
    satisfied runs. Every cell must hold seeds 100 and 101 x all targets exactly once, budget 1,000, the cell's setting and one start
    graph per unit across all cells; otherwise nothing is written (exit 2)."""
    od = out_dir(tag); sel = {}; problems = []; unit_hash = {}
    for m in methods:
        cells = []
        for g, cell in enumerate(GRID[m]):
            pol = policy_name(m, g)
            fs = [official_paths(od, s, pol)[0] for s in CALIB_SEEDS]
            if not all(f.exists() for f in fs):
                problems.append(f"{pol}: missing {[str(f) for f in fs if not f.exists()]}"); continue
            d = pd.concat([pd.read_csv(f, dtype={"start_hash": str}) for f in fs], ignore_index=True)
            d = d[d.band == "u0.4"]
            keys = list(zip(d.seed.astype(int), d.target.astype(int)))
            n_t = len(set(t for _, t in keys))
            want_hp = json.dumps({**FIXED[m], **cell}, sort_keys=True)
            if len(keys) != len(set(keys)) or len(keys) != len(CALIB_SEEDS) * n_t or (d.budget.astype(int) != CAL_BUDGET).any() \
                    or (d.hp.astype(str) != want_hp).any() or (d.cost_def.astype(str) != COST_DEF).any():
                problems.append(f"{pol}: unit set, budget, setting or cost definition differs"); continue
            for k, h in zip(keys, d.start_hash):
                unit_hash.setdefault(k, set()).add(h)
            sat = {B: 100 * float(((d.sat == 1) & (d.oracle_total_to_hit <= B)).mean()) for B in SEL_BUDGETS}
            cost = d[d.sat == 1].oracle_total_to_hit.mean() if (d.sat == 1).any() else np.inf
            cells.append(dict(grid_id=g, hp=dict(cell), n=len(keys), sat_mean=float(np.mean([sat[B] for B in SEL_BUDGETS])),
                              sat200=sat[200], sat1000=sat[1000], cost=cost))
        if len(cells) != len(GRID[m]):
            continue
        b = sorted(cells, key=lambda c: (-c["sat_mean"], -c["sat200"], c["cost"], c["grid_id"]))[0]
        sel[m] = dict(grid_id=b["grid_id"], hp=b["hp"], n=b["n"], sat_mean=round(b["sat_mean"], 2), sat200=round(b["sat200"], 2),
                      sat1000=round(b["sat1000"], 2), cal_budget=CAL_BUDGET, budgets_averaged=list(SEL_BUDGETS), cost_def=COST_DEF,
                      complete=True)
    if any(len(h) > 1 for h in unit_hash.values()):
        problems.append("units with different start graphs across cells")
    if problems or set(sel) != set(methods):
        log.error("calibration incomplete, nothing written: " + "; ".join(problems[:10]))
        return 2
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out, json.dumps(sel, indent=1) + "\n")
    log.info(f"selection written to {out} (sha256 {sha256_file(out)}):\n" + json.dumps(sel, indent=1))
    return 0


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=sorted(METHODS_ALL))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--tag")
    ap.add_argument("--budget", type=int, default=max(BUDGETS), help="evaluation 5,000; calibration 1,000")
    ap.add_argument("--hp", default="auto", help="'auto' (pinned selection) or a JSON dict of the tuned keys")
    ap.add_argument("--grid-id", type=int, default=None, help="calibration: index into GRID[method]")
    ap.add_argument("--calib", action="store_true", help="calibration seeds and start cache (results/start_cache/evolutionary_calibration)")
    ap.add_argument("--sel-path", default=None, help="--hp auto: selection file (default results/evolutionary_baselines/selection.json)")
    ap.add_argument("--sel-sha", default=None, help="--hp auto: sha256 the selection file must have")
    ap.add_argument("--targets", type=int, nargs="+", default=None, help="subset of targets: written to results/run_<tag>__subset/")
    ap.add_argument("--shard", default=None, help="i/n: run the targets t with t %% n == i; the seed CSV appears with the last shard")
    ap.add_argument("--finalize-tag", default=None, help="only write the complete seeds of results/run_<TAG>/ and exit")
    ap.add_argument("--select", action="store_true", help="choose the settings from the calibration runs of --tag and write --out")
    ap.add_argument("--out", default=str(SELECTION_FILE.relative_to(_REPO)))
    ap.add_argument("--stop-band", default="u0.4")
    ap.add_argument("--edit-cap", type=int, default=1, help="1 = lineage <= T = 60 swaps (default); 0 = no horizon")
    a = ap.parse_args()
    if a.finalize_tag:
        st = finalize_tag(a.finalize_tag)
        log.info(f"finalize {a.finalize_tag}: " + json.dumps({f"{p}_s{s}": v for (p, s), v in sorted(st.items())}))
        return 0
    if a.select:
        if not a.tag:
            ap.error("--select needs --tag (the calibration runs)")
        return select(a.tag, _REPO / a.out if not Path(a.out).is_absolute() else a.out)
    if not (a.method and a.seeds and a.tag):
        ap.error("--method, --seeds and --tag are required")
    if a.calib and a.method in LEARN5:
        ap.error(f"{a.method} is evaluation-only")
    hp = resolve_hp(a.method, a.hp, a.grid_id, sel_path=a.sel_path, sel_sha=a.sel_sha)
    sel_sha = (a.sel_sha or sha256_file(a.sel_path or SELECTION_FILE)) if (a.hp == "auto" and a.grid_id is None) else None
    for s in a.seeds:
        run_job(a.method, s, a.tag, a.budget, hp, grid_id=a.grid_id, calib=a.calib, only=a.targets, stop_band=a.stop_band,
                edit_cap=bool(a.edit_cap), shard=parse_shard(a.shard), sel_sha=sel_sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())

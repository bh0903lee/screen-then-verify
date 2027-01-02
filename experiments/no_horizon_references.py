"""Sketch-Beam, greedy K=64 and greedy K=32 without the 60-edit horizon, budget 5,000: the references of the evolutionary and
surrogate-assisted searches run with --edit-cap 0 (Fig. 3 (c, d); Supplementary S16.1, "Evolutionary and surrogate-assisted search", Table S21,
"no horizon" columns).

Same 560 units as those runs (seeds 0-19 x 28 Mixed targets, N = 200, operator S_swap): the same cached starts and targets
(results/start_cache/mixed_shared, strict), the same exact oracle and the same return-cost rule as experiments/evolutionary_baselines.py
(evaluations at the end of the batch in which the first in-band graph is evaluated; the budget is checked at the start of a batch).
  sketch_beam  run_experiment.beam_sketch_rollout (b = v = 4, K = 64, q = 5, the kappa of the frontier runs) with T = 2,000 and
               max_oracle = 5,000. One depth verifies <= 4 children, so T = 60 ends a run within 1 + 4 x 60 = 241 evaluations; with
               T = 2,000 the budget binds first.
  greedy_K64   run_experiment.rollout('greedy'), K = 64, T = 100, max_oracle 5,000, stop at the first state inside band u = 0.4
  greedy_K32   the same with K = 32 and T = 200
Apart from T, the bands, max_oracle and the stop band, every setting equals the run with horizon T = 60 of the same selector and seed
(jobs/frontier.txt for seeds 0-9, jobs/replication_seeds10-19.txt for seeds 10-19), so the first 60 depths or steps repeat that run.
When that run's per-seed result is present (results/run_<tag>/), its configuration and start graphs are checked; otherwise the start
graphs are checked against the released table (results/runs/frontier/ or results/runs/replication_seeds10-19/) when present.

Output: results/run_evolutionary_baselines__no_horizon_references/S_swap_seed<S>_<selector>.csv (+ .meta.json, .DONE), assembled from
per-target rows in partial/ by --finalize once all 28 targets of a seed are present.

  python experiments/no_horizon_references.py --selector sketch_beam --seed 0 [--shard i/n]
  python experiments/no_horizon_references.py --finalize
"""
import argparse, hashlib, json, logging, os, sys, time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd

import run_experiment as E
import evolutionary_baselines as R                     # protocol switches and unit construction of the evolutionary runs
import operators as P

log = logging.getLogger("no_horizon_references")
CODE_VERSION = "v1"
COST_DEF = R.COST_DEF
TAG = "evolutionary_baselines__no_horizon_references"
OUT = _REPO / "results" / f"run_{TAG}"
ARM = "S_swap"
BAND = "u0.4"
BUDGET = 5000
SEEDS = tuple(range(20))
N_T = 28
LAM = "auto:sketch_calibration__N200_seeds20-22"
SELECTORS = {   # selector -> policy, settings, horizon-60 reference (run name per seed range, released table, policy), batch size
    "sketch_beam": dict(policy="beam_sketch", K=64, greedy_k=8, q=5, T=2000, stop_band=None, batch=4,
                        ref=("frontier__sketch_K64_q5", "replication_seeds10-19__sketch_K64_q5")),
    "greedy_K64": dict(policy="greedy", K=64, greedy_k=64, q=1, T=100, stop_band=BAND, batch=64,
                       ref=("frontier__greedy_K64", "replication_seeds10-19__greedy_K64")),
    "greedy_K32": dict(policy="greedy", K=32, greedy_k=32, q=1, T=200, stop_band=BAND, batch=32,
                       ref=("frontier__greedy_K32", "replication_seeds10-19__greedy_K32")),
}
FREE_KEYS = {"T", "beam_bands", "max_oracle", "stop_band"}      # the only result settings allowed to differ from the horizon-60 run


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_cfg(sel):
    s = SELECTORS[sel]
    cfg = E.Cfg(T=s["T"], K=s["K"], greedy_k=s["greedy_k"], sketch_q_refresh=s["q"], beam_bands=[BAND], no_signal=True,
                oracle_lam="exact", oracle_q="cnm", warm_cache=R.MAIN_CACHE, target_cache=R.MAIN_CACHE,
                sketch_lam_scale=E.resolve_lam_scale(LAM, arm=ARM, nodes=200), max_oracle=BUDGET, stop_band=s["stop_band"])
    cfg.warm_strict = True; cfg.target_strict = True                     # a cache miss is an error (never build a start / target)
    cfg.ext_arm = ARM; cfg.arm_weights = None                            # as run_experiment sets them for S_swap (equal weights)
    return cfg


def ref_run(sel, seed):
    return SELECTORS[sel]["ref"][0 if seed < 10 else 1]


def ref_paths(sel, seed):
    d = _REPO / "results" / f"run_{ref_run(sel, seed)}"
    pol = SELECTORS[sel]["policy"]
    return d / f"{ARM}_seed{seed}_{pol}.csv", d / f"{ARM}_seed{seed}_{pol}.csv.meta.json"


def check_ident(sel, seed, cfg):
    """This run's configuration equals the horizon-60 run's except FREE_KEYS (when that run's result is present)."""
    mine = json.loads(json.dumps(E.result_fingerprint(cfg, ARM, seed, SELECTORS[sel]["policy"])[0], default=str))
    csv, meta = ref_paths(sel, seed)
    if not meta.exists():
        log.warning(f"[{sel} seed{seed}] {meta} not found: configuration not compared with the horizon-60 run")
        return mine
    ref = json.loads(json.dumps(json.loads(meta.read_text())["ident"], default=str))
    keys = (set(mine) | set(ref)) - FREE_KEYS
    bad = {k: (mine.get(k), ref.get(k)) for k in sorted(keys) if mine.get(k) != ref.get(k)}
    if bad:
        raise SystemExit(f"[{sel} seed{seed}] configuration differs from the horizon-60 run {csv.name}: {bad}")
    return mine


def ref_starts(sel, seed):
    """{target: start_hash} of the horizon-60 run: its per-seed CSV, else the released table, else None."""
    csv, _ = ref_paths(sel, seed)
    if csv.exists():
        x = pd.read_csv(csv, dtype={"start_hash": str})
    else:
        run = ref_run(sel, seed); exp, var = run.split("__")
        t = _REPO / "results" / "runs" / exp / f"{var}.csv.gz"
        if not t.exists():
            log.warning(f"[{sel} seed{seed}] no horizon-60 result found: start graphs not compared")
            return None
        x = pd.read_csv(t, dtype={"start_hash": str}, low_memory=False)
        x = x[(x.arm == ARM) & (x.seed == seed) & (x.policy == SELECTORS[sel]["policy"])]
    x = x[x.band == BAND]
    return {int(t): str(h) for t, h in zip(x.target, x.start_hash)}


def fingerprint(sel, ident):
    fid = dict(code=CODE_VERSION, cost_def=COST_DEF, selector=sel, budget=BUDGET, band=BAND, ident=ident)
    return fid, hashlib.sha256(json.dumps(fid, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_sb(env, groups, sd, cfg, fam):
    sh = E.graph_hash(E.reset_connected(env, sd)[0])                     # start identity first, then the band pass (as run_experiment)
    n0 = getattr(env, "n_eval", 0); t0 = getattr(env, "t_eval", 0.0); w0 = time.perf_counter(); acc = {}
    sat, orc = E.beam_sketch_rollout(env, groups, sd, cfg, E.get_band(BAND), fam=fam, acc=acc)
    tot = getattr(env, "n_eval", 0) - n0
    dh = acc.get("beam_depth_hit", np.nan)
    return dict(sat=int(sat), oracle_calls=int(orc), oracle_total=int(tot), oracle_total_to_hit=int(tot), start_hash=sh,
                stop_reason=acc.get("_stop", ""), edits_to_hit=(float(dh) if sat else np.nan), depth_end=int(acc.get("beam_depth", 0)),
                best_worst=float(acc.get("beam_best_worst", np.nan)), t_wall=round(time.perf_counter() - w0, 3),
                oracle_time=round(getattr(env, "t_eval", 0.0) - t0, 3), sketch_calls=int(acc.get("sketch_calls", 0)),
                sketch_cand=int(acc.get("sketch_cand", 0)), sketch_time=float(acc.get("sketch_time", 0.0)))


def run_greedy(env, groups, sd, cfg, fam):
    out = E.rollout("greedy", None, env, groups, sd, cfg, fam=fam, weights=None)
    bd = E.get_band(BAND)
    hit = next((i for i, r_ in enumerate(out["traj"]) if E.TB.sat_band(r_, bd)), None)
    return dict(sat=int(hit is not None), oracle_calls=int(out["oracle"]), oracle_total=int(out["oracle_total"]),
                oracle_total_to_hit=int(out["tot_cum"][hit] if hit is not None else out["oracle_total"]), start_hash=out["start_hash"],
                stop_reason=out["stop_reason"], edits_to_hit=(float(hit) if hit is not None else np.nan), depth_end=int(out["steps"]),
                best_worst=float(out["best_worst"]), t_wall=out["t_wall"], oracle_time=out["oracle_time"], sketch_calls=0, sketch_cand=0,
                sketch_time=0.0)


def _write_atomic(p, text):
    p = Path(p); tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp"); tmp.write_text(text); tmp.replace(p)


def run_job(sel, seed, shard, only=None):
    i, n = shard
    cfg = make_cfg(sel)
    ident = check_ident(sel, seed, cfg)
    fid, fp = fingerprint(sel, ident)
    starts = ref_starts(sel, seed)
    R.install_protocol(cfg)
    mine = {t for t in range(N_T) if t % n == i} if only is None else set(only)
    pdir = OUT / "partial"; pdir.mkdir(parents=True, exist_ok=True)
    todo = []
    for t in sorted(mine):
        p = pdir / f"{sel}_seed{seed}_t{t}.json"
        if p.exists():
            old = json.loads(p.read_text())
            if old.get("fingerprint") != fp:
                raise SystemExit(f"{p} exists with fingerprint {old.get('fingerprint')} != {fp}: refused (never overwritten)")
            continue
        todo.append(t)
    groups = P.arm_groups(ARM)
    for ti, t, fam, env, sd, setup_s in R.build_units(cfg, seed, only=set(todo)):
        assert sd == 7000 + seed + ti
        row = (run_sb if sel == "sketch_beam" else run_greedy)(env, groups, sd, cfg, fam)
        if starts is not None and row["start_hash"] != starts[ti]:
            raise SystemExit(f"[{sel} seed{seed} t{ti}] start_hash {row['start_hash']} != horizon-60 run {starts[ti]}: refused")
        row.update(run=TAG, arm=ARM, selector=sel, policy=SELECTORS[sel]["policy"], seed=int(seed), target=int(ti), family=fam,
                   band=BAND, budget=BUDGET, T=cfg.T, K=cfg.K, greedy_k=cfg.greedy_k, sketch_q_refresh=cfg.sketch_q_refresh,
                   sketch_lam_scale=cfg.sketch_lam_scale, batch=SELECTORS[sel]["batch"], t_setup=setup_s, cost_def=COST_DEF, cfg_fp=fp)
        rec = dict(fingerprint=fp, ident=fid, row={k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()})
        _write_atomic(pdir / f"{sel}_seed{seed}_t{ti}.json", json.dumps(rec, indent=1, default=float))
        log.info(f"[{sel} seed{seed} t{ti}] sat={row['sat']} cost={row['oracle_total_to_hit']} total={row['oracle_total']} "
                 f"stop={row['stop_reason']} wall={row['t_wall']:.0f}s")
    missing = [t for t in mine if not (pdir / f"{sel}_seed{seed}_t{t}.json").exists()]
    if missing:
        raise SystemExit(f"[{sel} seed{seed}] targets {missing} not written")
    if only is None:
        _write_atomic(pdir / f"{sel}_seed{seed}.shard{i}of{n}.DONE", json.dumps(dict(fingerprint=fp, targets=sorted(mine))))


def finalize(selectors=tuple(SELECTORS)):
    """Seed CSV + meta + DONE for every (selector, seed) whose 28 targets exist with one fingerprint; a different CSV on disk is refused."""
    pdir = OUT / "partial"; made, incomplete = 0, []
    for sel in selectors:
        for s in SEEDS:
            ps = [pdir / f"{sel}_seed{s}_t{t}.json" for t in range(N_T)]
            if not all(p.exists() for p in ps):
                incomplete.append(f"{sel}/seed{s}:{sum(p.exists() for p in ps)}/28"); continue
            recs = [json.loads(p.read_text()) for p in ps]
            fps = {r["fingerprint"] for r in recs}
            if len(fps) != 1:
                raise SystemExit(f"{sel} seed{s}: {len(fps)} fingerprints among the partial rows: refused")
            fp = fps.pop()
            df = pd.DataFrame([r["row"] for r in recs]).sort_values("target")
            csv = OUT / f"{ARM}_seed{s}_{sel}.csv"; done = OUT / f"{ARM}_seed{s}_{sel}.DONE"
            text = df.to_csv(index=False)
            if csv.exists():
                if csv.read_text() != text:
                    raise SystemExit(f"{csv} exists with different content: refused")
                continue
            _write_atomic(csv, text)
            _write_atomic(csv.with_suffix(".csv.meta.json"), json.dumps(dict(fingerprint=fp, ident=recs[0]["ident"]), indent=1, default=str))
            _write_atomic(done, json.dumps(dict(fingerprint=fp, csv_sha256=sha256(csv), rows=len(df), targets=list(range(N_T)))))
            made += 1
    log.info(f"finalize: {made} new seed CSVs; incomplete {incomplete[:10]}")
    return incomplete


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selector", choices=tuple(SELECTORS)); ap.add_argument("--seed", type=int); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--targets", type=int, nargs="+", default=None, help="run only these targets (partial rows only, no shard marker)")
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args(argv)
    if a.finalize:
        finalize(); return 0
    i, n = (int(x) for x in a.shard.split("/"))
    if not (0 <= i < n and a.seed in SEEDS and a.selector in SELECTORS):
        ap.error("--selector, --seed (0-19) and a valid --shard are required")
    run_job(a.selector, a.seed, (i, n), only=a.targets)
    return 0


if __name__ == "__main__":
    sys.exit(main())

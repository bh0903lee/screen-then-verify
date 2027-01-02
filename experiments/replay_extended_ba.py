"""Replay the frontier runs on extended BA with per-step records (Section 5.6; Supplementary S12, "Extended BA").

Each run repeats one (operator, seed, target) run of the frontier comparison at u = 0.4 from the same cached start graph and
random seeds, and records the path:
  sketch_beam        Sketch-Beam, b = v = 4 (policy beam_sketch of frontier__sketch_K64_q5); the depth loop of
                     run_experiment.beam_sketch_rollout, repeated here so that every verified child can be recorded
  sketch_beam_b4_v8  the same loop with --beam-verify 8: eight children verified, the four with the lowest W kept
  sketch_beam_b1_v4  the same loop with --beam-width 1 --beam-verify 4: one graph kept, the best of its four verified children
  sketch_v8          Sketch-V8 (policy sketch_k8 of frontier__sketch_K64_q5), run_experiment.rollout itself
  greedy_K32         greedy K = 32 (frontier__greedy_K32), run_experiment.rollout itself
The configuration is that of the frontier command line in jobs/frontier.txt, parsed by run_experiment's own parser (kappa
per operator from the calibration file). If the frontier run's result exists (results/run_<tag>/), its fingerprint must match.
Needs results/start_cache/mixed_shared (the shared starts of the frontier runs) and the kappa file
results/run_sketch_calibration__N200_seeds20-22_sketch_acc_metrics.csv.

Writes results/run_extended_ba_replay/<selector>/<operator>_s<seed>_t<target>.{json,steps.csv}, one pair per run as soon as
it ends; --collect writes results/run_extended_ba_replay/<selector>_{runs,steps}.csv.gz in the layout of the released
results/runs/extended_ba_replay/ and compares the runs with the released frontier tables when those are present.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, glob, json, random, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]

ARMS = ["S_swap", "S_tswap", "S_tadddel", "S_rewire"]
EXTENDED_BA = [6, 13, 20, 27]                                        # target indices of the extended BA family
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
BAND = "u0.4"
COMMON = ("--beam-bands u0.4 u0.3 --sketch-lam-scale auto:sketch_calibration__N200_seeds20-22 --oracle-lam exact "
          "--warm-cache results/start_cache/mixed_shared --target-cache results/start_cache/mixed_shared")
JOB = {"sketch": ("frontier__sketch_K64_q5", "--K 64 --sketch-q-refresh 5 --policies sketch sketch_k8 beam_sketch"),
       "greedy": ("frontier__greedy_K32", "--greedy-k 32 --policies greedy")}
MODES = {"sketch_beam": ("sketch", "beam_sketch", {}), "sketch_beam_b4_v8": ("sketch", "beam_sketch", {"beam_verify": 8}),
         "sketch_beam_b1_v4": ("sketch", "beam_sketch", {"b": 1, "beam_verify": 4}),
         "sketch_v8": ("sketch", "sketch_k8", {}), "greedy_K32": ("greedy", "greedy", {})}
OUT = _REPO / "results" / "run_extended_ba_replay"
_M = {}


def mod():
    if "M" not in _M:
        import torch
        torch.set_num_threads(1)
        import run_experiment as M
        _M["M"] = M
    return _M["M"]


def job_cfg(job, arm, seed):
    """The Cfg that run_experiment.main builds for the frontier command line of (arm, seed), with kappa resolved for the arm."""
    M = mod(); tag, opts = JOB[job]; got = {}
    argv = ["run_experiment.py", "--arms", arm, "--seeds", str(seed), "--tag", tag] + opts.split() + COMMON.split()
    saved = (sys.argv, M.run_job, M.out_dir, M.io_utils.save_manifest); tmp = Path(tempfile.mkdtemp())
    try:
        sys.argv = argv; M.out_dir = lambda t: tmp; M.io_utils.save_manifest = lambda *a, **k: None
        M.run_job = lambda A, s, pols, t, cfg: got.setdefault("cfg", cfg)
        M.main()
    finally:
        sys.argv, M.run_job, M.out_dir, M.io_utils.save_manifest = saved
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()
    return got["cfg"]


def make_cfg(mode, arm, seed):
    M = mod(); job, pol, change = MODES[mode]; cfg = job_cfg(job, arm, seed)
    meta = M.io_utils.RES / f"run_{JOB[job][0]}" / f"{arm}_seed{seed}_{pol}.csv.meta.json"
    if meta.exists():                                                  # same configuration as the recorded frontier run
        fp = M.result_fingerprint(cfg, arm, seed, pol)[1]
        assert fp == json.loads(meta.read_text())["fingerprint"], (mode, arm, seed, fp)
    for k, v in change.items():
        setattr(cfg, k, v)
    return cfg, pol


def setup(cfg, arm, seed, ti):
    """run_job's setup for one evaluation target (same setters, same environment, same start seed)."""
    M = mod()
    M.set_nodes(getattr(cfg, "nodes", 200)); M.set_metrics(getattr(cfg, "metrics", "full5"))
    M.set_oracle_lam(cfg.oracle_lam); M.set_oracle_q(cfg.oracle_q); M.set_oracle_apl(getattr(cfg, "oracle_apl", "nx"))
    M.set_degree(getattr(cfg, "mean_degree", 6.0)); M.install_tswap_path(cfg)
    cfg.ext_arm = arm; groups = M.P.arm_groups(arm)
    w = {g: w_ for g, w_ in M.P.arm_spec(arm)}; w = None if len(set(w.values())) == 1 else w; cfg.arm_weights = w
    _, ev = M.targets_for(cfg, seed); t, fam = ev[ti]
    env = M.count_env(M.make_eval_env(t, cfg)); sd = 7000 + seed + ti
    M.reset_connected(env, sd)
    return env, groups, sd, fam, w


def _bind(r):
    import numpy as np
    return KEYS[int(np.argmax(np.abs(np.asarray(r, np.float32))))]


def sketch_beam_logged(env, groups, sd, cfg, band, fam):
    """run_experiment.beam_sketch_rollout (no checkpoint, no budget cap) with one record per verified child."""
    import numpy as np
    M = mod(); SK, P, TB, worst = M.SK, M.P, M.TB, M.worst
    n_ev0 = getattr(env, "n_eval", 0)
    G0, res0, _ = M.reset_connected(env, sd); G0 = G0.copy(); rng = random.Random(sd); oracle = 0; n = G0.number_of_nodes()
    rng_sk = random.Random(sd * 7 + 1); bw = float(worst(res0)); rows = []; start_hash = M.graph_hash(G0)
    end = lambda sat, depth_hit: dict(sat=sat, oracle_calls=oracle, depth_hit=depth_hit, best_worst=bw, start_hash=start_hash,
                                      oracle_total=getattr(env, "n_eval", 0) - n_ev0)
    if TB.sat_band(res0, band):
        return end(1, 0), rows
    beam = [(G0, res0, None, 0)]
    for depth in range(1, cfg.T + 1):
        scored = []; part = {}
        for bi, (G, res, comm, age) in enumerate(beam):
            ops = M.candidates(G, groups, res, rng, cfg, env=env, fam=fam)
            if not ops:
                continue
            reuse = comm if (comm is not None and age < cfg.sketch_q_refresh) else None
            sk = SK.state_sketch(G, n, rng_sk, k_src=cfg.sketch_k, comm=reuse)
            part[bi] = (sk["comm"], age if reuse is not None else 0)
            for op in ops:
                cd = SK.cand_deltas(G, op, sk, res, lam_scale=cfg.sketch_lam_scale)
                scored.append((cd["W_hat"], len(scored), bi, op, cd["res_hat"]))
        if not scored:
            break
        scored.sort(key=lambda x: (x[0], x[1]))
        children = []
        for rank, (wh, _, bi, op, rh) in enumerate(scored[:M._beam_v(cfg)]):
            G = beam[bi][0]
            P.apply_op(G, op); r = env.residuals(G); oracle += 1
            Gc = G.copy(); P.revert_op(G, op); children.append((Gc, r, part[bi][0], part[bi][1] + 1))
            pr = beam[bi][1]
            rows.append(dict(depth=depth, rank=rank, parent=bi, w_parent=worst(pr), bind_parent=_bind(pr), w_child=worst(r),
                             w_hat=float(wh), r_avg_path_length=float(r[1]), rhat_avg_path_length=float(rh[1])))
            bw = min(bw, float(worst(r)))
        if min(float((np.abs(c_[1]) / band[0]).max()) for c_ in children) <= 1.0:
            return end(1, depth), rows
        beam = M._beam_keep(children, cfg)
    return end(0, None), rows


def run_one(task):
    mode, arm, seed, ti = task
    od = OUT / mode; od.mkdir(parents=True, exist_ok=True); stem = od / f"{arm}_s{seed}_t{ti}"
    if stem.with_suffix(".json").exists():
        return str(stem)
    import pandas as pd
    M = mod(); t0 = time.perf_counter()
    cfg, pol = make_cfg(mode, arm, seed); env, groups, sd, fam, w = setup(cfg, arm, seed, ti); band = M.get_band(BAND)
    if pol == "beam_sketch":
        s, rows = sketch_beam_logged(env, groups, sd, cfg, band, fam)
        pd.DataFrame(rows).to_csv(str(stem) + ".steps.csv", index=False)
    else:
        out = M.rollout(pol, None, env, groups, sd, cfg, fam=fam, weights=w)
        tr = out["traj"]; hit = next((i for i, r_ in enumerate(tr) if M.TB.sat_band(r_, band)), None)
        pd.DataFrame(dict(step=range(len(tr)), w=[M.worst(r_) for r_ in tr], bind=[_bind(r_) for r_ in tr], oracle_cum=out["oracle_cum"],
                          tot_cum=out["tot_cum"])).to_csv(str(stem) + ".steps.csv", index=False)
        s = dict(sat=int(hit is not None), oracle_calls=int(out["oracle"]), depth_hit=hit, best_worst=float(out["best_worst"]),
                 start_hash=out["start_hash"], oracle_total=int(out["oracle_total"]),
                 oracle_total_to_hit=int(out["tot_cum"][hit]) if hit is not None else int(out["oracle_total"]))
    s.update(selector=mode, arm=arm, seed=seed, target=ti, family=fam, sketch_lam_scale=cfg.sketch_lam_scale,
             wall_s=round(time.perf_counter() - t0, 2))
    tmp = stem.with_suffix(".json.tmp"); tmp.write_text(json.dumps(s, default=float)); os.replace(tmp, stem.with_suffix(".json"))
    return str(stem)


def collect():
    """Per-selector tables in the layout of results/runs/extended_ba_replay/, and agreement with the released frontier tables."""
    import pandas as pd
    RS = _REPO / "results" / "runs"; rec = {}
    if (RS / "frontier").is_dir():
        rd = lambda p: pd.read_csv(RS / p, low_memory=False, dtype={"start_hash": str})
        fr = rd("frontier/sketch_K64_q5.csv.gz"); gk = rd("frontier/greedy_K32.csv.gz")
        rec = {"sketch_beam": fr[fr.policy == "beam_sketch"], "sketch_v8": fr[fr.policy == "sketch_k8"], "greedy_K32": gk[gk.policy == "greedy"]}
        if (RS / "beam_width" / "sketch_beam_b1_v4.csv.gz").exists():
            rec["sketch_beam_b1_v4"] = rd("beam_width/sketch_beam_b1_v4.csv.gz")
    cols = ["selector", "arm", "seed", "target", "family", "sat", "oracle_calls", "oracle_total", "depth_hit", "best_worst", "start_hash",
            "sketch_lam_scale"]
    for mode in MODES:
        fs = sorted(glob.glob(str(OUT / mode / "*.json")))
        if not fs:
            continue
        r = pd.DataFrame([json.loads(Path(f).read_text()) for f in fs])
        r = r[cols + (["oracle_total_to_hit"] if "oracle_total_to_hit" in r else [])].sort_values(["arm", "seed", "target"])
        r["depth_hit"] = r.depth_hit.astype("Int64"); st = []
        for _, k in r.iterrows():
            try:
                st.append(pd.read_csv(OUT / mode / f"{k.arm}_s{k.seed}_t{k.target}.steps.csv").assign(arm=k.arm, seed=k.seed, target=k.target))
            except pd.errors.EmptyDataError:
                pass
        st = pd.concat(st, ignore_index=True); st = st[["arm", "seed", "target"] + [c for c in st.columns if c not in ("arm", "seed", "target")]]
        gz = dict(method="gzip", mtime=0)
        r.to_csv(OUT / f"{mode}_runs.csv.gz", index=False, float_format="%.9g", compression=gz)
        st.to_csv(OUT / f"{mode}_steps.csv.gz", index=False, float_format="%.9g", compression=gz)
        msg = f"{mode}: {len(r)} runs, {int(r.sat.sum())} satisfied"
        if mode in rec:
            x = rec[mode]; x = x[x.band == BAND]
            m = r.merge(x, on=["arm", "seed", "target"], suffixes=("", "_rec"))
            same = ((m.sat == m.sat_rec.astype(float)) & (m.oracle_calls == m.oracle_calls_rec) & (m.oracle_total == m.oracle_total_rec)
                    & (m.start_hash == m.start_hash_rec))
            msg += f"; equal to the released run rows: {int(same.sum())}/{len(r)}"
        print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selector", choices=list(MODES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--targets", type=int, nargs="+", default=EXTENDED_BA)
    ap.add_argument("--runs", type=str, default=None, help="explicit runs 'operator:seed:target,...' (overrides --seeds/--arms/--targets)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--collect", action="store_true", help="write the per-selector tables and compare with the released runs")
    a = ap.parse_args()
    if a.collect:
        collect(); return
    if not a.selector:
        ap.error("--selector is required unless --collect")
    tasks = [(a.selector, A, s, ti) for s in a.seeds for A in a.arms for ti in a.targets]
    if a.runs:
        tasks = [(a.selector, r.split(":")[0], int(r.split(":")[1]), int(r.split(":")[2])) for r in a.runs.split(",")]
    t0 = time.time()
    with Pool(max(1, a.workers), maxtasksperchild=8) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks)):
            print(f"[{i + 1}/{len(tasks)}] {r}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

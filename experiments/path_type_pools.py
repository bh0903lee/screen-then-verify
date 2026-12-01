"""Fixed-state diagnostic of the path-length proposal type on the candidate-pool states (typed swap, seeds 30-34); --select chooses the path-type variant used by --tswap-path auto."""
import argparse, json, random, sys, time
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd
import run_experiment as M, operators as P, sketch as SK, graph_env as base

KEYS = base.KEYS; IL = KEYS.index("avg_path_length")
OUT = _REPO / "results" / "path_type_pools"
POOLS = [(1, "t4_32", None, 32, False, 8), (2, "C_32", "C", 32, True, 8), (3, "P_32", "P", 32, True, 8), (4, "G_32", "G", 32, True, 8),
         (5, "uni128", "uniform", 128, None, 8), (6, "t4_64", None, 64, False, 8), (7, "mixC_64", "C", 64, False, 8), (8, "mixP_64", "P", 64, False, 8),
         (9, "mixG_64", "G", 64, False, 8), (10, "fake_64", "fake", 64, False, 8),
         (11, "C32r_32", "C", 32, True, 32), (12, "Callr_32", "C", 32, True, 0), (13, "mixC32r_64", "C", 64, False, 32), (14, "mixCallr_64", "C", 64, False, 0)]
SEL_CAND = {"mixP_64": ("P", 8), "mixG_64": ("G", 8), "mixC32r_64": ("C", 32), "mixCallr_64": ("C", 0)}


def uniform_pool(G, K, rng):
    import networkx as nx
    edges = list(G.edges()); out = []; seen = set()
    for _ in range(3 * K):
        if len(out) >= K:
            break
        op = P._sample_swap(G, edges, rng)
        if op is None or (op[0], op[1]) in seen:
            continue
        seen.add((op[0], op[1])); P.apply_op(G, op); ok = nx.is_connected(G); P.revert_op(G, op)
        if ok:
            out.append((op[0], op[1], "uniform"))
    return out


def make_pool(G, res, mode, K, only, rng, kband, roots=8):
    P.PATH_CFG = None if mode in (None, "uniform") else dict(mode=mode, roots=int(roots), replace=None, only=bool(only))
    P.STATS_ON = True; P.path_stats_reset(); t0 = time.perf_counter()
    try:
        if mode == "uniform":
            ops = uniform_pool(G, K, rng)
        else:
            ops, _, _ = P.gen_ops(G, ["tswap"], K, rng, res=res, kband=kband, mask_connected=True)
    finally:
        st = dict(P.PATH_STATS); P.PATH_CFG = None; P.STATS_ON = False; P.path_stats_reset()
    return ops, time.perf_counter() - t0, st


def collect(seed, n_targets, steps, kmax=128):
    M.set_oracle_lam("exact")
    cfg = M.Cfg(K=kmax, oracle_lam="exact", warm_cache="results/start_cache/pool_states", target_cache="results/start_cache/pool_states")
    cfg.arm_weights = M.arm_weights_of("S_tswap"); groups = P.arm_groups("S_tswap"); kappa = M.resolve_lam_scale("auto:sketch_calibration__N200_seeds20-22", arm="S_tswap")
    m4 = pd.read_csv(_REPO / f"results/run_candidate_pool__evaluation_states/cand_S_tswap_s{seed}.csv").groupby(["target", "step"]).first()
    _, et = M.targets_for(cfg, seed); cand = []; srows = []; last = max(steps); n_chk = 0; t0 = time.time()
    for ti, (t, fam) in enumerate(et[:n_targets]):
        env = M.make_eval_env(t, cfg); sd = 7000 + seed + ti
        G, res, _ = M.reset_connected(env, sd); G = G.copy(); rng = random.Random(sd); rng_sk = random.Random(sd * 7 + 1); n = G.number_of_nodes()
        cfg8 = M.Cfg(K=32, oracle_lam="exact"); cfg8.arm_weights = cfg.arm_weights
        for step in range(last + 1):
            if step in steps:
                P.PATH_CFG = None
                ops, fied = M.candidates(G, groups, res, rng, cfg, with_fied=True, acc={}, env=env)
                if len(ops) >= 8:
                    perm = list(range(len(ops))); random.Random(sd * 31 + step).shuffle(perm)
                    sk = SK.state_sketch(G, n, rng_sk); S_ = P.degree_stats(G); W0_ = M.worst(res)
                    for ci in perm:
                        SK.cand_deltas(G, ops[ci], sk, res, lam_scale=kappa); P.ext_features(G, ops[ci], S_, fied, W0_)
                        P.apply_op(G, ops[ci]); P.revert_op(G, ops[ci])
                if (ti, step) in m4.index:
                    ref = np.array([m4.loc[(ti, step), f"r0_{k}"] for k in KEYS], np.float64)
                    assert np.allclose(ref, np.asarray(res, np.float64), atol=1e-6), f"seed {seed} target {ti} step {step}: state differs from M4"
                    n_chk += 1
                want = P._want(res, "avg_path_length")
                if want != 0:
                    W0 = M.worst(res); Gw = G.copy()
                    for v, name, mode, K, only, roots in POOLS:
                        ops, tp, st = make_pool(Gw, res, mode, K, only, random.Random(sd * 1009 + step * 17 + v), cfg.kband, roots)
                        srows.append(dict(seed=seed, target=ti, family=fam, step=step, pool=name, want=want, W0=W0, requested=K, produced=len(ops),
                                          t_prop=round(tp, 4), **{k: st.get(k, 0) for k in P._PSTAT_KEYS if k != "t_prop_s"},
                                          **{f"r0_{k}": float(res[i]) for i, k in enumerate(KEYS)}))
                        for pos, op in enumerate(ops):
                            r1 = np.asarray(M.eval_op(env, Gw, op), np.float64)
                            cand.append(dict(seed=seed, target=ti, family=fam, step=step, pool=name, pos=pos, label=op[2], want=want, W0=W0,
                                             W1=float(np.abs(r1).max()), **{f"r0_{k}": float(res[i]) for i, k in enumerate(KEYS)},
                                             **{f"r1_{k}": float(r1[i]) for i, k in enumerate(KEYS)}))
            if step == last:
                break
            ops8 = M.candidates(G, groups, res, rng, cfg8, acc={}, env=env)
            if not ops8:
                break
            pool = ops8 if len(ops8) <= 8 else rng.sample(ops8, 8); op, bsc, rsel = None, 1e18, None
            for c in pool:
                r = M.eval_op(env, G, c); w = M.worst(r)
                if w < bsc:
                    bsc, op, rsel = w, c, r
            P.apply_op(G, op); res = np.asarray(rsel, np.float32)
        print(f"  seed {seed} target {ti} ({fam}) done: {len(cand)} candidates, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cand).to_csv(OUT / f"cand_s{seed}.csv", index=False); pd.DataFrame(srows).to_csv(OUT / f"states_s{seed}.csv", index=False)
    (OUT / f"pools_s{seed}.DONE").write_text(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), m4_states_checked=n_chk,
                                                              active_states=len({(r["target"], r["step"]) for r in srows}))))
    print("wrote", OUT, len(cand), "candidates,", n_chk, "states checked against M4")


def _load(seeds=None):
    fs = sorted(OUT.glob("cand_s*.csv")); fs = [f for f in fs if seeds is None or int(f.stem.split("_s")[1]) in seeds]
    c = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    s = pd.concat([pd.read_csv(OUT / f.name.replace("cand_", "states_")) for f in fs], ignore_index=True)
    c["dl"] = c["r1_avg_path_length"] - c["r0_avg_path_length"]
    c["dlam"] = c["r1_spectral_gap"] - c["r0_spectral_gap"]
    c["good"] = (c.dl * c.want > 0).astype(float)
    c["dir"] = np.where(c.want < 0, "reduce", "increase"); s["dir"] = np.where(s.want < 0, "reduce", "increase")
    return c, s


def state_table(c):
    rows = []
    for (sd, ti, st, pool), x in c.groupby(["seed", "target", "step", "pool"]):
        b = x.loc[x.W1.idxmin()]
        rows.append(dict(seed=sd, target=ti, step=st, pool=pool, dir=x.dir.iloc[0], family=x.family.iloc[0], n=len(x), good=x.good.mean(),
                         dl_med=x.dl.median(), W0=x.W0.iloc[0], minW=x.W1.min(), dabs_l=abs(b.r0_avg_path_length) - abs(b.r1_avg_path_length)))
        if pool == "uni128":
            y = x[x.good > 0]
            rows.append(dict(seed=sd, target=ti, step=st, pool="exactdir", dir=x.dir.iloc[0], family=x.family.iloc[0], n=len(y), good=1.0 if len(y) else np.nan,
                             dl_med=y.dl.median() if len(y) else np.nan, W0=x.W0.iloc[0], minW=y.W1.min() if len(y) else np.nan,
                             dabs_l=(abs(y.loc[y.W1.idxmin()].r0_avg_path_length) - abs(y.loc[y.W1.idxmin()].r1_avg_path_length)) if len(y) else np.nan))
    return pd.DataFrame(rows)


def select():
    c, s = _load(); st = state_table(c)
    pv = st.pivot_table(index=["seed", "target", "step", "dir"], columns="pool", values="minW")
    gain = {Y: (pv["mixC_64"] - pv[Y]).groupby(level="seed").mean() for Y in SEL_CAND}
    sm = {Y: float(gain[Y].mean()) for Y in SEL_CAND}
    best = max(SEL_CAND, key=lambda Y: (sm[Y], -list(SEL_CAND).index(Y)))
    by_dir = {d: {Y: float((pv.xs(d, level="dir")["mixC_64"] - pv.xs(d, level="dir")[Y]).groupby(level="seed").mean().mean()) for Y in SEL_CAND}
              for d in sorted(set(pv.index.get_level_values("dir")))}
    x, roots = SEL_CAND[best]
    js = dict(x=x, roots=roots, pool=best,
              rule="all path-active states (seeds 30–34): argmax_Y seed-mean[minW(mixC_64) − minW(mix_Y)], Y ∈ P8, G8, C32, C-all; tie → that order",
              seed_mean={k: round(v, 5) for k, v in sm.items()}, per_seed={k: {int(a): round(float(b), 5) for a, b in v.items()} for k, v in gain.items()},
              by_direction={d: {k: round(v, 5) for k, v in g.items()} for d, g in by_dir.items()},
              n_states=int(len(pv)), g_pair_draws=P.PATH_GPAIR, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "selection.json").write_text(json.dumps(js, indent=1)); print(json.dumps(js, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--targets", type=int, default=28)
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 6, 12, 18, 24, 30]); ap.add_argument("--select", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out) if Path(a.out).is_absolute() else _REPO / a.out
    if a.select:
        select()
    else:
        collect(a.seed, a.targets, sorted(a.steps))

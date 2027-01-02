"""What a tolerance band means: the five statistics of graphs redrawn from the generator of each Mixed evaluation target with the same parameters (only the graph seed changes), against the tolerance units and the u = 0.4 half-widths."""
import argparse, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "stv"), str(REPO / "experiments")]
import targets as PT
import graph_env as base

OUT = REPO / "results" / "finite_size_spread"
KEYS = PT.KEYS
EPS = np.array([base.TOL[k] for k in KEYS])
U = 0.4
REAL_MANIFEST = REPO / "data" / "networks.csv"


def real_iqr():
    d = pd.read_csv(REAL_MANIFEST)
    assert len(d) == 28
    return {k: float(np.percentile(d[k].astype(float), 75) - np.percentile(d[k].astype(float), 25)) for k in KEYS}


def replay(seed, n=28, families=PT.FAMILIES, kband=PT.KBAND):
    rng = np.random.default_rng(seed + 1); out = []; i = 0; fails = 0
    while len(out) < n and fails < 10 * len(families):
        fam = families[i % len(families)]; i += 1
        got = None
        for _ in range(80):
            st = rng.bit_generator.state
            try:
                G = PT.GEN[fam](rng)
            except Exception:
                continue
            if G is None or G.number_of_nodes() < PT.MIN_N or not nx.is_connected(G):
                continue
            kb = 2 * G.number_of_edges() / G.number_of_nodes()
            if not (kband[0] <= kb <= kband[1]):
                continue
            t = PT.target_from(G)
            if t is not None:
                got = (t, st); break
        if got is None:
            fails += 1; continue
        out.append(({k: got[0][k] for k in KEYS}, fam, got[1]))
    assert len(out) == n
    return out


def rep_job(args):
    s, ti, fam, state, tvals, reps = args
    res = []; tries = 0; r = 0
    orig_seed = PT._seed
    while len(res) < reps and tries < reps * 50:
        tries += 1
        gseed = int(np.random.default_rng([s, ti, tries]).integers(1 << 30))
        rng = np.random.default_rng(); rng.bit_generator.state = state
        PT._seed = lambda _rng, _g=gseed: _g
        try:
            G = PT.GEN[fam](rng)
        except Exception:
            G = None
        finally:
            PT._seed = orig_seed
        if G is None or G.number_of_nodes() < PT.MIN_N or not nx.is_connected(G):
            continue
        kb = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (PT.KBAND[0] <= kb <= PT.KBAND[1]):
            continue
        t = PT.target_from(G)
        if t is None:
            continue
        res.append(dict(seed=s, target=ti, family=fam, rep=r, graph_seed=gseed, n_nodes=G.number_of_nodes(), kbar=round(kb, 3),
                        **{k: t[k] for k in KEYS}, **{f"t_{k}": tvals[k] for k in KEYS}))
        r += 1
    return res, (s, ti, fam, tries, len(res))


def cache_targets(s):
    for f in glob.glob(str(REPO / "results/start_cache/mixed_shared/targets_*.json")):
        js = json.load(open(f)); idn = js["ident"]
        if idn.get("seed") == s and idn.get("source") == "mix7" and idn.get("eval") == 28 and idn.get("oracle_lam") == "exact" \
                and idn.get("families") is None and "mean_degree" not in idn:
            return [(t, fam) for t, fam in js["eval"]]
    return None


def summarize(g, grp):
    iqr = real_iqr(); rows = []
    for key, x in (g.groupby(grp) if grp else [("all", g)]):
        for j, k in enumerate(KEYS):
            v = x.groupby(["seed", "target"])[k].var(ddof=1)
            sd_w = float(np.sqrt(v.mean()))
            sd_t = float(x.drop_duplicates(["seed", "target"])[f"t_{k}"].std(ddof=1))
            dev = (x[k] - x[f"t_{k}"]).abs()
            hw = U * EPS[j]
            rows.append(dict(group=key, stat=k, n_targets=x.groupby(["seed", "target"]).ngroups, n_graphs=len(x), eps=EPS[j], half_width=hw,
                             sd_within=sd_w, sd_targets=sd_t, hw_over_sdw=hw / sd_w, eps_over_sdw=EPS[j] / sd_w,
                             sdw_over_sdt=sd_w / sd_t, iqr_real=iqr[k], eps_over_iqr=EPS[j] / iqr[k],
                             hw_over_iqr=hw / iqr[k], sdw_over_iqr=sd_w / iqr[k], in_band_frac=float((dev <= hw).mean()), med_dev_over_hw=float((dev / hw).median())))
        W = np.max(np.abs(x[KEYS].values - x[[f"t_{k}" for k in KEYS]].values) / EPS, axis=1)
        rows.append(dict(group=key, stat="joint_W", n_targets=x.groupby(["seed", "target"]).ngroups, n_graphs=len(x),
                         in_band_frac=float((W <= U).mean()), med_dev_over_hw=float(np.median(W) / U),
                         in_band_frac_u1=float((W <= 1.0).mean())))
    return pd.DataFrame(rows)


def post(g, acc):
    tries = int(acc.tries.sum()); n_all = len(g)
    ok = acc[acc.kept >= 5][["seed", "target"]]
    g = g.merge(ok, on=["seed", "target"])
    assert g.groupby(["seed", "target"]).ngroups >= 0.95 * 280, "too many targets without replicates"
    fam = summarize(g, "family"); fam.round(5).to_csv(OUT / "family.csv", index=False)
    allr = summarize(g, None)
    mm = fam[fam.stat != "joint_W"].groupby("stat").agg(hw_over_sdw_min=("hw_over_sdw", "min"), hw_over_sdw_med=("hw_over_sdw", "median"),
                                                       hw_over_sdw_max=("hw_over_sdw", "max"), in_band_min=("in_band_frac", "min"),
                                                       in_band_max=("in_band_frac", "max"), sdw_over_sdt_min=("sdw_over_sdt", "min"),
                                                       sdw_over_sdt_max=("sdw_over_sdt", "max"))
    jm = fam[fam.stat == "joint_W"]
    allr = allr.merge(mm.reset_index(), on="stat", how="left")
    allr.loc[allr.stat == "joint_W", "in_band_min"] = jm.in_band_frac.min(); allr.loc[allr.stat == "joint_W", "in_band_max"] = jm.in_band_frac.max()
    allr["accept_rate"] = n_all / tries; allr["n_targets_short"] = int((acc.kept < acc.kept.max()).sum())
    allr.round(5).to_csv(OUT / "summary.csv", index=False)
    print(allr.round(3).to_string()); print(fam.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    if a.summarize_only:
        return post(pd.read_csv(OUT / "graphs.csv"), pd.read_csv(OUT / "accept.csv"))
    t0 = time.time(); jobs = []
    for s in range(10):
        rp = replay(7000 + s)
        ref = PT.sample_targets(28, 7000 + s)
        assert [(t, f) for t, f, _ in rp] == [({k: t[k] for k in KEYS}, f) for t, f in ref], f"replay != sample_targets seed {s}"
        cc = cache_targets(s)
        assert cc is not None, f"no mixed_shared target cache for seed {s}"
        for (t, f, _), (tc, fc) in zip(rp, cc):
            assert f == fc and all(abs(t[k] - tc[k]) < 1e-9 for k in KEYS), (s, t, tc)
        jobs += [(s, ti, f, st, t, a.reps) for ti, (t, f, st) in enumerate(rp)]
    print(f"replay ok: {len(jobs)} targets match targets.sample_targets and the mixed_shared cache ({time.time() - t0:.0f}s)", flush=True)
    with Pool(a.workers) as pool:
        outs = pool.map(rep_job, jobs, chunksize=2)
    rows = [r for o, _ in outs for r in o]
    acc = pd.DataFrame([t for _, t in outs], columns=["seed", "target", "family", "tries", "kept"])
    g = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT / "graphs.csv", index=False); acc.to_csv(OUT / "accept.csv", index=False)
    print("acceptance by family:\n", acc.groupby("family").agg(targets=("kept", "size"), short=("kept", lambda k: int((k < a.reps).sum())),
          min_kept=("kept", "min"), tries=("tries", "sum"), kept=("kept", "sum")).to_string(), flush=True)
    post(g, acc)
    print(f"graphs {len(g)} tries {int(acc.tries.sum())} wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

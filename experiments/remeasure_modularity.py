"""Modularity of the same graphs (targets, starts, first-hit graphs of the partition check) under other partition heuristics: CNM, Louvain and Leiden (20 seeds each) and the higher-precision oracle."""
import argparse
import json
import random
import sys
import time
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import greedy_modularity_communities, louvain_communities
from networkx.algorithms.community.quality import modularity as nx_modularity
import run_experiment as M, targets as PT, graph_env as base

KEYS = base.KEYS
NSEED = 20
OUT = _REPO / "results" / "remeasured_modularity"
WC = "results/start_cache"
O1_TAGS = {"partition_check__standard_rerun_sketch_K64_q5": "beam_sketch", "partition_check__standard_rerun_greedy_K32": "greedy", "partition_check__standard_rerun_greedy_K64": "greedy"}
O2_TAGS = {"partition_check__higher_precision_sketch_K64_q5": "beam_sketch", "partition_check__higher_precision_greedy_K64": "greedy", "partition_check__higher_precision_greedy_K32": "greedy"}
ARMS4 = ["S_swap", "S_tswap", "S_tadddel", "S_rewire"]
HIT_KEYS = {"hit": "u0.4", "hit_u0.3": "u0.3"}


def canonical(G):
    H = nx.Graph(); H.add_nodes_from(sorted(int(v) for v in G.nodes()))
    H.add_edges_from(sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in G.edges()))
    return H


def from_edges(E):
    H = nx.Graph(); E = [(int(u), int(v)) for u, v in np.asarray(E).reshape(-1, 2)]
    H.add_nodes_from(sorted({x for e in E for x in e})); H.add_edges_from(sorted((min(u, v), max(u, v)) for u, v in E))
    return H


def leiden_q(H, seed):
    import igraph as ig
    nodes = list(H.nodes()); ix = {v: i for i, v in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(ix[u], ix[v]) for u, v in H.edges()])
    random.seed(seed)
    part = g.community_leiden(objective_function="modularity", resolution=1.0, n_iterations=-1)
    return float(nx_modularity(H, [{nodes[i] for i in c} for c in part]))


def q_table(G):
    H = canonical(G); out = {"n_nodes": H.number_of_nodes(), "n_edges": H.number_of_edges()}
    out["Q_cnm"] = float(nx_modularity(H, list(greedy_modularity_communities(H))))
    lv = [float(nx_modularity(H, louvain_communities(H, seed=s))) for s in range(NSEED)]
    ld = [leiden_q(H, s) for s in range(NSEED)]
    out.update({f"Q_louv_s{s}": v for s, v in enumerate(lv)}); out.update({f"Q_leid_s{s}": v for s, v in enumerate(ld)})
    out["Q_best"] = float(M._modularity_best(G))
    assert abs(out["Q_best"] - max([out["Q_cnm"]] + lv[:5])) < 1e-12, "best oracle != max(cnm, louvain s0–4) on the canonical graph"
    out.update(Q_louv_max=max(lv), Q_louv_med=float(np.median(lv)), Q_leid_max=max(ld),
               Q_louv_range=max(lv) - min(lv), Q_leid_range=max(ld) - min(ld))
    return out


def stats5(G):
    m = base.compute_metrics(G, KEYS)
    return {k: float(m[k]) for k in KEYS}


def _cfg():
    M.set_oracle_lam("exact"); M.set_oracle_q("cnm")
    c = M.Cfg(oracle_lam="exact", warm_cache=f"{WC}/mixed_shared", target_cache=f"{WC}/mixed_shared", warm_strict=True); c.arm_weights = None
    return c


def _meta(path, extra):
    path.with_name(path.name + ".meta.json").write_text(json.dumps(dict(**extra), indent=1))


def part_pre(seed, limit=None):
    cfg = _cfg(); _, ev = M.targets_for(cfg, seed)
    src = PT.sample_targets(28, 7000 + seed, with_graph=True)
    exp = M.expected_starts("frontier__sketch_K64_q5", "S_tswap", seed)
    rows = []; dmax = 0.0
    for ti, ((t, fam), (ts, fs)) in enumerate(zip(ev, src)):
        if limit is not None and ti >= limit:
            break
        assert fam == fs and all(abs(float(t[k]) - float(ts[k])) < 1e-9 for k in KEYS), f"seed {seed} target {ti}: sampler != cache"
        Gs = from_edges(ts["_graph_edges"]); s5 = stats5(Gs)
        d = max(abs(s5[k] - float(t[k])) for k in KEYS); dmax = max(dmax, d)
        assert d < 1e-6, f"B1-5(a) seed {seed} target {ti}: recomputed stats differ from the cache by {d:.2e}"
        rows.append(dict(seed=seed, target=ti, family=fam, kind="target", tag="", arm="", policy="", band="",
                         **{f"t_{k}": float(t[k]) for k in KEYS}, **{f"s_{k}": s5[k] for k in KEYS}, **q_table(Gs)))
        env = M.make_eval_env(t, cfg); G0, res0, _ = M.reset_connected(env, 7000 + seed + ti)
        h = M.graph_hash(G0); assert h == exp[ti], f"seed {seed} target {ti}: start {h} != Table-3 start {exp[ti]}"
        s0 = stats5(G0)
        rows.append(dict(seed=seed, target=ti, family=fam, kind="start", tag="mixed_shared", arm="", policy="", band="", start_hash=h,
                         **{f"t_{k}": float(t[k]) for k in KEYS}, **{f"s_{k}": s0[k] for k in KEYS},
                         **{f"r_{k}": float(v) for k, v in zip(KEYS, res0)}, **q_table(G0)))
        print(f"  seed {seed} target {ti} ({fam}) done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"pre_s{seed}.csv"
    df = pd.DataFrame(rows); df.to_csv(f, index=False); _meta(f, dict(part="pre", seed=seed, target_stat_maxdiff=dmax, n=len(df)))
    print("wrote", f, len(df))


def part_hits(seed, limit=None):
    cfg = _cfg(); _, ev = M.targets_for(cfg, seed); rows = []; n_bad = 0
    tags = {**O1_TAGS, **O2_TAGS}
    for tag, pol in tags.items():
        od = _REPO / "results" / f"run_{tag}"
        if tag.endswith("o1_gk64") and seed != 0:
            continue
        for arm in ARMS4:
            for ti, (t, fam) in enumerate(ev):
                if limit is not None and ti >= limit:
                    break
                f = od / "graphs" / f"{arm}_seed{seed}_{pol}_t{ti}.npz"
                if not f.exists():
                    raise FileNotFoundError(f)
                z = np.load(f)
                for key, band in HIT_KEYS.items():
                    if key not in z.files or len(z[key]) == 0:
                        continue
                    G = from_edges(z[key]); s5 = stats5(G)
                    r = {k: (s5[k] - float(t[k])) / base.TOL[k] for k in KEYS}
                    inb = bool(max(abs(v) for v in r.values()) <= float(band[1:]) + 1e-6)
                    if tag in O1_TAGS and not inb:
                        n_bad += 1; print(f"  WARNING {tag} {arm} t{ti} {band}: not in band under CNM (W = {max(abs(v) for v in r.values()):.4f})", flush=True)
                    rows.append(dict(seed=seed, target=ti, family=fam, kind="hit", tag=tag, arm=arm, policy=pol, band=band,
                                     oracle="O1" if tag in O1_TAGS else "O2", in_band_cnm=inb,
                                     **{f"t_{k}": float(t[k]) for k in KEYS}, **{f"s_{k}": s5[k] for k in KEYS},
                                     **{f"r_{k}": r[k] for k in KEYS}, **q_table(G)))
        print(f"  seed {seed} {tag} done ({len(rows)} graphs)", flush=True)
    assert n_bad == 0, f"B1-5(c): {n_bad} O1 first-hit graphs fall outside their band under the CNM oracle"
    OUT.mkdir(parents=True, exist_ok=True); f = OUT / f"hits_s{seed}.csv"
    df = pd.DataFrame(rows, columns=None if rows else ["seed", "target", "family", "kind", "tag", "arm", "policy", "band", "oracle", "in_band_cnm"])
    df.to_csv(f, index=False); _meta(f, dict(part="hits", seed=seed, n=len(df)))
    print("wrote", f, len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=("pre", "hits"), required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out) if Path(a.out).is_absolute() else _REPO / a.out
    t0 = time.time()
    (part_pre if a.part == "pre" else part_hits)(a.seed, a.limit)
    print(f"done in {time.time() - t0:.0f}s")

"""Train the learned swap proposal of operator S_pswap (Supplementary S13.2, A learned swap proposal).

Data: for each of the seven Mixed families, source graphs G0 (targets.sample_one with random streams 500000 + 1000 i_family + j,
disjoint from the target streams) are randomized by k connected uniform swaps, k in KS. At each randomized graph a candidate
set is built from the still-valid reversals of the applied swaps (most recent first, up to N_REV) and uniform swaps (N_UNI;
validation: POOL_VAL). Label y = 1[g > 0] with g = |added edges in E(G0)| - |removed edges in E(G0)| (operators.swap_gain):
the swap restores more edges of the unrandomized graph than it removes. Features: operators.pswap_features (16 local
features). Model: HistGradientBoostingClassifier (deterministic, random_state 0). No exact metric evaluation is used.

Models: mix7 (all seven families) and lofo_<family> (six families, <family> held out; used through --pswap-model
'.../lofo_{fam}.pkl'). Validation on separate source graphs (streams 600000 + ...): AUC and recall of the positives in the
top 32 of their candidate set, in <model>_val.json and summary.csv (not used by any reported number).

Outputs (--out, default results/models/swap_proposal): <model>.pkl {model, feat_version, families, n_graphs, ks},
<model>_val.json, summary.csv, data_<split>_<family>_*.npz (cache of the generated training data).
Usage: OMP_NUM_THREADS=1 python experiments/train_swap_proposal.py [--out results/models/swap_proposal]
"""
import argparse, json, pickle, random, sys, time
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, networkx as nx, pandas as pd
import operators as P, targets as PT

KS = (1, 2, 5, 10, 20, 50, 100, 200)
N_UNI, N_REV = 48, 16
POOL_VAL = 256
TOPN = 32
TRAIN_SEED0, VAL_SEED0 = 500_000, 600_000
DTRI_COL = 10                                        # index of the triangle-count change in pswap_features


def source_graph(fam, seed):
    t = PT.sample_one(fam, np.random.default_rng(seed))
    if t is None:
        return None
    G = nx.Graph(); G.add_nodes_from(range(t["_n_src"])); G.add_edges_from(t["_graph_edges"])
    return G


def pool_at(G0, k, rng_noise, rng_cand, n_uni, n_rev):
    """(X, g, src) for one randomized graph: reversals (src 1) first, then uniform swaps (src 0) up to n_uni + (n_rev - #reversals)."""
    G = G0.copy(); E0 = P.edge_set(G0)
    done = P.noise_swaps(G, k, rng_noise)
    ops, src, seen = [], [], set()
    for op in reversed(done):
        if len(ops) >= n_rev:
            break
        rv = P.swap_reverse(op)
        if P._valid(G, rv):
            ck = P.swap_canon(rv)
            if ck not in seen:
                seen.add(ck); ops.append(rv); src.append(1)
    want = n_uni + (n_rev - len(ops)) if n_rev else n_uni
    edges = list(G.edges()); tries = 0; n_u = 0
    while n_u < want and tries < 20 * want:
        tries += 1
        op = P._sample_swap(G, edges, rng_cand)
        if op is None:
            continue
        ck = P.swap_canon(op)
        if ck in seen:
            continue
        seen.add(ck); ops.append(op); src.append(0); n_u += 1
    S = P.degree_stats(G)
    X = np.stack([P.pswap_features(G, op, S) for op in ops]) if ops else np.zeros((0, P.PSWAP_DIM), np.float32)
    g = np.array([P.swap_gain(op, E0) for op in ops], np.int8)
    return X, g, np.array(src, np.int8), len(done)


def family_data(fam, split, n_graphs, ks, out, n_uni, n_rev):
    """Cached per-family data set: arrays X, g, src, graph, k."""
    fn = out / f"data_{split}_{fam}_g{n_graphs}_k{'-'.join(map(str, ks))}_u{n_uni}_r{n_rev}.npz"
    if fn.exists():
        z = np.load(fn)
        return {k_: z[k_] for k_ in z.files}
    fi = PT.FAMILIES.index(fam); base_seed = (TRAIN_SEED0 if split == "train" else VAL_SEED0) + 1000 * fi
    Xs, gs, srcs, gid, kk = [], [], [], [], []
    made = 0; i = 0
    while made < n_graphs and i < 5 * n_graphs:
        G0 = source_graph(fam, base_seed + i); i += 1
        if G0 is None:
            continue
        for ki, k in enumerate(ks):
            X, g, src, _ = pool_at(G0, k, random.Random(31337 * (base_seed + i) + ki), random.Random(4099 * (base_seed + i) + ki), n_uni, n_rev)
            Xs.append(X); gs.append(g); srcs.append(src); gid.append(np.full(len(g), made, np.int32)); kk.append(np.full(len(g), k, np.int32))
        made += 1
    if made < n_graphs:
        print(f"[swap proposal] WARNING {fam}/{split}: only {made}/{n_graphs} source graphs")
    D = dict(X=np.concatenate(Xs).astype(np.float32), g=np.concatenate(gs), src=np.concatenate(srcs),
             graph=np.concatenate(gid), k=np.concatenate(kk))
    out.mkdir(parents=True, exist_ok=True); np.savez_compressed(fn, **D)
    return D


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0)
    m.fit(X, y)
    return m


def _recall_at(score, y, groups, topn=TOPN):
    """Mean over candidate sets with at least one positive of (positives in the top n by score) / positives; ties by set order."""
    rec, base = [], []
    for gk in np.unique(groups):
        idx = np.flatnonzero(groups == gk); yy = y[idx]
        if yy.sum() == 0:
            continue
        order = np.lexsort((np.arange(len(idx)), -score[idx]))[:topn]
        rec.append(yy[order].sum() / yy.sum()); base.append(min(topn, len(idx)) / len(idx))
    return (float(np.mean(rec)) if rec else float("nan")), (float(np.mean(base)) if base else float("nan")), len(rec)


def val_metrics(model, D):
    from sklearn.metrics import roc_auc_score
    p = model.predict_proba(D["X"])[:, 1]; y = (D["g"] > 0).astype(int)
    auc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    pool = D["graph"].astype(np.int64) * 1000 + D["k"]
    rec, base, npool = _recall_at(p, y, pool)
    rec_tri, _, _ = _recall_at(D["X"][:, DTRI_COL], y, pool)
    u = D["src"] == 0; yu = y[u]                       # uniform swaps only: the distribution of the online proposal
    auc_u = float(roc_auc_score(yu, p[u])) if 0 < yu.sum() < len(yu) else float("nan")
    rec_u, _, npool_u = _recall_at(p[u], yu, pool[u]); rec_u_tri, _, _ = _recall_at(D["X"][u, DTRI_COL], yu, pool[u])
    return dict(auc=round(auc, 4), recall32=round(rec, 4), base_rate32=round(base, 4), recall32_dtri=round(rec_tri, 4),
                n=int(len(y)), n_pos=int(y.sum()), n_pools=npool,
                auc_uni=round(auc_u, 4), recall32_uni=round(rec_u, 4), recall32_uni_dtri=round(rec_u_tri, 4),
                pos_rate_uni=round(float(yu.mean()), 5) if len(yu) else float("nan"), n_pools_uni=npool_u)


def run_all(out, families=PT.FAMILIES, n_graphs=60, n_val=10, ks=KS, pool_val=POOL_VAL):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    tr = {f: family_data(f, "train", n_graphs, ks, out, N_UNI, N_REV) for f in families}
    va = {f: family_data(f, "val", n_val, ks, out, pool_val, N_REV) for f in families}
    print(f"[swap proposal] data ready ({time.time() - t0:.0f}s)")
    models = {"mix7": list(families), **{f"lofo_{f}": [x for x in families if x != f] for f in families}}
    rows = []
    for name, fams in models.items():
        X = np.concatenate([tr[f]["X"] for f in fams]); y = np.concatenate([(tr[f]["g"] > 0).astype(int) for f in fams])
        m = fit(X, y)
        with open(out / f"{name}.pkl", "wb") as fh:
            pickle.dump(dict(model=m, feat_version=P.PSWAP_FEAT_VERSION, families=fams, n_graphs=n_graphs, ks=list(ks)), fh)
        evalfams = list(families) if name == "mix7" else [name[len("lofo_"):]]
        val = {f: val_metrics(m, va[f]) for f in evalfams}
        (out / f"{name}_val.json").write_text(json.dumps(dict(model=name, train_families=fams, n_train=int(len(y)),
                                                              train_pos_rate=round(float(y.mean()), 4), val=val), indent=1))
        rows += [dict(model=name, val_family=f, in_family=f in fams, **val[f]) for f in evalfams]
        print(f"[swap proposal] {name}: n={len(y)} " + " ".join(f"{f}:auc={val[f]['auc']}" for f in evalfams))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(f"[swap proposal] done ({time.time() - t0:.0f}s) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_REPO / "results" / "models" / "swap_proposal"))
    ap.add_argument("--n-graphs", type=int, default=60); ap.add_argument("--n-val", type=int, default=10)
    a = ap.parse_args()
    run_all(a.out, n_graphs=a.n_graphs, n_val=a.n_val)

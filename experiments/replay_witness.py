"""Recompute every graph found by an annealed chain (--witness) in a fresh process with the exact oracle, in the saved node order and order-free."""
import argparse, json, sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd, networkx as nx
import run_experiment as M, graph_env as base

KEYS = base.KEYS


def rebuild_exact(rec):
    G = nx.Graph(); G.add_nodes_from(rec["nodes"]); shared = {}
    for v, nb in zip(rec["nodes"], rec["adj"]):
        for u in nb:
            e = (min(u, v), max(u, v)); d = shared.setdefault(e, {})
            G._adj[v][u] = d
    assert all(G.has_edge(u, v) and G.has_edge(v, u) for v, nb in zip(rec["nodes"], rec["adj"]) for u in nb)
    return G


def rebuild_canonical(rec):
    G = nx.Graph(); G.add_nodes_from(range(len(rec["nodes"])))
    G.add_edges_from(sorted({(min(u, v), max(u, v)) for v, nb in zip(rec["nodes"], rec["adj"]) for u in nb})); return G


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); a = ap.parse_args()
    wd = M.io_utils.RES / f"run_{a.tag}" / "witness"; rows = []
    if not wd.is_dir():
        ap.error(f"witness directory does not exist: {wd}")
    witness_files = sorted(wd.glob("*.json"))
    if not witness_files:
        ap.error(f"no witness JSON files found in: {wd}")
    for f in witness_files:
        rec = json.loads(f.read_text()); orc = rec.get("oracle") or {}
        M.set_oracle_lam(orc.get("oracle_lam", "exact")); M.set_oracle_q(orc.get("oracle_q", "cnm")); M.set_oracle_apl(orc.get("oracle_apl", "nx"))
        row = dict(oracle_lam=orc.get("oracle_lam", "exact"), stop_reason=rec.get("stop_reason"), sa_stall_restarts=rec.get("sa_stall_restarts"), file=f.name, **{k: rec[k] for k in ("arm", "seed", "policy", "target", "orig_target", "family", "hit", "best_worst")})
        if rec["hit"]:
            tol = rec["tol"]; tg = rec["targets"]; U = float(rec.get("band", "u0.4")[1:]); row["band"] = rec.get("band", "u0.4")
            inrun = {k: tg[k] + rec["res_inrun"][i] * tol[k] for i, k in enumerate(KEYS)}
            for name, G in (("exact", rebuild_exact(rec)), ("canon", rebuild_canonical(rec))):
                m = base.compute_metrics(G, KEYS); r = np.array([(m[k] - tg[k]) / tol[k] for k in KEYS]); W = float(np.abs(r).max())
                row.update({f"{name}_W": W, f"{name}_pass": int(W <= U + 1e-9), f"{name}_connected": int(nx.is_connected(G)),
                            f"{name}_n": G.number_of_nodes(), f"{name}_m": G.number_of_edges(), **{f"{name}_{k}": m[k] for k in KEYS}})
            row.update({**{f"inrun_{k}": inrun[k] for k in KEYS}, **{f"post_{k}": rec["metrics_post"][k] for k in KEYS},
                        "inrun_W": float(np.abs(rec["res_inrun"]).max()), "dQ_exact_inrun": row["exact_modularity"] - inrun["modularity"],
                        "dQ_canon_inrun": row["canon_modularity"] - inrun["modularity"], "n_saved": rec["n_nodes"], "m_saved": rec["n_edges"],
                        "evals_to_hit": rec.get("evals_to_hit"), "edits_to_hit": rec.get("edits_to_hit")})
            if rec.get("start_degrees") is not None:
                Ge = rebuild_exact(rec); row["deg_seq_equal_start"] = int(sorted((d for _, d in Ge.degree()), reverse=True) == list(rec["start_degrees"]))
        rows.append(row)
    df = pd.DataFrame(rows); out = M.io_utils.RES / f"run_{a.tag}_replay.csv"; df.to_csv(out, index=False)
    h = df[df.hit == True] if len(df) else df
    print(f"{out.name}: {len(df)} records, {len(h)} witnesses; exact-order pass {int(h.exact_pass.sum()) if len(h) else 0}, "
          f"canonical pass {int(h.canon_pass.sum()) if len(h) else 0}; max |ΔQ exact−in-run| {h.dQ_exact_inrun.abs().max() if len(h) else 0}")
    sys.exit(0 if (not len(h) or h.exact_pass.all()) else 1)


if __name__ == "__main__":
    main()

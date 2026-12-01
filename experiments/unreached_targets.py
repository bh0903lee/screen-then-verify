"""The evaluation targets that no selector of the frontier satisfies at u = 0.4 with any of the four operators (read from the frontier runs); writes the --target-override input of the annealed chains."""
import argparse, json, sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd
import run_experiment as M, graph_env as base

SELECTORS = [("frontier__greedy_K2", "greedy"), ("frontier__greedy_K4", "greedy"), ("frontier__greedy_K8", "greedy"), ("frontier__greedy_K16", "greedy"), ("frontier__greedy_K32", "greedy"),
             ("frontier__beam", "beam"), ("frontier__sketch_K32_q1", "greedy"), ("frontier__sketch_K32_q1", "sketch"), ("frontier__sketch_K32_q1", "sketch_k8"), ("frontier__sketch_K32_q1", "beam_sketch"),
             ("frontier__sketch_K64_q5", "sketch"), ("frontier__sketch_K64_q5", "sketch_k8"), ("frontier__sketch_K64_q5", "beam_sketch"), ("frontier__greedy_K64", "greedy")]
ARMS = ("S_swap", "S_tswap", "S_tadddel", "S_rewire")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0-9"); ap.add_argument("--out", default="results/unreached_targets"); a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-")); seeds = list(range(lo, hi + 1))
    cfg = M.Cfg(oracle_lam="exact", warm_cache="results/start_cache/mixed_shared", target_cache="results/start_cache/mixed_shared")
    rows = []
    for tag, pol in SELECTORS:
        for A in ARMS:
            for s in seeds:
                f = M.io_utils.RES / f"run_{tag}" / f"{A}_seed{s}_{pol}.csv"
                if not f.exists():
                    sys.exit(f"incomplete grid: {f} missing")
                d = pd.read_csv(f); d = d[d.band == "u0.4"]
                if sorted(d.target) != list(range(28)) or d.sat.isna().any():
                    sys.exit(f"incomplete grid: {f} (targets {len(d)}, NaN sat {int(d.sat.isna().sum())})")
                bw = d["best_worst"] if "best_worst" in d else pd.Series(np.nan, index=d.index)
                rows += [dict(seed=s, target=int(t), family=fm, arm=A, tag=tag, policy=pol, sat=int(x), start_hash=str(h), best_worst=float(w))
                         for t, fm, x, h, w in zip(d.target, d.family, d.sat, d.start_hash, bw)]
    df = pd.DataFrame(rows)
    nh = df.groupby(["seed", "target"]).start_hash.nunique()
    assert (nh == 1).all(), f"start graphs differ across operators/selectors: {nh[nh > 1].head()}"
    g = df.groupby(["seed", "target", "family", "start_hash"]).agg(any_sat=("sat", "max"), best_w_min=("best_worst", "min")).reset_index()
    pop = g[g.any_sat == 0].copy()
    ents = {}
    for s in seeds:
        _, ev = M.targets_for(cfg, s)
        for r in pop[pop.seed == s].itertuples():
            t, fam = ev[r.target]; assert fam == r.family
            ents.setdefault(str(s), []).append(dict(orig_target=int(r.target), family=fam, orig={k: float(t[k]) for k in base.KEYS},
                                                    start_hash=r.start_hash, shift_id="unreached"))
    od = _REPO / a.out; od.mkdir(parents=True, exist_ok=True)
    (od / "population.json").write_text(json.dumps(dict(kind="unreached", rule="experiments/unreached_targets.py", selectors=SELECTORS,
                                                            arms=ARMS, seeds=ents), indent=1))
    pop.to_csv(od / "population.csv", index=False)
    print(f"population: {len(pop)} of {len(g)} targets unsatisfied by all {len(SELECTORS)} selectors × {len(ARMS)} operators at u0.4")
    print(pop.family.value_counts().to_string()); print("per seed:", pop.groupby("seed").size().to_dict())


if __name__ == "__main__":
    main()

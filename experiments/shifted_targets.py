"""Evaluation targets moved off the main correlation axis of the Mixed targets (the two least-variance directions of their correlation matrix, both signs); writes the --target-override files."""
import argparse, json, sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd
import run_experiment as M, graph_env as base

KEYS = base.KEYS
ARMS = ("S_swap", "S_tswap", "S_tadddel", "S_rewire")


N_NODES = 200; M_MAX = int(round(6.5 * N_NODES / 2))
ELL_LB = 2.0 - M_MAX / (N_NODES * (N_NODES - 1) / 2)


def domain_reason(x):
    C, ell, Q, lam, r = (x[k] for k in KEYS)
    if not 0 <= C <= 1: return "C"
    if ell < 1: return "ell"
    if ell < ELL_LB: return "ell_lb"
    if not 0 <= Q < 1: return "Q"
    if not 0 < lam <= 2: return "lam"
    if not -1 <= r <= 1: return "r"
    return ""


def table3_starts(tag, seed):
    m = {}
    for A in ARMS:
        try:
            for ti, h in M.expected_starts(tag, A, seed).items():
                if m.setdefault(ti, h) != h:
                    raise RuntimeError(f"seed {seed} target {ti}: start differs across operators")
        except FileNotFoundError:
            continue
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0-9"); ap.add_argument("--out", default="results/shifted_targets")
    ap.add_argument("--start-tag", default="frontier__sketch_K64_q5"); a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-")); seeds = list(range(lo, hi + 1))
    cfg = M.Cfg(oracle_lam="exact", warm_cache="results/start_cache/mixed_shared", target_cache="results/start_cache/mixed_shared")
    recs = []
    for s in seeds:
        _, ev = M.targets_for(cfg, s); st = table3_starts(a.start_tag, s)
        assert len(ev) == 28 and set(st) == set(range(28)), f"seed {s}: {len(ev)} targets, {len(st)} start hashes"
        for ti, (t, fam) in enumerate(ev):
            recs.append(dict(seed=s, target=ti, family=fam, start_hash=st[ti], **{k: float(t[k]) for k in KEYS}))
    df = pd.DataFrame(recs); X = df[KEYS].to_numpy(float)
    mu, sd = X.mean(0), X.std(0); Z = (X - mu) / sd; R = np.corrcoef(Z, rowvar=False); Ri = np.linalg.inv(R)
    lam, V = np.linalg.eigh(R)
    mahal = lambda z: float(np.sqrt(z @ Ri @ z))
    d0 = np.array([mahal(z) for z in Z]); D95 = float(np.percentile(d0, 95))
    dirs = {}
    for name, j in (("pc5", 0), ("pc4", 1)):
        v = V[:, j] * (1.0 if V[np.argmax(np.abs(V[:, j])), j] > 0 else -1.0)
        dirs[name + "+"] = (v, lam[j]); dirs[name + "-"] = (-v, lam[j])
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    rows = []; files = {}
    for dn, (v, lv) in dirs.items():
        ent = {}
        for i, r_ in df.iterrows():
            z = Z[i]; c = float(v @ z); Dt = D95 + 1e-3
            disc = c * c - lv * (d0[i] ** 2 - Dt ** 2)
            a_root = max(0.0, -c + np.sqrt(max(disc, 0.0))); a_ = max(a_root, float(np.sqrt(lv)))
            x_new = mu + sd * (z + a_ * v); x_new = {k: round(float(x_new[j]), 6) for j, k in enumerate(KEYS)}
            z_new = (np.array([x_new[k] for k in KEYS]) - mu) / sd; dm = mahal(z_new); why = domain_reason(x_new)
            rows.append(dict(direction=dn, seed=int(r_.seed), target=int(r_.target), family=r_.family, start_hash=r_.start_hash, a=a_,
                             mahal0=d0[i], mahal=dm, kept=int(not why), drop_reason=why,
                             **{f"orig_{k}": float(r_[k]) for k in KEYS}, **{f"new_{k}": x_new[k] for k in KEYS},
                             **{f"shift_tol_{k}": (x_new[k] - float(r_[k])) / M.TOL_DEFAULT[k] for k in KEYS}))
            if not why:
                ent.setdefault(str(int(r_.seed)), []).append(dict(orig_target=int(r_.target), family=r_.family,
                                                                  orig={k: float(r_[k]) for k in KEYS}, values=x_new,
                                                                  start_hash=r_.start_hash, shift_id=dn, mahal=round(dm, 4), mahal0=round(float(d0[i]), 4)))
        files[dn] = ent
    od = _REPO / a.out; od.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows); tab.to_csv(od / "shifted_targets.csv", index=False)
    for dn, ent in files.items():
        (od / f"{dn.replace('+', 'p').replace('-', 'm')}.json").write_text(json.dumps(dict(
            kind="shifted", direction=dn, rule="experiments/shifted_targets.py", D95=D95, seeds=ent), indent=1))
    summ = dict(n_targets=len(df), ell_lower_bound=ELL_LB, seeds=seeds, mean=dict(zip(KEYS, mu.tolist())), sd=dict(zip(KEYS, sd.tolist())),
                eigenvalues=lam.tolist(), participation_ratio=pr, eigvec_pc5=dirs["pc5+"][0].tolist(), eigvec_pc4=dirs["pc4+"][0].tolist(),
                mahal_orig_median=float(np.median(d0)), mahal_orig_p90=float(np.percentile(d0, 90)), D95=D95,
                cells={dn: dict(kept=int(g.kept.sum()), dropped=int((g.kept == 0).sum()), drop_reasons=g[g.kept == 0].drop_reason.value_counts().to_dict(),
                                mahal_median=float(g[g.kept == 1].mahal.median()), mahal_min=float(g[g.kept == 1].mahal.min()),
                                kept_by_family=g[g.kept == 1].family.value_counts().to_dict())
                       for dn, g in tab.groupby("direction")})
    (od / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("eigenvalues", "participation_ratio", "mahal_orig_median", "D95")}, indent=1))
    for dn, c in summ["cells"].items():
        print(dn, c)


if __name__ == "__main__":
    main()

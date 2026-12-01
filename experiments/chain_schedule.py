"""Cooling schedule of the annealed chains, chosen on calibration targets outside the evaluation seeds: --build picks the targets, --select picks the schedule read by --sa-sched auto:unreached_targets__calibration."""
import argparse, json, sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd
import run_experiment as M, graph_env as base

SEEDS = (20, 21, 22); ARMS = ("S_tswap", "S_tadddel"); N_CAL = 10
SCHEDULES = {"S1": (0.3, 0.01, 1), "S2": (0.1, 0.01, 1), "S3": (0.3, 0.01, 3)}
SCREEN_TAG = "unreached_targets__calibration_screen_greedy_K32"; CACHE = "results/start_cache/unreached_calibration"; POP = "results/unreached_targets/calibration_population.json"


def build():
    cfg = M.Cfg(oracle_lam="exact", warm_cache=CACHE, target_cache=CACHE); rows = []
    for A in ARMS:
        for s in SEEDS:
            f = M.io_utils.RES / f"run_{SCREEN_TAG}" / f"{A}_seed{s}_greedy.csv"
            if not f.exists():
                sys.exit(f"screen incomplete: {f}")
            d = pd.read_csv(f); d = d[d.band == "u0.4"]; assert sorted(d.target) == list(range(28))
            rows += [dict(seed=s, target=int(t), family=fm, sat=int(x), start_hash=str(h)) for t, fm, x, h in zip(d.target, d.family, d.sat, d.start_hash)]
    df = pd.DataFrame(rows); g = df.groupby(["seed", "target", "family", "start_hash"]).sat.max().reset_index(); g = g[g.sat == 0]
    by = {f: list(x.sort_values(["seed", "target"]).itertuples()) for f, x in g.groupby("family")}
    pick = []
    while len(pick) < N_CAL and any(by.values()):
        for f in M.FAMILIES:
            if by.get(f) and len(pick) < N_CAL:
                pick.append(by[f].pop(0))
    ents = {}
    for s in SEEDS:
        _, ev = M.targets_for(cfg, s)
        for r in [p for p in pick if p.seed == s]:
            t, fam = ev[r.target]
            ents.setdefault(str(s), []).append(dict(orig_target=int(r.target), family=fam, orig={k: float(t[k]) for k in base.KEYS},
                                                    start_hash=r.start_hash, shift_id="calibration"))
    Path(_REPO / POP).parent.mkdir(parents=True, exist_ok=True)
    (_REPO / POP).write_text(json.dumps(dict(kind="calibration", rule="experiments/chain_schedule.py", seeds=ents), indent=1))
    print(f"calibration pool: {len(g)} unsatisfied, picked {len(pick)}:", pd.Series([p.family for p in pick]).value_counts().to_dict())


def select():
    tab = []
    for name, (t0, t1, R) in SCHEDULES.items():
        for A in ARMS:
            for s in SEEDS:
                f = M.io_utils.RES / f"run_unreached_targets__calibration_schedule_{name}" / f"{A}_seed{s}_sa_free.csv"
                ents = json.loads((_REPO / POP).read_text())["seeds"].get(str(s), [])
                if not ents:
                    continue
                if not f.exists():
                    sys.exit(f"calibration incomplete: {f}")
                d = pd.read_csv(f); d = d[d.band == "u0.4"]
                tab += [dict(schedule=name, arm=A, seed=s, target=int(t), sat=int(x), tot=float(o)) for t, x, o in zip(d.target, d.sat, d.oracle_total_to_hit)]
    df = pd.DataFrame(tab)
    summ = df.groupby("schedule").apply(lambda g: pd.Series(dict(hits=int(g.sat.sum()), n=len(g),
                                                                  med_evals_hit=float(g[g.sat == 1].tot.median()) if g.sat.sum() else np.inf))).reset_index()
    summ["order"] = summ.schedule.map({k: i for i, k in enumerate(SCHEDULES)})
    best = summ.sort_values(["hits", "med_evals_hit", "order"], ascending=[False, True, True]).iloc[0]
    t0, t1, R = SCHEDULES[best.schedule]
    out = dict(schedule=best.schedule, sa_tau0=t0, sa_tau1=t1, sa_restarts=R, table=summ.drop(columns="order").to_dict("records"),
               rule="experiments/chain_schedule.py")
    (M.io_utils.RES / "run_unreached_targets__calibration_sel.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
    (M.io_utils.RES / "run_unreached_targets__calibration_sel.DONE").write_text("ok\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.add_argument("--select", action="store_true"); a = ap.parse_args()
    if a.build:
        build()
    if a.select:
        select()

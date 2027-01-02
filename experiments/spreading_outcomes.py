"""Conditional modularity shifts: SIR and SIS calibration and threshold choice on the real network, and spreading outcomes of the edited graphs."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "stv"), str(_REPO / "experiments")]
import numpy as np, pandas as pd, networkx as nx

import dynamics as DY, real_networks as REAL, graph_env as base, io_utils

RES = io_utils.RES
OUT_DIR = RES / "modularity_shift"
NETS = ["polbooks", "football", "game_thrones", "fresh_webs__Martins", "webkb__webkb_texas_link1"]
CELLS = ["m10", "m05", "p00", "p05", "p10"]; DQ = {"m10": -0.10, "m05": -0.05, "p00": 0.0, "p05": 0.05, "p10": 0.10}
ARMS = {"H": "full5", "Q": "q1"}
ARM_NAME = {"H": "held", "Q": "modularity_only"}
KINDS = ("main", "randomized_start", "hill_climber")
MS_NETS = ("polbooks", "football"); MS_K = {"polbooks": 4410, "football": 6130}
PHI_GRID = (0.18, 0.25, 0.30, 0.35, 0.40, 0.50)
SIR_TARGETS = (0.10, 0.30, 0.60)
RUNS54 = dict(sir=500, cc=200, phi_real=2000)
SIR_REAL_RUNS = 5000
SIS_TARGET = 0.30
SIS_STREAM = "r7_sis"                     # label of the SIS random streams (fixed: the released values depend on it)
X = None


def oracle():
    global X
    if X is None:
        import run_experiment as X_
        X_.set_oracle_lam("exact"); X_.set_oracle_apl("igraph"); X_.set_metrics("full5"); X = X_
    return X


def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def real_graph(net):
    t = REAL.real_target(net)
    return t, int(t["_n"]), [(min(u, v), max(u, v)) for u, v in t["_graph_edges"]]


def nx_of(n, edges):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((int(u), int(v)) for u, v in edges); return G


def five(G, t):
    oracle(); m = base.compute_metrics(G, base.KEYS); m = {k: float(m[k]) for k in base.KEYS}
    r = {k: (m[k] - t[k]) / base.TOL[k] for k in base.KEYS}
    return dict(**{f"m_{k}": v for k, v in m.items()}, W=max(abs(x) for x in r.values()),
                W_local2=max(abs(r["clustering"]), abs(r["assortativity"])),
                W_global3=max(abs(r["avg_path_length"]), abs(r["modularity"]), abs(r["spectral_gap"])))


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp"); tmp.write_text(text); os.replace(tmp, path)


def tag_of(net, arm, cell, kind="main"):
    if kind == "hill_climber":
        return f"modularity_shift__{net}_hill_climber_dQ{DQ[cell]:+.2f}"
    return f"modularity_shift__{net}_{'randomized_start_' if kind == 'randomized_start' else ''}{ARM_NAME[arm]}_dQ{DQ[cell]:+.2f}"


def run_dir(net, arm, cell, kind="main"):
    return RES / f"run_{tag_of(net, arm, cell, kind)}"


def _npz(d, seed, pol="beam_sketch", arm="S_tswap"):
    with np.load(d / "graphs" / f"{arm}_seed{seed}_{pol}_t0.npz") as z:
        return {k: z[k] for k in z.files}


def run_record(net, arm, cell, seed, kind="main"):
    d = run_dir(net, arm, cell, kind)
    an, pol = ("S_swap", "hill_free") if kind == "hill_climber" else ("S_tswap", "beam_sketch")
    f = d / f"{an}_seed{seed}_{pol}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f); r = df[df.band == "u0.4"].iloc[0]
    z = _npz(d, seed, pol, an); hit = z["hit"]
    rec = dict(reached=int(len(hit) > 0), t_wall=float(r.t_wall), start_hash=str(r.start_hash), oracle=int(r.oracle_calls))
    if kind == "hill_climber":
        rec.update(stop=str(r.get("sa_stop", "")), depth=float(r.t_hit) if len(hit) else np.nan)
        rec.update(graph="hit" if len(hit) else "final", edges=hit if len(hit) else z["final"])
    else:
        rec.update(stop=str(r.stop_reason), depth=float(r.get("beam_depth_hit", np.nan)) if len(hit) else np.nan)
        rec.update(graph="hit" if len(hit) else "best", edges=hit if len(hit) else z.get("best", np.zeros((0, 2), np.int32)))
    if rec["reached"]:
        rec["stop"] = "hit"
    return rec


OTHER = [k for k in base.KEYS if k != "modularity"]


def drift(five_, t):
    dl = {k: (five_[f"m_{k}"] - t[k]) / base.TOL[k] for k in OTHER}
    return dict(D4=max(abs(v) for v in dl.values()), **{f"delta_{k}": v for k, v in dl.items()})


def cmd_calibrate(net):
    t, n, e0 = real_graph(net); G = nx_of(n, e0); csr = DY.csr_of(G); dd = OUT_DIR / net; dd.mkdir(parents=True, exist_ok=True)
    p = {}
    for tg in SIR_TARGETS:
        r = DY.calibrate_p(csr, tg, rng_seed=seed_of("calib", net, tg), runs=SIR_REAL_RUNS)
        p[f"{tg:.2f}"] = r["p"]; p[f"{tg:.2f}_info"] = r
    cal = dict(net=net, p={k: v for k, v in p.items() if not k.endswith("_info")}, p_info={k: v for k, v in p.items() if k.endswith("_info")})
    atomic_write(dd / "calib.json", json.dumps(cal, indent=1, default=float))
    print(f"[calibrate] {net}: p {cal['p']}", flush=True)


def phi_star(adopt):
    ok = [(abs(a - 0.5), float(p)) for p, a in adopt.items() if 0.2 <= a <= 0.8]
    return min(ok)[1] if ok else None


def cmd_threshold(net):
    t, n, e0 = real_graph(net); G = nx_of(n, e0); csr = DY.csr_of(G); dd = OUT_DIR / net; dd.mkdir(parents=True, exist_ok=True)
    adopt = {f"{phi:.2f}": DY.threshold_summary(csr, phi, "ego", RUNS54["phi_real"], np.random.default_rng(seed_of("phi", net, phi)))["adopt"]
             for phi in PHI_GRID}
    ps = phi_star(adopt); deg = np.diff(csr[0])
    out = dict(net=net, grid=list(PHI_GRID), draws=RUNS54["phi_real"], real_adopt_ego=adopt, phi_star=ps, excluded=ps is None,
               ego_seed_frac=float((1 + deg).mean() / n), real_hash=oracle().graph_hash(G))
    atomic_write(dd / "phi.json", json.dumps(out, indent=1, default=float))
    print(f"[threshold] {net}: phi* = {ps} (adoption {adopt})", flush=True)


def outcomes54(G, t, cal, runs, ghash, phis=PHI_GRID):
    csr = DY.csr_of(G); out = dict(five(G, t))
    for tg in SIR_TARGETS:
        s = DY.sir_summary(csr, cal["p"][f"{tg:.2f}"], runs["sir"], np.random.default_rng(seed_of("sir", ghash, tg)))
        out.update({f"{k}_{tg:.2f}": v for k, v in s.items()})
    for phi in phis:
        for sdg in ("ego", "uniform"):
            s = DY.threshold_summary(csr, phi, sdg, runs["cc"], np.random.default_rng(seed_of("cc", ghash, phi, sdg)))
            out.update({f"cc_{sdg}_{k}_{phi:.2f}": v for k, v in s.items()})
    out.update(graph_hash=ghash)
    return out


def randomized_start_graph(net, seed):
    X_ = oracle(); t, n, e0 = real_graph(net)
    env = X_.NoisedEnv(X_.spec_of(t), t["_graph_edges"], t["_n"], MS_K[net])
    return env._start(7000 + seed)


def cmd_outcomes(net, seed, kind="main"):
    runs = dict(sir=RUNS54["sir"], cc=RUNS54["cc"])
    t, n, e0 = real_graph(net); dd = OUT_DIR / net; dd.mkdir(parents=True, exist_ok=True)
    cal = json.loads((dd / "calib.json").read_text())
    if kind == "randomized_start" and net not in MS_NETS:
        raise SystemExit(f"--kind randomized_start: {net} has no randomized-start runs (only {', '.join(MS_NETS)})")
    items = []
    for arm in (["Q"] if kind == "hill_climber" else list(ARMS)):
        for c in CELLS:
            if kind == "hill_climber" and c == "p00":
                continue
            r = run_record(net, arm, c, seed, kind)
            if r is None or not len(r["edges"]):
                continue
            items.append((ARM_NAME[arm], DQ[c], r))
    if kind == "randomized_start" and items:
        G = randomized_start_graph(net, seed); gh = oracle().graph_hash(G)
        bad = [(a_, c_, r_["start_hash"]) for a_, c_, r_ in items if r_["start_hash"] != gh]
        assert not bad, f"rebuilt randomized start {gh} differs from the editing runs' start_hash: {bad}"
        items.append(("start", np.nan, dict(reached=0, stop="", depth=0, oracle=0, t_wall=0.0, start_hash=gh, graph="start",
                                             edges=np.asarray(sorted(G.edges()), np.int32))))
    rows = []
    for arm_, dq_, r in items:
        G = nx_of(n, r["edges"].tolist()); gh = oracle().graph_hash(G)
        o = outcomes54(G, t, cal, runs, gh)
        rows.append(dict(net=net, seed=seed, arm=arm_, dq=dq_, graph=r["graph"], reached=r["reached"], stop=r["stop"],
                         depth=r["depth"], oracle=r["oracle"], t_wall_edit=r["t_wall"], start_hash=r["start_hash"],
                         **drift({k: o[k] for k in o if k.startswith("m_")}, t), **{k: v for k, v in o.items() if not isinstance(v, dict)}))
    name = f"seed{seed}.csv" if kind == "main" else f"{kind}_seed{seed}.csv"
    tmp = dd / f".{name}.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, dd / name)
    print(f"[outcomes] {net} seed {seed} ({kind}): {len(rows)} graphs", flush=True)


def cmd_calibrate_sis(net):
    t, n, e0 = real_graph(net); csr = DY.csr_of(nx_of(n, e0)); dd = OUT_DIR / net; dd.mkdir(parents=True, exist_ok=True)
    cal = DY.calibrate_beta(csr, SIS_TARGET, seed_of(SIS_STREAM + "_calib", net))
    if not cal["converged"]:
        raise SystemExit(f"[calibrate_sis] {net}: no beta within tolerance ({cal})")
    cal.update(net=net, real_prev=DY.sis_summary(csr, cal["beta"], np.random.default_rng(seed_of(SIS_STREAM, net, "real")))["sis_prev"])
    atomic_write(dd / "sis_calib.json", json.dumps(cal, indent=1, default=float))
    print(f"[calibrate_sis] {net}: beta {cal['beta']} (prevalence {cal['prev']:.4f}, check {cal['real_prev']:.4f})", flush=True)


def cmd_sis(net, seed):
    t, n, e0 = real_graph(net); dd = OUT_DIR / net
    beta = json.loads((dd / "sis_calib.json").read_text())["beta"]
    rows = []
    for arm in ARMS:
        for c in CELLS:
            r = run_record(net, arm, c, seed)
            if r is None or not len(r["edges"]):
                continue
            G = nx_of(n, r["edges"].tolist()); gh = oracle().graph_hash(G)
            s = DY.sis_summary(DY.csr_of(G), beta, np.random.default_rng(seed_of(SIS_STREAM, net, gh)))
            rows.append(dict(net=net, seed=seed, arm=ARM_NAME[arm], dq=DQ[c], graph=r["graph"], reached=r["reached"], graph_hash=gh, **s))
    atomic_write(dd / f"sis_seed{seed}.csv", pd.DataFrame(rows).to_csv(index=False))
    print(f"[sis] {net} seed {seed}: {len(rows)} graphs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "threshold", "outcomes", "calibrate_sis", "sis"])
    ap.add_argument("--net", required=True, choices=NETS); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kind", default="main", choices=KINDS)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        cmd_calibrate(a.net)
    elif a.cmd == "threshold":
        cmd_threshold(a.net)
    elif a.cmd == "calibrate_sis":
        cmd_calibrate_sis(a.net)
    elif a.cmd == "sis":
        cmd_sis(a.net, a.seed)
    else:
        cmd_outcomes(a.net, a.seed, a.kind)


if __name__ == "__main__":
    main()

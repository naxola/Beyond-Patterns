"""python3 -m polygons.run_eval_federated  ->  polygons/results/eval_federado.json + tablas

Evalúa todas las condiciones del experimento federado sobre los mismos problemas.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import torch
from .model_pointer import PointerModel
from .evaluate import load, run_model
from .generate import LEVELS
from .metrics import is_valid_polygon

SIZES = [4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32]
CONVEX = ("regular", "irregular", "estrecho")
CONDS = {"central": ("model", 5), "fed_e1": ("fed_e1", 5), "fed_e5": ("fed_e5", 3), "nodo7": ("nodo7", 3), "nodo4": ("nodo4", 3)}
R = "polygons/results"
OUT = f"{R}/eval_federado.json"


def ccw(points, tour):
    P = points[tour].astype(float); Q = np.roll(P, -1, 0)
    return (P[:, 0] * Q[:, 1] - Q[:, 0] * P[:, 1]).sum() > 0


def evaluate(job):
    cond, seed, count = job
    torch.set_num_threads(1)
    m = PointerModel(); m.load_state_dict(torch.load(f"{R}/{CONDS[cond][0]}_s{seed}.pt"))
    res = {}
    for n in SIZES:
        d = {k: v[:count] for k, v in load(f"control_n{n}" if n in (4, 7) else f"test_n{n}").items()}
        tours = run_model(m, d)
        valid = np.array([is_valid_polygon(p, t) for p, t in zip(d["points"], tours)])
        anti = np.array([v and ccw(p, t) for v, p, t in zip(valid, d["points"], tours)])
        res[n] = {"valid": valid.mean(), "antihorario": anti.mean()}
        for i, lv in enumerate(LEVELS):
            if (d["level"] == i).any():
                res[n][lv] = valid[d["level"] == i].mean()
    return cond, seed, res


def main(count=1500):
    jobs = [(c, s, count) for c, (_, k) in CONDS.items() for s in range(k) if os.path.exists(f"{R}/{CONDS[c][0]}_s{s}.pt")]
    out = {}
    with Pool(4) as pool:
        for c, s, r in pool.imap_unordered(evaluate, jobs):
            out.setdefault(c, {})[str(s)] = {str(n): v for n, v in r.items()}
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    return out


def tables(out):
    for key in ("valid", "antihorario"):
        print(f"\n{key}: media [mín–máx] entre semillas, %")
        for c in CONDS:
            if c in out:
                v = {n: [100 * r[str(n)][key] for r in out[c].values()] for n in SIZES}
                print(f"{c:8s} ({len(out[c])}) " + " ".join(f"N{n}: {np.mean(x):.1f}[{min(x):.1f}-{max(x):.1f}]" for n, x in v.items()))
    print("\nCriterios, N=10 y 12 por nivel convexo:")
    for c in CONDS:
        if c not in out: continue
        ok = sum(all(r[n][lv] >= 0.9 for n in ("10", "12") for lv in CONVEX) for r in out[c].values())
        print(f"  {c}: criterio 1 en {ok}/{len(out[c])} semillas")
        if c != "central" and "central" in out:
            m = lambda o, n, lv: 100 * np.mean([r[n][lv] for r in o.values()])
            print("    diferencia con central (puntos): " + ", ".join(
                f"N{n} {lv} {m(out[c], n, lv) - m(out['central'], n, lv):+.2f}" for n in ("10", "12", "16") for lv in CONVEX))


if __name__ == "__main__":
    tables(json.load(open(OUT)) if "--tablas" in sys.argv else main())

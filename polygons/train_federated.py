"""Entrenamiento federado (FedAvg) del modelo de puntero.

Cada nodo tiene un solo dataset (por defecto 4 puntos | 7 puntos) y solo comparte pesos.
En cada ronda: el servidor envía el modelo global, cada nodo entrena `local-epochs` épocas con
sus datos y un optimizador nuevo, y el servidor promedia los pesos según el nº de ejemplos.
Con un solo nodo (--clients 4) equivale a entrenar ese nodo aislado.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
from .model_pointer import PointerModel, tour_loss
from .evaluate import load, run_model, score

NAMES = {4: "dataset1_n4", 7: "dataset2_n7"}


def fedavg(states, weights):
    """Media ponderada de los pesos de los nodos."""
    w = np.asarray(weights, float) / np.sum(weights)
    return {k: sum(float(wi) * s[k] for wi, s in zip(w, states)) for k in states[0]}


def lr_at(step, total, base, warmup=200):
    return base * min(1, step / warmup) * 0.5 * (1 + math.cos(math.pi * step / total))


def local_train(global_state, data, epochs, step0, total, a, rng):
    """Entrena una copia del modelo global con los datos del nodo; devuelve (pesos, pérdida media)."""
    model = PointerModel(); model.load_state_dict(global_state); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    pts, tours = data
    N, step, tot = len(pts), step0, 0.0
    spe = N // a.batch
    n = torch.full((a.batch,), pts.shape[1])
    for _ in range(epochs):
        perm = torch.as_tensor(rng.permutation(N))
        for b in range(spe):
            i = perm[b * a.batch:(b + 1) * a.batch]
            for g in opt.param_groups: g["lr"] = lr_at(step, total, a.lr)
            loss = tour_loss(model.teacher_logits(pts[i], n, tours[i]), tours[i], n)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); step += 1
    return copy.deepcopy(model.state_dict()), tot / (epochs * spe)


def drift(state, ref):
    return math.sqrt(sum(((state[k] - ref[k]) ** 2).sum().item() for k in ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", default="4|7", help="tamaño de cada nodo, separados por |")
    ap.add_argument("--epochs", type=int, default=30, help="épocas locales en total por nodo")
    ap.add_argument("--local-epochs", type=int, default=1, help="épocas locales por ronda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="polygons/results/fed_e1_s0.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    sizes = [int(s) for s in a.clients.split("|")]
    rngs = [np.random.default_rng([a.seed, s]) for s in sizes]
    clients = []
    for s in sizes:
        d = load(NAMES[s])
        clients.append((torch.as_tensor(d["points"]), torch.as_tensor(d["tour"].astype(np.int64))))
    probes = {n: {k: v[:300] for k, v in load(f).items()}      # solo diagnóstico, no se elige nada con esto
              for n, f in ((4, "control_n4"), (7, "control_n7"), (10, "test_n10"))}

    def probe(state):
        m = PointerModel(); m.load_state_dict(state)
        return {n: float(score(d["points"], run_model(m, d), d["tour"], d["level"])[0]["valid"]) for n, d in probes.items()}

    glob = copy.deepcopy(PointerModel().state_dict())
    rounds = a.epochs // a.local_epochs
    spe = len(clients[0][0]) // a.batch
    total = rounds * a.local_epochs * spe
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    log = []
    for r in range(rounds):
        t0 = time.time()
        res = [local_train(glob, c, a.local_epochs, r * a.local_epochs * spe, total, a, g) for c, g in zip(clients, rngs)]
        new = fedavg([s for s, _ in res], [len(c[0]) for c in clients])
        log.append({"ronda": r + 1, "global": probe(new),
                    "nodos": {s: {"perdida": l, "deriva": drift(st, glob), "validos": probe(st)}
                              for s, (st, l) in zip(sizes, res)}})
        glob = new
        fmt = lambda v: "/".join(f"{x:.0%}" for x in v.values())
        print(f"ronda {r+1:2d} | global (N=4/7/10) {fmt(log[-1]['global'])} | "
              + " | ".join(f"nodo {s}: pérdida {v['perdida']:.4f} válidos {fmt(v['validos'])}" for s, v in log[-1]["nodos"].items())
              + f" ({time.time()-t0:.0f}s)", flush=True)
        json.dump({"config": vars(a), "rondas": log}, open(a.out.replace(".pt", ".json"), "w"), indent=1)
    torch.save(glob, a.out)


if __name__ == "__main__":
    main()

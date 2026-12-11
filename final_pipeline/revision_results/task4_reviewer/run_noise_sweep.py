"""
Task 4 Part C — Noisy-simulator trainability / barren-plateau sweep.

Small-scale version of the Phase 6 circuit sweep. For each circuit
configuration we estimate the variance of a parameter-shift gradient
component across many random initialisations — the standard
barren-plateau diagnostic: as the variance collapses toward 0 the circuit
becomes untrainable.

Two devices, identical circuits:
  noiseless : default.qubit
  noisy     : default.mixed + depolarizing channel after every gate
              (a simple NISQ-like model, p=0.01)

Cost = <Z_0> after AngleEmbedding(Y) + StronglyEntanglingLayers.
Sweeps (mirroring Phase 6):
  depth sweep  at fixed 4 qubits: depth in {1,2,3,5,7}
  qubit sweep  at fixed depth 3 : qubits in {2,4,6}
3 seeds; each seed samples N random (input, weights) draws.

Output: noise_sweep.csv, noise_sweep.png, and prints a noiseless-vs-noisy
table with attention to the 4-qubit / depth-3 point.
"""
import os, sys, json
import numpy as np
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = 60          # random inits per (config, seed)
SEEDS = [13, 21, 42]
DEPOL_P = 0.01

DEPTH_SWEEP = [(4, d) for d in (1, 2, 3, 5, 7)]
QUBIT_SWEEP = [(q, 3) for q in (2, 4, 6)]


def make_qnode(n_qubits, depth, noisy):
    if noisy:
        dev = qml.device("default.mixed", wires=n_qubits)
    else:
        dev = qml.device("default.qubit", wires=n_qubits)

    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        if noisy:
            for w in range(n_qubits):
                qml.DepolarizingChannel(DEPOL_P, wires=w)
        return qml.expval(qml.PauliZ(0))

    # parameter-shift to match the paper's stated gradient method
    return qml.QNode(circuit, dev, interface="autograd", diff_method="parameter-shift")


def grad_variance(n_qubits, depth, noisy, seed):
    """Var over N random inits of d<Z0>/d(first weight)."""
    rng = np.random.default_rng(seed)
    qnode = make_qnode(n_qubits, depth, noisy)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=depth, n_wires=n_qubits)
    grads = []
    gfn = qml.grad(qnode, argnum=1)
    for _ in range(N_SAMPLES):
        inputs = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=n_qubits),
                                 requires_grad=False)
        weights = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=shape),
                                  requires_grad=True)
        g = gfn(inputs, weights)
        grads.append(float(g[0, 0, 0]))   # one fixed component
    return float(np.var(grads))


def run():
    rows = []
    configs = [("depth_sweep", c) for c in DEPTH_SWEEP] + \
              [("qubit_sweep", c) for c in QUBIT_SWEEP]
    for sweep_name, (nq, dep) in configs:
        for noisy in (False, True):
            vars_per_seed = []
            for s in SEEDS:
                v = grad_variance(nq, dep, noisy, s)
                vars_per_seed.append(v)
            arr = np.array(vars_per_seed)
            rows.append({
                "sweep": sweep_name, "n_qubits": nq, "depth": dep,
                "noise": "noisy" if noisy else "noiseless",
                "grad_var_mean": float(arr.mean()),
                "grad_var_std": float(arr.std(ddof=1)),
                "per_seed": vars_per_seed,
            })
            print(f"  {sweep_name:11s} q={nq} d={dep} "
                  f"{'noisy' if noisy else 'noiseless':9s}  "
                  f"Var={arr.mean():.3e} +/- {arr.std(ddof=1):.1e}")

    # CSV
    csv_path = os.path.join(OUT_DIR, "noise_sweep.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("sweep,n_qubits,depth,noise,grad_var_mean,grad_var_std\n")
        for r in rows:
            f.write(f"{r['sweep']},{r['n_qubits']},{r['depth']},{r['noise']},"
                    f"{r['grad_var_mean']:.6e},{r['grad_var_std']:.6e}\n")
    with open(os.path.join(OUT_DIR, "noise_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    # Plot: depth sweep (4 qubits) and qubit sweep (depth 3)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sweep, xkey, xlabel, title in [
        (axes[0], "depth_sweep", "depth", "circuit depth", "4 qubits, depth sweep"),
        (axes[1], "qubit_sweep", "n_qubits", "n qubits", "depth 3, qubit sweep")]:
        for noise in ("noiseless", "noisy"):
            sub = [r for r in rows if r["sweep"] == sweep and r["noise"] == noise]
            sub = sorted(sub, key=lambda r: r[xkey])
            xs = [r[xkey] for r in sub]
            ys = [r["grad_var_mean"] for r in sub]
            es = [r["grad_var_std"] for r in sub]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=noise)
        ax.set_yscale("log"); ax.set_xlabel(xlabel)
        ax.set_ylabel("Var[∂⟨Z₀⟩/∂θ]"); ax.set_title(title); ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Part C — barren-plateau gradient variance: noiseless vs noisy")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "noise_sweep.png"), dpi=140)
    plt.close(fig)
    print(f"\nSaved -> {csv_path}, noise_sweep.png, noise_sweep.json")
    return rows


if __name__ == "__main__":
    run()

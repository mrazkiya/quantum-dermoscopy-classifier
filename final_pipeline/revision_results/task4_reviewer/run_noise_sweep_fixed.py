"""
Task 4 Part C (FIXED metric) — barren-plateau gradient-variance sweep.

Identical circuits / devices / sweeps to run_noise_sweep.py, but the
trainability metric is changed from the variance of a SINGLE, structurally
degenerate parameter (g[0,0,0] = first Rz on the measured qubit 0, which is
an exact zero at depth 1 by symmetry) to:

    metric (c): mean over ALL parameters of the per-parameter gradient
                variance across random initialisations.

This removes the spurious depth-1 collapse while preserving the real
finding: the plateau is driven by QUBIT COUNT (exponential decay), and a
depolarizing channel (p=0.01) does not shift it (noisy ~= noiseless).

Writes NEW files only (does not touch the originals):
  noise_sweep_fixed.csv / .json / .png
"""
import os, json
import numpy as np
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = 60
SEEDS = [13, 21, 42]
DEPOL_P = 0.01
DEPTH_SWEEP = [(4, d) for d in (1, 2, 3, 5, 7)]
QUBIT_SWEEP = [(q, 3) for q in (2, 4, 6)]


def make_qnode(n_qubits, depth, noisy):
    dev = qml.device("default.mixed" if noisy else "default.qubit", wires=n_qubits)

    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        if noisy:
            for w in range(n_qubits):
                qml.DepolarizingChannel(DEPOL_P, wires=w)
        return qml.expval(qml.PauliZ(0))

    return qml.QNode(circuit, dev, interface="autograd", diff_method="parameter-shift")


def grad_variance_all(n_qubits, depth, noisy, seed):
    """Metric (c): mean over all params of Var-across-inits of each component."""
    rng = np.random.default_rng(seed)
    qnode = make_qnode(n_qubits, depth, noisy)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=depth, n_wires=n_qubits)
    gfn = qml.grad(qnode, argnum=1)
    grads = []
    for _ in range(N_SAMPLES):
        inputs = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=n_qubits),
                                 requires_grad=False)
        weights = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=shape),
                                  requires_grad=True)
        grads.append(np.asarray(gfn(inputs, weights), dtype=float).ravel())
    grads = np.array(grads)                      # (N, n_params)
    return float(np.var(grads, axis=0).mean())   # mean per-param variance


def run():
    rows = []
    configs = [("depth_sweep", c) for c in DEPTH_SWEEP] + \
              [("qubit_sweep", c) for c in QUBIT_SWEEP]
    for sweep_name, (nq, dep) in configs:
        for noisy in (False, True):
            vps = [grad_variance_all(nq, dep, noisy, s) for s in SEEDS]
            arr = np.array(vps)
            rows.append({
                "sweep": sweep_name, "n_qubits": nq, "depth": dep,
                "noise": "noisy" if noisy else "noiseless",
                "metric": "mean_all_param_grad_var",
                "grad_var_mean": float(arr.mean()),
                "grad_var_std": float(arr.std(ddof=1)),
                "per_seed": vps,
            })
            print(f"  {sweep_name:11s} q={nq} d={dep} "
                  f"{'noisy' if noisy else 'noiseless':9s}  "
                  f"Var(c)={arr.mean():.3e} +/- {arr.std(ddof=1):.1e}")

    csv_path = os.path.join(OUT_DIR, "noise_sweep_fixed.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("sweep,n_qubits,depth,noise,metric,grad_var_mean,grad_var_std\n")
        for r in rows:
            f.write(f"{r['sweep']},{r['n_qubits']},{r['depth']},{r['noise']},"
                    f"{r['metric']},{r['grad_var_mean']:.6e},{r['grad_var_std']:.6e}\n")
    with open(os.path.join(OUT_DIR, "noise_sweep_fixed.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sweep, xkey, xlabel, title in [
        (axes[0], "depth_sweep", "depth", "circuit depth", "4 qubits, depth sweep"),
        (axes[1], "qubit_sweep", "n_qubits", "n qubits", "depth 3, qubit sweep")]:
        for noise in ("noiseless", "noisy"):
            sub = sorted([r for r in rows if r["sweep"] == sweep and r["noise"] == noise],
                         key=lambda r: r[xkey])
            xs = [r[xkey] for r in sub]
            ys = [r["grad_var_mean"] for r in sub]
            es = [r["grad_var_std"] for r in sub]
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=noise)
        ax.set_yscale("log"); ax.set_xlabel(xlabel)
        ax.set_ylabel(r"mean$_i$ Var$[\partial\langle Z_0\rangle/\partial\theta_i]$")
        ax.set_title(title); ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Part C — barren-plateau gradient variance (all-parameter metric): "
                 "noiseless vs noisy")
    plt.tight_layout()
    png_path = os.path.join(OUT_DIR, "noise_sweep_fixed.png")
    plt.savefig(png_path, dpi=140)
    plt.close(fig)
    print(f"\nSaved -> {csv_path}, noise_sweep_fixed.png, noise_sweep_fixed.json")
    return rows


if __name__ == "__main__":
    run()

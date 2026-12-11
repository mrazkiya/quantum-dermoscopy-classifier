"""
Diagnostic for Part C barren-plateau metric (noise_sweep.png).

Read-only on originals. Confirms whether the depth-1 ~1e-31 point is a
metric artifact caused by sampling the gradient variance of a SINGLE,
structurally-degenerate parameter (g[0,0,0] = first Rz on the measured
qubit 0), and compares three metrics on the depth sweep + the qubit sweep.

Mirrors the original setup exactly:
  embedding   : AngleEmbedding(Y)
  ansatz      : StronglyEntanglingLayers  shape (depth, n_qubits, 3)
  observable  : <Z_0>
  diff_method : parameter-shift, interface autograd (float64)
  n_inits     : 60   seeds [13,21,42]   depol p=0.01
"""
import numpy as np
import pennylane as qml

N_SAMPLES = 60
SEEDS = [13, 21, 42]
DEPOL_P = 0.01
DEPTH_SWEEP = [(4, d) for d in (1, 2, 3, 5, 7)]
QUBIT_SWEEP = [(q, 3) for q in (2, 4, 6)]
ORIG_INDEX = (0, 0, 0)          # the metric the original script samples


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


def sample_grads(n_qubits, depth, noisy, seed):
    """Return array of full gradient tensors, shape (N_SAMPLES, depth, n_qubits, 3)."""
    rng = np.random.default_rng(seed)
    qnode = make_qnode(n_qubits, depth, noisy)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=depth, n_wires=n_qubits)
    gfn = qml.grad(qnode, argnum=1)
    out = []
    for _ in range(N_SAMPLES):
        inputs = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=n_qubits),
                                 requires_grad=False)
        weights = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=shape),
                                  requires_grad=True)
        out.append(np.asarray(gfn(inputs, weights), dtype=float))
    return np.array(out)            # (N, depth, nq, 3)


# ---- metrics ----
def metric_single(grads, index):
    """(a)/(b) Var over inits of one parameter component."""
    flat = grads.reshape(grads.shape[0], -1)
    idx = np.ravel_multi_index(index, grads.shape[1:])
    return float(np.var(flat[:, idx]))


def metric_all_mean(grads):
    """(c) mean over ALL params of per-parameter Var across inits."""
    flat = grads.reshape(grads.shape[0], -1)
    return float(np.var(flat, axis=0).mean())


def pick_nondegenerate(n_qubits, depth, seed=42):
    """Choose a non-degenerate parameter index from a depth-1, 4q sample:
    largest mean |grad| component."""
    g = sample_grads(n_qubits, depth, False, seed)
    mabs = np.abs(g).mean(axis=0)            # (depth, nq, 3)
    idx = np.unravel_index(np.argmax(mabs), mabs.shape)
    return tuple(int(i) for i in idx)


# ================================================================
def step2():
    print("=" * 70)
    print("STEP 2 — full gradient vector, 4 qubits, depth 1, noiseless")
    print("=" * 70)
    rng = np.random.default_rng(7)
    qnode = make_qnode(4, 1, False)
    shape = qml.StronglyEntanglingLayers.shape(n_layers=1, n_wires=4)
    inputs = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=4), requires_grad=False)
    weights = qml.numpy.array(rng.uniform(-np.pi, np.pi, size=shape), requires_grad=True)
    g = np.asarray(qml.grad(qnode, argnum=1)(inputs, weights), dtype=float)
    rot_name = {0: "Rz(phi)", 1: "Ry(theta)", 2: "Rz(omega)"}
    print(f"  shape = {shape}  ({g.size} params)")
    zeros = []
    for L in range(g.shape[0]):
        for w in range(g.shape[1]):
            for r in range(g.shape[2]):
                val = g[L, w, r]
                flag = "  <-- |g|<1e-12 (structural zero)" if abs(val) < 1e-12 else ""
                if abs(val) < 1e-12:
                    zeros.append((L, w, r))
                star = " *** ORIG METRIC g[0,0,0]" if (L, w, r) == ORIG_INDEX else ""
                print(f"   [{L},{w},{r}] {rot_name[r]:9s} wire{w}: {val:+.6e}{flag}{star}")
    print(f"\n  structural zeros (|g|<1e-12): {zeros}")
    print(f"  original metric index {ORIG_INDEX} in zeros? "
          f"{ORIG_INDEX in zeros}")
    return zeros


def step3():
    print("\n" + "=" * 70)
    print("STEP 3 — DEPTH sweep (4 qubits), three metrics, noiseless")
    print("=" * 70)
    nd = pick_nondegenerate(4, 1)
    print(f"  non-degenerate param chosen for (b): {nd}\n")
    hdr = f"  {'depth':>5} | {'(a) g[0,0,0]':>14} | {'(b) nondegen':>14} | {'(c) all-mean':>14}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for nq, dep in DEPTH_SWEEP:
        a, b, c = [], [], []
        for s in SEEDS:
            g = sample_grads(nq, dep, False, s)
            a.append(metric_single(g, ORIG_INDEX))
            b.append(metric_single(g, nd))
            c.append(metric_all_mean(g))
        print(f"  {dep:>5} | {np.mean(a):>14.3e} | {np.mean(b):>14.3e} | {np.mean(c):>14.3e}")
    print("\n  -> (b) and (c) should be ~1e-2 at depth 1 (no collapse); (a) ~1e-31.")


def step4():
    print("\n" + "=" * 70)
    print("STEP 4 — QUBIT sweep (depth 3), metric (c), noiseless vs noisy")
    print("=" * 70)
    hdr = f"  {'nq':>3} | {'(c) noiseless':>14} | {'(c) noisy':>14} | ratio noisy/clean"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for nq, dep in QUBIT_SWEEP:
        cn, cy = [], []
        for s in SEEDS:
            cn.append(metric_all_mean(sample_grads(nq, dep, False, s)))
            cy.append(metric_all_mean(sample_grads(nq, dep, True, s)))
        mn, my = np.mean(cn), np.mean(cy)
        print(f"  {nq:>3} | {mn:>14.3e} | {my:>14.3e} | {my/mn:>10.3f}")
    print("\n  -> (c) should drop ~exponentially with qubit count; noisy ~= noiseless.")


if __name__ == "__main__":
    step2()
    step3()
    step4()

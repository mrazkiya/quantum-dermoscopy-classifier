"""
Master script — runs all phases in the correct execution order:
  Phase 3 (Fusion) → Phase 1 (Baselines) → Phase 2 (Ablation)
  → Phase 4 (CLAHE) → Phase 5 (Aug) → Phase 6 (Sweep)
  → Phase 7 (Grad-CAM) → Phase 8 (Q Analysis) → Phase 9 (Noise)

Run: python run_all.py [--phase N]  to run a specific phase only.
"""
import argparse, sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PHASES = {
    3: ("Phase 3: Feature Fusion", "training.train_fusion_variants", "run"),
    1: ("Phase 1: Classical Baselines", "training.train_classical_baseline", "run"),
    2: ("Phase 2: Ablation Study", "training.train_ablation", "run"),
    4: ("Phase 4: CLAHE Study", "training.train_clahe_study", "run"),
    5: ("Phase 5: Augmentation Study", "training.train_augmentation_study", "run"),
    6: ("Phase 6: Architecture Sweep", "training.train_sweep", "run"),
    7: ("Phase 7: Grad-CAM", "evaluation.gradcam", "run"),
    8: ("Phase 8: Quantum Analysis", "evaluation.quantum_analysis", "run"),
    9: ("Phase 9: Noise Test", "evaluation.noise_test", "run"),
}

ORDER = [3, 1, 2, 4, 5, 6, 7, 8, 9]

SUMMARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "results", "run_summary.json")


def run_phase(phase_num):
    name, module_path, fn_name = PHASES[phase_num]
    print(f"\n{'='*70}")
    print(f"  Starting {name}")
    print(f"{'='*70}\n")
    t0 = time.time()
    import importlib
    mod = importlib.import_module(module_path)
    fn  = getattr(mod, fn_name)
    result = fn()
    elapsed = time.time() - t0
    print(f"\n  Finished {name} in {elapsed/60:.1f} min")
    return result, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, default=None,
                        help="Run a single phase (3-9). Omit to run all.")
    parser.add_argument("--start", type=int, default=None,
                        help="Start from this phase number.")
    args = parser.parse_args()

    phases_to_run = ORDER if args.phase is None else [args.phase]
    if args.start:
        phases_to_run = [p for p in ORDER if p >= args.start]

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    all_elapsed = {}

    for phase_num in phases_to_run:
        if phase_num not in PHASES:
            print(f"[Skip] Phase {phase_num} not defined.")
            continue
        try:
            _, elapsed = run_phase(phase_num)
            all_elapsed[f"phase{phase_num}"] = elapsed
        except Exception as e:
            print(f"\n[ERROR] Phase {phase_num} failed: {e}")
            import traceback; traceback.print_exc()
            # Continue with next phase
            all_elapsed[f"phase{phase_num}_error"] = str(e)

    with open(SUMMARY_PATH, "w") as f:
        json.dump(all_elapsed, f, indent=2)

    total = sum(v for v in all_elapsed.values() if isinstance(v, float))
    print(f"\n{'='*70}")
    print(f"  All phases complete. Total time: {total/3600:.2f} hours")
    print(f"  Summary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

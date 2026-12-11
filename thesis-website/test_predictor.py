"""Quick test script to verify the predictor works before building UI."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image
from pathlib import Path

def test_with_random():
    """Test with a random RGB image (no real image needed)."""
    print("=" * 50)
    print("Testing SkinLesionPredictor")
    print("=" * 50)

    try:
        from core.predictor import SkinLesionPredictor
        print("[1/4] Loading predictor...")
        p = SkinLesionPredictor()
        print("  OK - Model loaded")

        print("[2/4] Creating test image (224x224 random)...")
        img_np = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img_np)

        print("[3/4] Running inference...")
        results = p.predict_with_narrative(img_pil, use_llm=False)

        print("[4/4] Results:")
        print(f"  Predicted:     {results['predicted_class_fullname']} ({results['predicted_class']})")
        print(f"  Confidence:    {results['confidence']*100:.1f}%")
        print(f"  Severity:      {results['severity']}")
        print(f"  GradCAM:       {results['gradcam_region']}")
        print(f"  Inference:     {results['inference_time_ms']:.0f}ms")
        print(f"  Device:        {results['device']}")
        print(f"  Narrative:     {results['narrative'][:80]}...")

        # Save GradCAM overlay
        out_dir = Path("demo/screenshots")
        out_dir.mkdir(parents=True, exist_ok=True)
        results["gradcam_overlay"].save(out_dir / "test_gradcam.png")
        print(f"\n  GradCAM saved to demo/screenshots/test_gradcam.png")
        print("\n[PASS] All tests passed!")

    except FileNotFoundError as e:
        print(f"\n[MODEL NOT FOUND] {e}")
        print("\nTo fix: Copy C0_no_clahe_best.pth to assets/model_weights/")
        print("  Download it from the repository's Releases page and place it in:")
        print("  thesis-website/assets/model_weights/C0_no_clahe_best.pth")
    except Exception as e:
        import traceback
        print(f"\n[FAIL] {type(e).__name__}: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    test_with_random()

"""Classify an okra leaf photo with a TFLite model and print advice.

Usage:  python -m disease.predict path/to/leaf.jpg [--model models/disease/lightweight_cnn.tflite]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "disease" / "lightweight_cnn.tflite"
CLASS_NAMES = ["healthy", "insect_damage", "yellow_vein_mosaic"]   # alphabetical, as in training

ADVICE = {
    "healthy": "Leaf looks healthy. Keep the normal irrigation and monitoring schedule.",
    "insect_damage": "Insect feeding damage (e.g. flea beetle). Inspect nearby plants, remove "
                     "badly damaged leaves and consider neem oil or an approved insecticide.",
    "yellow_vein_mosaic": "Yellow vein mosaic virus, spread by whiteflies. Remove and destroy "
                          "infected plants, control whiteflies (yellow sticky traps) and avoid "
                          "replanting okra in the same spot.",
}


def load_interpreter(model_path: Path):
    try:
        from tflite_runtime.interpreter import Interpreter      # Raspberry Pi
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


def class_names_for(model_path: Path) -> list[str]:
    metrics = ROOT / "results" / "disease" / f"{model_path.stem}_metrics.json"
    if metrics.exists():
        return json.loads(metrics.read_text())["class_names"]
    return CLASS_NAMES


def predict(image_path: Path, model_path: Path = DEFAULT_MODEL) -> tuple[str, float, dict]:
    interp = load_interpreter(model_path)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    h, w = inp["shape"][1:3]
    img = Image.open(image_path).convert("RGB").resize((w, h))
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)   # models rescale internally
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    probs = interp.get_tensor(out["index"])[0]
    names = class_names_for(model_path)
    best = int(np.argmax(probs))
    return names[best], float(probs[best]), dict(zip(names, map(float, probs)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()

    label, conf, probs = predict(args.image, args.model)
    print(f"Prediction: {label} ({conf:.1%})")
    for name, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<20} {p:.1%}")
    print("\nAdvice:", ADVICE.get(label, "No advice for this class."))


if __name__ == "__main__":
    main()

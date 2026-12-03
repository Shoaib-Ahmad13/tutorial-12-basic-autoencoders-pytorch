"""Train every autoencoder of Tutorial 12 (handout model + task: improved architectures).

Each model is saved to results/models/<name>.pt with its history in results/histories/<name>.json; models that
already exist are skipped (add --retrain to train everything again). Total ~1.5 h on a 2-core CPU.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --only handout      # train selected models
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ae12 import (ConvBottleneckAE, DeepConvAE, DenseAE, HandoutConvAE, MNISTClassifier, TrainConfig,  # noqa: E402
                  count_parameters, load_mnist, train_autoencoder)
from ae12.train import train_classifier  # noqa: E402
from ae12.utils import MODELS_DIR, RESULTS_DIR, ensure_dirs, save_json  # noqa: E402

# name: (description, model builder, epochs)
RUNS = {
    # Task: architectures compared at the SAME code size (32 numbers per image, 24.5x compression), 30 epochs each
    "dense_simple_32": ("Simple dense AE: 784 → 32 → 784", lambda: DenseAE((), 32), 30),
    "dense_deep_32": ("Deep dense AE: 784-512-256-128 → 32", lambda: DenseAE((512, 256, 128), 32), 30),
    "conv_bottleneck_32": ("Conv AE, dense bottleneck, transposed-conv decoder", lambda: ConvBottleneckAE(32), 30),
    "conv_deep_32": ("Deeper conv AE + batch norm, dense bottleneck", lambda: DeepConvAE(32), 30),
    # Code size sweep with the conv bottleneck model
    "conv_bottleneck_8": ("Conv bottleneck AE, code 8", lambda: ConvBottleneckAE(8), 30),
    "conv_bottleneck_16": ("Conv bottleneck AE, code 16", lambda: ConvBottleneckAE(16), 30),
    "conv_bottleneck_64": ("Conv bottleneck AE, code 64", lambda: ConvBottleneckAE(64), 30),
    # The handout model and settings (50 epochs, batch 128, shuffle) — no real bottleneck (7x7x64 = 3,136 numbers)
    "handout": ("Handout conv AE (7x7x64 feature map, no dense bottleneck)", HandoutConvAE, 50),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--only", nargs="*", help="names of the models to train")
    args = p.parse_args()
    ensure_dirs()
    (RESULTS_DIR / "histories").mkdir(exist_ok=True)
    data = load_mnist()

    clf_path = MODELS_DIR / "mnist_classifier.pt"
    if not clf_path.exists() or args.retrain:
        clf = MNISTClassifier()
        acc = train_classifier(clf, data.X_train, data.y_train, data.X_val, data.y_val)
        torch.save(clf.state_dict(), clf_path)
        print(f"helper classifier: validation accuracy {acc:.4f}")

    for name, (desc, build, epochs) in RUNS.items():
        if args.only and name not in args.only:
            continue
        w = MODELS_DIR / f"{name}.pt"
        if w.exists() and not args.retrain:
            print(f"[{name}] already trained — skipped")
            continue
        model = build()
        print(f"\n=== {name}: {desc} | {count_parameters(model):,} parameters | code size {model.code_size} | {epochs} epochs ===",
              flush=True)
        hist = train_autoencoder(model, data.X_train, data.X_val, TrainConfig(epochs=epochs))
        torch.save(model.state_dict(), w)
        save_json({"description": desc, "parameters": count_parameters(model), "code_size": model.code_size,
                   "epochs": epochs, **hist.to_dict()}, RESULTS_DIR / "histories" / f"{name}.json")


if __name__ == "__main__":
    main()

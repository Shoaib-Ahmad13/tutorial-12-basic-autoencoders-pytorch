"""Evaluate all trained autoencoders on the test set and make the figures and tables.

Metrics (reconstruction vs original): binary cross-entropy (the training loss), MSE, PSNR (dB), SSIM, and the accuracy of
a digit classifier (trained on clean digits) on the reconstructions. Also: reconstruction of non-digit images.

Usage:
    python scripts/evaluate_models.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from ae12 import MNISTClassifier, image_metrics, load_mnist, predict  # noqa: E402
from ae12.plotting import show_rows  # noqa: E402
from ae12.probes import probe_sets  # noqa: E402
from ae12.train import accuracy  # noqa: E402
from ae12.utils import FIGURES_DIR, MODELS_DIR, RESULTS_DIR, load_json, save_json  # noqa: E402
from train_models import RUNS  # noqa: E402

COMPARE = ["dense_simple_32", "dense_deep_32", "conv_bottleneck_32", "conv_deep_32"]
SHORT = {"dense_simple_32": "simple dense", "dense_deep_32": "deep dense", "conv_bottleneck_32": "conv + dense\nbottleneck",
         "conv_deep_32": "deep conv\n+ batch norm", "handout": "handout\n(3,136 code)"}


def load_model(name):
    model = RUNS[name][1]()
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", weights_only=True))
    return model.eval()


def main() -> None:
    data = load_mnist()
    clf = MNISTClassifier()
    clf.load_state_dict(torch.load(MODELS_DIR / "mnist_classifier.pt", weights_only=True))
    probes = probe_sets(data.X_test)
    bce = nn.BCELoss()

    res = {"classifier_accuracy_on_original_test_images": accuracy(clf, data.X_test, data.y_test), "models": {}}
    outputs = {}
    for name in RUNS:
        if not (MODELS_DIR / f"{name}.pt").exists():
            print(f"[{name}] not trained yet — skipped"); continue
        m = load_model(name)
        h = load_json(RESULTS_DIR / "histories" / f"{name}.json")
        out = predict(m, data.X_test)
        outputs[name] = out
        r = {"description": h["description"], "parameters": h["parameters"], "code_size": h["code_size"],
             "compression": 784 / h["code_size"], "epochs": h["epochs"], "test_bce": bce(out, data.X_test).item(),
             **image_metrics(out, data.X_test), "classifier_accuracy": accuracy(clf, out, data.y_test),
             "final_train_loss": h["loss"][-1], "final_val_loss": h["val_loss"][-1],
             "mean_epoch_time_s": float(np.mean(h["epoch_time"])), "probes_psnr": {}}
        for pname, X in probes.items():
            r["probes_psnr"][pname] = image_metrics(predict(m, X), X)["psnr"]
        res["models"][name] = r
        print(f"{name:<20} code {r['code_size']:>5} | params {r['parameters']:>9,} | BCE {r['test_bce']:.4f} | PSNR {r['psnr']:.2f} "
              f"| SSIM {r['ssim']:.3f} | clf {r['classifier_accuracy']:.4f} | probes {', '.join(f'{k} {v:.1f}' for k, v in r['probes_psnr'].items())}")
    save_json(res, RESULTS_DIR / "evaluation.json")

    M = res["models"]
    # Markdown table
    lines = ["| Model | Code size | Compression | Parameters | Epochs | Test BCE | PSNR (dB) | SSIM | Classifier on reconstructions | s / epoch |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ["handout", *COMPARE, "conv_bottleneck_8", "conv_bottleneck_16", "conv_bottleneck_64"]:
        if name in M:
            r = M[name]
            lines.append(f"| {r['description']} | {r['code_size']:,} | {r['compression']:.2f}x | {r['parameters']:,} | {r['epochs']} "
                         f"| {r['test_bce']:.4f} | {r['psnr']:.2f} | {r['ssim']:.3f} | {r['classifier_accuracy'] * 100:.1f} % | {r['mean_epoch_time_s']:.0f} |")
    (RESULTS_DIR / "results_table.md").write_text("\n".join(lines) + "\n")

    # Figures
    if "handout" in outputs:
        show_rows({"Original": data.X_test, "Reconstructed": outputs["handout"]}, 10,
                  "Handout autoencoder — original vs reconstructed test images", FIGURES_DIR / "handout_results.png")
    rows = {"original": data.X_test}
    rows.update({SHORT[n]: outputs[n] for n in COMPARE if n in outputs})
    show_rows(rows, 12, "Reconstructions with a 32-number code (24.5x compression)", FIGURES_DIR / "compare_32.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in ["handout", *COMPARE]:
        if name in M:
            h = load_json(RESULTS_DIR / "histories" / f"{name}.json")
            ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=SHORT[name].replace("\n", " "))
    ax.set(xlabel="Epoch", ylabel="Validation BCE", title="Validation loss during training", ylim=(0.06, 0.13))
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout(); fig.savefig(FIGURES_DIR / "val_losses.png", dpi=110)

    sweep = [n for n in ["conv_bottleneck_8", "conv_bottleneck_16", "conv_bottleneck_32", "conv_bottleneck_64"] if n in M]
    if sweep:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        cs = [M[n]["code_size"] for n in sweep]
        axes[0].plot(cs, [M[n]["psnr"] for n in sweep], "o-", label="conv bottleneck AE")
        axes[1].plot(cs, [M[n]["classifier_accuracy"] for n in sweep], "o-", label="conv bottleneck AE")
        if "handout" in M:
            axes[0].axhline(M["handout"]["psnr"], color="grey", ls="--", label="handout (code 3,136)")
            axes[1].axhline(M["handout"]["classifier_accuracy"], color="grey", ls="--", label="handout (code 3,136)")
        axes[1].axhline(res["classifier_accuracy_on_original_test_images"], color="green", ls=":", label="original images")
        for ax, yl in zip(axes, ["PSNR (dB)", "Classifier accuracy on reconstructions"]):
            ax.set_xscale("log", base=2); ax.set_xticks(cs, [str(c) for c in cs]); ax.set(xlabel="code size (numbers per image)", ylabel=yl)
            ax.grid(alpha=0.3); ax.legend()
        fig.suptitle("Effect of the code (latent) size", fontsize=13); fig.tight_layout()
        fig.savefig(FIGURES_DIR / "code_size.png", dpi=110)
        show_rows({"original": data.X_test, **{f"code {M[n]['code_size']}": outputs[n] for n in sweep}}, 10,
                  "Conv bottleneck autoencoder — reconstructions by code size", FIGURES_DIR / "code_size_examples.png")

    probe_models = [n for n in ["handout", "conv_deep_32"] if n in M]
    if probe_models:
        rows = {}
        for pname, X in probes.items():
            sel = X[[0, 1, 2, 3, 4, 5, 6, 7]] if pname != "shapes" else X[:8]
            rows[f"{pname}\n(input)"] = sel
            for n in probe_models:
                rows[f"→ {SHORT[n].split(chr(10))[0]}\n({pname})"] = predict(load_model(n), sel)
        show_rows(rows, 8, "Non-digit inputs: does the autoencoder copy them or turn them into digits?",
                  FIGURES_DIR / "probes.png")

    if "conv_deep_32" in outputs:
        err = ((outputs["conv_deep_32"] - data.X_test) ** 2).flatten(1).mean(1)
        worst = err.argsort(descending=True)[:10]
        show_rows({"original": data.X_test[worst], "deep conv": outputs["conv_deep_32"][worst]}, 10,
                  "Hardest test images for the deep conv autoencoder (largest error)", FIGURES_DIR / "worst_cases.png")
        res["worst_case_labels"] = data.y_test[worst].tolist()
        save_json(res, RESULTS_DIR / "evaluation.json")


if __name__ == "__main__":
    main()

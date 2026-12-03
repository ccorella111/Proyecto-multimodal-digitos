"""Evalúa en el conjunto de PRUEBA todos los modelos de visión entrenados y los compara.

Genera en results/vision/:
  - confusion_<arch>.png, report_<arch>.csv (precisión/recall/F1 por clase)
  - curves_<arch>.png (pérdida y exactitud por época)
  - comparison.csv / comparison.md (accuracy, F1 macro, latencia, parámetros)

La latencia se mide con lote de 1 imagen en el equipo donde se ejecuta
(debe ser el equipo de la demostración), tras 10 iteraciones de calentamiento.

Uso:
    python -m src.vision.evaluate_vision
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from torch.utils.data import DataLoader
from torchvision import datasets

from src.common import IMG_DIR, MODELS_DIR, RESULTS_DIR, get_device, load_json
from src.vision.models import build_model, count_params, eval_transform

OUT = RESULTS_DIR / "vision"


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def measure_latency(model, img_size, device, sample_path, n=100, warmup=10):
    tf = eval_transform(img_size)
    img = Image.open(sample_path).convert("RGB")
    model_ms, total_ms = [], []
    with torch.no_grad():
        for i in range(warmup + n):
            t0 = time.perf_counter()
            x = tf(img).unsqueeze(0).to(device)
            t1 = time.perf_counter()
            model(x).argmax(1).item()  # .item() sincroniza con la GPU
            t2 = time.perf_counter()
            if i >= warmup:
                model_ms.append((t2 - t1) * 1000)
                total_ms.append((t2 - t0) * 1000)
    return float(np.mean(model_ms)), float(np.std(model_ms)), float(np.mean(total_ms))


def plot_curves(arch):
    p = OUT / f"history_{arch}.json"
    if not p.exists():
        return
    h = pd.DataFrame(load_json(p)["history"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, a in (("loss", ax[0]), ("acc", ax[1])):
        a.plot(h.epoch, h[f"train_{k}"], "o-", label="entrenamiento")
        a.plot(h.epoch, h[f"val_{k}"], "s-", label="validación")
        a.set_xlabel("época"); a.set_ylabel("pérdida" if k == "loss" else "exactitud")
        ft = h[h.phase == "ajuste_fino"].epoch
        if len(ft):
            a.axvline(ft.min() - 0.5, color="gray", ls="--", lw=1)
        a.grid(alpha=.3); a.legend()
    fig.suptitle(f"{arch} (línea punteada: inicio del ajuste fino)")
    fig.tight_layout(); fig.savefig(OUT / f"curves_{arch}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--latency-device", default="cpu",
                    help="dispositivo para medir latencia (el de la demo)")
    ap.add_argument("--archs", nargs="+", default=None,
                    help="evaluar solo estos modelos (por defecto, todos los de models/)")
    args = ap.parse_args()
    device = get_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    ckpts = sorted(MODELS_DIR.glob("vision_*.pt"))
    if args.archs:
        ckpts = [p for p in ckpts if p.stem.removeprefix("vision_") in args.archs]
    if not ckpts:
        raise SystemExit("No hay modelos en models/. Ejecuta primero train_vision.")
    rows = []
    for path in ckpts:
        model, ck = load_checkpoint(path, device)
        arch, classes = ck["arch"], ck["classes"]
        test_ds = datasets.ImageFolder(IMG_DIR / "test", eval_transform(ck["img_size"]))
        assert test_ds.classes == classes
        dl = DataLoader(test_ds, 64, shuffle=False)
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                ps.append(model(x.to(device)).argmax(1).cpu()); ys.append(y)
        y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()

        acc = accuracy_score(y, p)
        f1m = f1_score(y, p, average="macro")
        rep = classification_report(y, p, target_names=classes, output_dict=True, digits=4)
        pd.DataFrame(rep).T.to_csv(OUT / f"report_{arch}.csv", float_format="%.4f")
        print(f"\n=== {arch} === accuracy={acc:.4f}  F1-macro={f1m:.4f}")
        print(classification_report(y, p, target_names=classes, digits=3))

        cm = confusion_matrix(y, p)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, colorbar=False,
                                                                cmap="Blues")
        ax.set_title(f"{arch} — prueba (acc={acc:.3f})")
        ax.set_xlabel("predicción"); ax.set_ylabel("real")
        fig.tight_layout(); fig.savefig(OUT / f"confusion_{arch}.png", dpi=150); plt.close(fig)

        # Errores para el análisis cualitativo
        errs = [(test_ds.samples[i][0], classes[y[i]], classes[p[i]])
                for i in np.nonzero(y != p)[0]]
        pd.DataFrame(errs, columns=["file", "real", "pred"]).to_csv(
            OUT / f"errors_{arch}.csv", index=False)

        lat_dev = torch.device(args.latency_device)
        model_lat, _ = load_checkpoint(path, lat_dev)
        m_ms, m_sd, t_ms = measure_latency(model_lat, ck["img_size"], lat_dev,
                                           test_ds.samples[0][0])
        plot_curves(arch)
        hist = OUT / f"history_{arch}.json"
        train_s = load_json(hist)["train_seconds"] if hist.exists() else float("nan")
        rows.append({"modelo": arch, "accuracy": acc, "f1_macro": f1m,
                     "precision_macro": rep["macro avg"]["precision"],
                     "recall_macro": rep["macro avg"]["recall"],
                     "val_acc": ck["val_acc"], "mejor_epoca": ck["epoch"],
                     "params_M": count_params(model) / 1e6,
                     "tamano_MB": path.stat().st_size / 2**20,
                     f"lat_modelo_ms_{args.latency_device}": m_ms,
                     "lat_modelo_std_ms": m_sd,
                     f"lat_total_ms_{args.latency_device}": t_ms,
                     "fps_max_teorico": 1000 / t_ms,
                     "tiempo_entrenamiento_s": train_s})
        print(f"Latencia ({args.latency_device}, lote 1): modelo {m_ms:.1f}±{m_sd:.1f} ms, "
              f"con preprocesamiento {t_ms:.1f} ms")

    df = pd.DataFrame(rows)
    prev = OUT / "comparison.csv"
    if args.archs and prev.exists():  # conserva las filas de los otros modelos ya evaluados
        old = pd.read_csv(prev)
        df = pd.concat([old[~old.modelo.isin(df.modelo)], df], ignore_index=True)
        df = df.sort_values("modelo").reset_index(drop=True)
    df.to_csv(OUT / "comparison.csv", index=False, float_format="%.4f")
    with open(OUT / "comparison.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False, floatfmt=".3f"))
    print("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nResultados en {OUT}")


if __name__ == "__main__":
    main()

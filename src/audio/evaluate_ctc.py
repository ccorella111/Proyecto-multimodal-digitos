"""Evalúa los modelos CTC en validación y produce el material para el análisis.

Genera en results/audio/:
  - curves_<nombre>.png  (pérdida CTC train/val y WER/CER por época)
  - predictions_<nombre>.csv (referencia, hipótesis, aciertos/errores)
  - examples_<nombre>.md (ejemplos de aciertos y fallos)
  - substitutions_<nombre>.csv (pares de palabras confundidas)
  - by_length_<nombre>.csv (WER según número de palabras)
  - comparison.csv / comparison.md (todos los modelos ctc*.pt)

Uso:
    python -m src.audio.evaluate_ctc
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import AUDIO_DIR, MODELS_DIR, RESULTS_DIR, load_json
from src.audio.model import CTCModel, LogMel
from src.audio.train_ctc import SpeechDS, collate, evaluate
from src.audio.text import greedy_decode

OUT = RESULTS_DIR / "audio"


def load_ctc(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CTCModel(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def plot_curves(name):
    p = OUT / f"history_{name}.json"
    if not p.exists():
        return
    h = pd.DataFrame(load_json(p)["history"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h.epoch, h.train_loss, "o-", ms=3, label="entrenamiento")
    ax[0].plot(h.epoch, h.val_loss, "s-", ms=3, label="validación")
    ax[0].set_ylabel("pérdida CTC")
    ax[1].plot(h.epoch, h.wer, "o-", ms=3, label="WER")
    ax[1].plot(h.epoch, h.cer, "s-", ms=3, label="CER")
    ax[1].set_ylabel("tasa de error (validación)"); ax[1].set_ylim(0, min(1.2, h.wer.max() * 1.1))
    for a in ax:
        a.set_xlabel("época"); a.grid(alpha=.3); a.legend()
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(OUT / f"curves_{name}.png", dpi=150); plt.close(fig)


def latency(model, feat, files, n=30):
    import soundfile as sf
    ms, dur = [], []
    with torch.no_grad():
        for i, f in enumerate(files[: n + 3]):
            w, sr = sf.read(f, dtype="float32")
            t0 = time.perf_counter()
            x = feat(torch.from_numpy(w)[None])
            lp, ol = model(x, torch.tensor([x.shape[-1]]))
            greedy_decode(lp[0].argmax(-1)[: ol[0]])
            if i >= 3:  # calentamiento
                ms.append((time.perf_counter() - t0) * 1000); dur.append(len(w) / sr)
    return float(np.mean(ms)), float(np.max(ms)), float(np.sum(ms) / 1000 / np.sum(dur))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-examples", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(AUDIO_DIR / "metadata.csv")
    va = meta[meta.split == "val"].reset_index(drop=True)
    vl = DataLoader(SpeechDS(va, False), 32, collate_fn=collate)
    feat = LogMel()
    rows = []
    for path in sorted(MODELS_DIR.glob("ctc*.pt")):
        name = path.stem
        model, ck = load_ctc(path)
        loss, wer, cer, refs, hyps = evaluate(model, feat, vl, torch.device("cpu"))
        df = va[["file", "text", "speaker", "n_words", "duration_s"]].copy()
        df["hyp"] = hyps
        df["correct"] = df.text == df.hyp
        df["cer"] = [jiwer.cer(r, h if h else "<vacío>") for r, h in zip(refs, hyps)]
        df.to_csv(OUT / f"predictions_{name}.csv", index=False)

        # WER por longitud del enunciado
        bl = df.groupby("n_words").apply(
            lambda g: pd.Series({"n": len(g), "wer": jiwer.wer(list(g.text),
                                 [h or "<vacío>" for h in g.hyp]),
                                 "exactitud_enunciado": g.correct.mean()}),
            include_groups=False)
        bl.to_csv(OUT / f"by_length_{name}.csv")

        # Sustituciones de palabras (alineamiento de Levenshtein de jiwer)
        out = jiwer.process_words(refs, [h or "<vacío>" for h in hyps])
        subs, dels, ins = Counter(), Counter(), Counter()
        for r, h, al in zip(out.references, out.hypotheses, out.alignments):
            for c in al:
                if c.type == "substitute":
                    for k in range(c.ref_end_idx - c.ref_start_idx):
                        subs[(r[c.ref_start_idx + k], h[c.hyp_start_idx + k])] += 1
                elif c.type == "delete":
                    for w in r[c.ref_start_idx:c.ref_end_idx]:
                        dels[w] += 1
                elif c.type == "insert":
                    for w in h[c.hyp_start_idx:c.hyp_end_idx]:
                        ins[w] += 1
        pd.DataFrame([(a, b, n) for (a, b), n in subs.most_common()],
                     columns=["referencia", "hipotesis", "veces"]).to_csv(
            OUT / f"substitutions_{name}.csv", index=False)

        ok = df[df.correct].head(args.n_examples)
        bad = df[~df.correct].sort_values("cer", ascending=False)
        with open(OUT / f"examples_{name}.md", "w", encoding="utf-8") as f:
            f.write(f"# {name}: WER={wer:.3f} CER={cer:.3f}\n\n## Aciertos\n\n")
            f.write("| archivo | referencia | hipótesis |\n|---|---|---|\n")
            for r in ok.itertuples():
                f.write(f"| {r.file} | {r.text} | {r.hyp} |\n")
            f.write("\n## Fallos (mayor CER primero)\n\n")
            f.write("| archivo | hablante | referencia | hipótesis | CER |\n|---|---|---|---|---|\n")
            for r in bad.head(args.n_examples).itertuples():
                f.write(f"| {r.file} | {r.speaker} | {r.text} | {r.hyp} | {r.cer:.2f} |\n")
            f.write(f"\nOperaciones: sustituciones={out.substitutions}, "
                    f"borrados={out.deletions}, inserciones={out.insertions}\n")
            f.write(f"Palabras más borradas: {dels.most_common(5)}\n\n")
            f.write(f"Palabras más insertadas: {ins.most_common(5)}\n")

        mean_ms, max_ms, rtf = latency(model, feat, [AUDIO_DIR / f for f in va.file])
        plot_curves(name)
        print(f"{name}: WER={wer:.3f} CER={cer:.3f} | latencia media {mean_ms:.0f} ms, "
              f"máx {max_ms:.0f} ms, RTF={rtf:.3f}")
        rows.append({"modelo": name, "n_train": ck["n_train"], "aumento": ck["augment"],
                     "mejor_epoca": ck["epoch"], "val_loss": loss, "WER": wer, "CER": cer,
                     "exactitud_enunciado": df.correct.mean(),
                     "lat_media_ms_cpu": mean_ms, "lat_max_ms_cpu": max_ms, "RTF_cpu": rtf,
                     "params_M": sum(p.numel() for p in model.parameters()) / 1e6})
    if not rows:
        raise SystemExit("No hay modelos ctc*.pt en models/. Ejecuta train_ctc.")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "comparison.csv", index=False, float_format="%.4f")
    with open(OUT / "comparison.md", "w", encoding="utf-8") as f:
        f.write(res.to_markdown(index=False, floatfmt=".3f"))
    print("\n" + res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

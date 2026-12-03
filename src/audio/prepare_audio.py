"""Prepara el conjunto de audio a partir del Free Spoken Digit Dataset (CC BY-SA 4.0).

FSDD contiene 3000 grabaciones (6 hablantes x 10 dígitos x 50 repeticiones) en
WAV mono a 8 kHz, cada una con un único dígito en inglés. Para que la tarea sea
realmente de *secuencia* (donde CTC tiene sentido) se construyen enunciados de
1 a 4 dígitos concatenando grabaciones del mismo hablante con silencios
aleatorios entre ellas, p. ej. "three one four".

Preprocesamiento:
  * remuestreo 8 kHz -> 16 kHz (resample_poly), mono, PCM 16 bits;
  * recorte de silencio en los extremos y normalización de pico a -1 dBFS;
  * transcripciones normalizadas (minúsculas, solo [a-z' ]).

Partición SIN fuga: primero se reparten las grabaciones originales y luego se
construyen los enunciados dentro de cada partición; ninguna grabación original
aparece en entrenamiento y validación a la vez.
  * --split official (por defecto): repeticiones 0-4 -> validación (partición
    de prueba oficial de FSDD), 5-49 -> entrenamiento. Mismos hablantes.
  * --split speaker --val-speaker lucas: un hablante completo solo en
    validación (evalúa generalización a voces nuevas; mucho más difícil).

Uso:
    python -m src.audio.prepare_audio --n-train 2000 --n-val 300
"""
from __future__ import annotations

import argparse
import shutil
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from src.common import AUDIO_DIR, DIGIT_WORDS, FSDD_REPO, RAW_DIR, clone_if_missing, save_json
from src.audio.text import normalize

SR = 16000


def load_resampled(path, sr_out=SR) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != sr_out:
        g = gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g).astype(np.float32)
    return x


def trim(x: np.ndarray, sr=SR, thresh_db=-35.0, pad_ms=20) -> np.ndarray:
    frame = int(0.01 * sr)
    if len(x) < frame:
        return x
    n = len(x) // frame
    e = 10 * np.log10(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-10)
    idx = np.nonzero(e > e.max() + thresh_db)[0]
    if len(idx) == 0:
        return x
    pad = int(pad_ms / 1000 * sr)
    return x[max(0, idx[0] * frame - pad): min(len(x), (idx[-1] + 1) * frame + pad)]


def peak_norm(x: np.ndarray, db=-1.0) -> np.ndarray:
    return x / (np.abs(x).max() + 1e-9) * 10 ** (db / 20)


def build_utterances(clips: pd.DataFrame, n: int, max_len: int, rng, prefix: str, out_dir):
    rows = []
    speakers = clips.speaker.unique()
    for k in range(n):
        spk = rng.choice(speakers)
        pool = clips[clips.speaker == spk]
        L = int(rng.integers(1, max_len + 1))
        pick = pool.sample(L, random_state=int(rng.integers(1 << 31)))
        parts = [np.zeros(int(rng.uniform(0.05, 0.25) * SR), np.float32)]
        for p in pick.itertuples():
            parts.append(p.audio)
            parts.append(np.zeros(int(rng.uniform(0.05, 0.30) * SR), np.float32))
        x = peak_norm(np.concatenate(parts))
        text = normalize(" ".join(DIGIT_WORDS[d] for d in pick.digit))
        fname = f"{prefix}_{k:05d}.wav"
        sf.write(out_dir / fname, x, SR, subtype="PCM_16")
        rows.append({"file": f"{out_dir.name}/{fname}", "text": text, "speaker": spk,
                     "n_words": L, "duration_s": round(len(x) / SR, 3),
                     "sources": "|".join(pick.name_)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=4, help="máximo de dígitos por enunciado")
    ap.add_argument("--split", choices=["official", "speaker"], default="official")
    ap.add_argument("--val-speaker", default="lucas")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rec = clone_if_missing(FSDD_REPO, RAW_DIR / "free-spoken-digit-dataset") / "recordings"
    rows = []
    for p in sorted(rec.glob("*.wav")):
        d, spk, idx = p.stem.split("_")
        rows.append({"path": p, "name_": p.name, "digit": int(d), "speaker": spk,
                     "rep": int(idx)})
    clips = pd.DataFrame(rows)
    print(f"FSDD: {len(clips)} grabaciones, hablantes: {sorted(clips.speaker.unique())}")
    print("Remuestreando a 16 kHz y recortando silencios...")
    clips["audio"] = [peak_norm(trim(load_resampled(p))) for p in clips.path]

    if args.split == "official":
        clips["split"] = np.where(clips.rep < 5, "val", "train")
    else:
        clips["split"] = np.where(clips.speaker == args.val_speaker, "val", "train")

    if AUDIO_DIR.exists():
        shutil.rmtree(AUDIO_DIR)
    meta = []
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        out = AUDIO_DIR / split
        out.mkdir(parents=True)
        r = build_utterances(clips[clips.split == split], n, args.max_len, rng, split, out)
        for x in r:
            x["split"] = split
        meta += r
    df = pd.DataFrame(meta)
    df.to_csv(AUDIO_DIR / "metadata.csv", index=False)

    # Verificación de fuga: ninguna grabación original en ambas particiones.
    used = {s: set("|".join(df[df.split == s].sources).split("|")) for s in ("train", "val")}
    assert not (used["train"] & used["val"]), "Fuga: grabación en train y val"

    stats = {
        "source_recordings": int(len(clips)),
        "source_per_split": clips.split.value_counts().to_dict(),
        "utterances": df.split.value_counts().to_dict(),
        "hours": {s: round(df[df.split == s].duration_s.sum() / 3600, 3)
                  for s in ("train", "val")},
        "words_per_utterance_mean": df.groupby("split").n_words.mean().round(2).to_dict(),
        "duration_s_mean": df.groupby("split").duration_s.mean().round(2).to_dict(),
        "speakers_per_split": {s: sorted(df[df.split == s].speaker.unique())
                               for s in ("train", "val")},
        "sample_rate": SR, "format": "WAV PCM16 mono", "split_mode": args.split,
        "seed": args.seed,
    }
    save_json(stats, AUDIO_DIR / "stats.json")
    print(pd.Series(stats).to_string())
    print(f"Listo: {AUDIO_DIR}")


if __name__ == "__main__":
    main()

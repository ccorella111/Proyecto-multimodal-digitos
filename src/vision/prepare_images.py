"""Prepara el conjunto de imágenes (Sign Language Digits Dataset).

1. Descarga el repositorio público (Apache-2.0) si no existe.
2. Detecta imágenes duplicadas o casi duplicadas con un hash perceptual (dHash)
   para que nunca queden en particiones distintas (evita fuga de datos).
3. Divide de forma estratificada por clase en entrenamiento/validación/prueba
   (por defecto 70/15/15) usando los grupos de duplicados como unidad.
4. Copia las imágenes a data/images/{train,val,test}/{clase}/ y guarda
   data/images/splits.csv y data/images/stats.json.

Uso:
    python -m src.vision.prepare_images            # todas las imágenes (~2060)
    python -m src.vision.prepare_images --per-class 30   # subconjunto (300 imgs)
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image

from src.common import CLASSES, IMG_DIR, RAW_DIR, SLD_REPO, clone_if_missing, save_json


def dhash(path, size: int = 16) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def group_near_duplicates(hashes: np.ndarray, max_dist: int) -> np.ndarray:
    """Union-find sobre pares con distancia de Hamming <= max_dist."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = hashes.astype(np.uint8)
    for i in range(n):
        d = (h[i + 1:] != h[i]).sum(axis=1)
        for j in np.nonzero(d <= max_dist)[0] + i + 1:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--per-class", type=int, default=0,
                    help="máximo de imágenes por clase (0 = todas)")
    ap.add_argument("--dup-dist", type=int, default=10,
                    help="distancia de Hamming máxima del dHash de 256 bits para "
                         "considerar casi-duplicado (~4%% de los bits)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = clone_if_missing(SLD_REPO, RAW_DIR / "Sign-Language-Digits-Dataset") / "Dataset"
    rows = []
    for c in CLASSES:
        for p in sorted((src / c).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": p, "label": c})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(args.seed)
    if args.per_class:
        df = pd.concat([g.sample(min(len(g), args.per_class), random_state=args.seed)
                        for _, g in df.groupby("label")]).reset_index(drop=True)

    print(f"Calculando hashes perceptuales de {len(df)} imágenes...")
    hashes = np.stack([dhash(p) for p in df.path])
    groups = group_near_duplicates(hashes, args.dup_dist)
    df["group"] = groups
    dup_groups = df.groupby("group").filter(lambda g: len(g) > 1)
    cross = dup_groups.groupby("group").label.nunique()
    n_cross = int((cross > 1).sum())
    print(f"Grupos de casi-duplicados: {dup_groups.group.nunique()} "
          f"({len(dup_groups)} imágenes); con etiquetas distintas: {n_cross}")

    # Un grupo con etiquetas distintas se asigna a la etiqueta mayoritaria para el reparto.
    group_label = df.groupby("group").label.agg(lambda s: Counter(s).most_common(1)[0][0])
    split_of_group = {}
    for c in CLASSES:
        gs = group_label[group_label == c].index.to_numpy().copy()
        rng.shuffle(gs)
        sizes = df[df.group.isin(gs)].groupby("group").size().reindex(gs).to_numpy()
        cum = np.cumsum(sizes) / max(sizes.sum(), 1)
        for g, f in zip(gs, cum):
            split_of_group[g] = ("train" if f <= args.train else
                                 "val" if f <= args.train + args.val else "test")
    df["split"] = df.group.map(split_of_group)

    if IMG_DIR.exists():
        shutil.rmtree(IMG_DIR)
    out_paths = []
    for r in df.itertuples():
        dst = IMG_DIR / r.split / r.label / r.path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.path, dst)
        out_paths.append(dst.relative_to(IMG_DIR).as_posix())
    df["file"] = out_paths
    df["source"] = df.path.map(lambda p: p.relative_to(src.parent).as_posix())
    df[["file", "label", "split", "group", "source"]].to_csv(IMG_DIR / "splits.csv", index=False)

    # Verificación explícita de fuga: ningún grupo en más de una partición.
    leaks = df.groupby("group").split.nunique()
    assert (leaks == 1).all(), "Fuga de datos: un grupo aparece en varias particiones"

    counts = df.pivot_table(index="label", columns="split", values="file",
                            aggfunc="count").fillna(0).astype(int)
    counts = counts[["train", "val", "test"]]
    print(counts.to_string())
    stats = {
        "total": int(len(df)),
        "per_split": {s: int((df.split == s).sum()) for s in ["train", "val", "test"]},
        "per_class_per_split": counts.to_dict(orient="index"),
        "near_duplicate_groups": int(dup_groups.group.nunique()),
        "near_duplicate_images": int(len(dup_groups)),
        "near_duplicate_groups_cross_label": n_cross,
        "dup_hamming_threshold": args.dup_dist,
        "image_size_original": list(Image.open(df.path.iloc[0]).size),
        "seed": args.seed,
    }
    save_json(stats, IMG_DIR / "stats.json")
    print(f"Listo: {IMG_DIR}")


if __name__ == "__main__":
    main()

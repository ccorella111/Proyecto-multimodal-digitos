"""Utilidades compartidas: rutas, semillas, dispositivo y temporizador."""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMG_DIR = DATA_DIR / "images"
AUDIO_DIR = DATA_DIR / "audio"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

for _d in (DATA_DIR, RAW_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Repositorios públicos de los conjuntos de datos (ver DATASETS.md)
SLD_REPO = "https://github.com/ardamavi/Sign-Language-Digits-Dataset.git"
FSDD_REPO = "https://github.com/Jakobovski/free-spoken-digit-dataset.git"

CLASSES = [str(i) for i in range(10)]
DIGIT_WORDS = ["zero", "one", "two", "three", "four",
               "five", "six", "seven", "eight", "nine"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def env_info(device: torch.device) -> dict:
    """Describe la máquina donde se ejecuta (para el paper y la reproducibilidad)."""
    import platform
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "os": platform.platform(), "device": str(device),
            "colab": "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["gpu_mem_GB"] = round(torch.cuda.get_device_properties(device).total_memory / 2**30, 1)
    info["cpu"] = platform.processor() or platform.machine()
    return info


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def timer():
    """Uso: with timer() as t: ...; t() -> segundos transcurridos."""
    start = time.perf_counter()
    elapsed = [None]
    yield lambda: elapsed[0] if elapsed[0] is not None else time.perf_counter() - start
    elapsed[0] = time.perf_counter() - start


def clone_if_missing(repo_url: str, dest: Path, branch: str = "master") -> Path:
    """Descarga un repositorio de GitHub si no existe ya.

    Usa `git clone --depth 1` si git está instalado; si no, descarga el ZIP.
    """
    if dest.exists() and any(dest.iterdir()):
        return dest
    import shutil
    import subprocess
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {repo_url} -> {dest}")
    if shutil.which("git"):
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(dest)], check=True)
        return dest
    import io
    import urllib.request
    import zipfile
    url = repo_url.removesuffix(".git") + f"/archive/refs/heads/{branch}.zip"
    with urllib.request.urlopen(url) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = dest.parent / (dest.name + "_tmp")
    zf.extractall(tmp)
    inner = next(tmp.iterdir())
    shutil.move(str(inner), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    return dest

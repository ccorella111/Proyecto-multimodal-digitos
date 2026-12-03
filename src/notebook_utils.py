"""Ayudas para los notebooks de notebooks/: ejecutar scripts del proyecto y mostrar resultados.

Los scripts se ejecutan como procesos aparte (igual que desde la terminal). Así los
DataLoader con varios procesos funcionan también en Windows y la salida se ve en vivo.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd

from src.common import ROOT


def run(*args) -> None:
    """Ejecuta `python -m <módulo> <args>` desde la raíz del proyecto y muestra su salida."""
    cmd = [sys.executable, "-m", *map(str, args)]
    print("$ python -m " + " ".join(cmd[2:]), flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
    for line in p.stdout:
        if "Warning" not in line and "_warn_prf" not in line:
            print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError("Falló: python -m " + " ".join(cmd[2:]))


def environment() -> pd.DataFrame:
    """Versión de Python y PyTorch, y dispositivo disponible."""
    import platform

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no (se usará CPU)"
    return pd.DataFrame({"valor": {"Python": platform.python_version(), "PyTorch": torch.__version__,
                                   "Sistema": platform.platform(), "GPU": gpu}})


def history(path) -> pd.DataFrame:
    """Tabla época a época de un results/*/history_*.json."""
    h = json.load(open(ROOT / path, encoding="utf-8"))
    df = pd.DataFrame(h["history"]).round(4)
    print(f"Tiempo total de entrenamiento: {h['train_seconds'] / 60:.1f} min · "
          f"dispositivo: {h.get('env', {}).get('gpu', h.get('env', {}).get('device', '?'))}")
    return df

"""Ejecuta todo el pipeline de principio a fin (multiplataforma).

    python run_all.py            # completo
    python run_all.py --quick    # versión corta para verificar que todo funciona

Pasos: preparar imágenes -> preparar audio -> entrenar 2 CNN -> evaluar visión ->
entrenar CTC (completo y con solo 100 audios) -> evaluar voz.
"""
import argparse
import subprocess
import sys


def run(*args):
    cmd = [sys.executable, "-m", *args]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--archs", nargs="+", default=["resnet18", "mobilenet_v3_large"])
a = ap.parse_args()

if a.quick:
    run("src.vision.prepare_images", "--per-class", "30")
    run("src.audio.prepare_audio", "--n-train", "200", "--n-val", "50")
    for arch in a.archs:
        run("src.vision.train_vision", "--arch", arch, "--epochs-head", "1", "--epochs-ft", "1")
    run("src.vision.evaluate_vision")
    run("src.audio.train_ctc", "--epochs", "2")
    run("src.audio.evaluate_ctc")
else:
    run("src.vision.prepare_images")
    run("src.audio.prepare_audio")
    for arch in a.archs:
        run("src.vision.train_vision", "--arch", arch)
    run("src.vision.evaluate_vision")
    run("src.audio.train_ctc", "--epochs", "30")
    run("src.audio.train_ctc", "--epochs", "60", "--max-train", "100", "--tag", "n100")
    run("src.audio.evaluate_ctc")
print("\nListo. Abre la app con:  streamlit run app.py")

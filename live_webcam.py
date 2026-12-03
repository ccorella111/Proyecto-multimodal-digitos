"""Demostración en tiempo real con la webcam (ventana de OpenCV).

Coloca la mano dentro del recuadro verde. Muestra el dígito, la confianza y los
FPS medidos. Teclas: q = salir, r = empezar/parar grabación del video anotado,
s = guardar estadísticas de FPS en results/webcam_fps.csv.

Uso:
    python live_webcam.py --model models/vision_mobilenet_v3_large.pt
    python live_webcam.py --camera 1 --crop 0.6
"""
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np
import pandas as pd

from src.common import MODELS_DIR, RESULTS_DIR
from src.inference import ImageClassifier, center_square, draw_label


def main():
    ap = argparse.ArgumentParser()
    default = next(iter(sorted(MODELS_DIR.glob("vision_mobilenet*.pt"))), None) or \
        next(iter(sorted(MODELS_DIR.glob("vision_*.pt"))), None)
    ap.add_argument("--model", default=str(default))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--crop", type=float, default=0.7, help="fracción del recorte central")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--no-mirror", action="store_true", help="no voltear la imagen como espejo")
    args = ap.parse_args()

    clf = ImageClassifier(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara")
    hist, frame_times, infer_ms = deque(maxlen=args.smooth), deque(maxlen=30), []
    writer, last = None, time.perf_counter()
    print("q: salir | r: grabar | s: guardar estadísticas")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi, box = center_square(rgb, args.crop)
        p, ms = clf.predict_rgb(roi)
        infer_ms.append(ms)
        hist.append(p)
        probs = np.mean(hist, axis=0)
        k = int(probs.argmax())
        now = time.perf_counter()
        frame_times.append(now - last)
        last = now
        fps = 1 / np.mean(frame_times)
        draw_label(frame, f"{clf.classes[k]}   {probs[k]:.0%}", box,
                   sub=f"{fps:.1f} FPS  {ms:.0f} ms  {clf.arch}")
        if writer is not None:
            writer.write(frame)
            cv2.circle(frame, (frame.shape[1] - 20, 50), 8, (0, 0, 255), -1)
        cv2.imshow("Clasificacion de senas en tiempo real", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            if writer is None:
                path = RESULTS_DIR / f"webcam_{int(time.time())}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                         (frame.shape[1], frame.shape[0]))
                print(f"Grabando en {path}")
            else:
                writer.release(); writer = None; print("Grabación detenida")
        if key == ord("s"):
            row = pd.DataFrame([{"model": clf.arch, "fps_medio": fps,
                                 "ms_inferencia_media": float(np.mean(infer_ms)),
                                 "ms_inferencia_p95": float(np.percentile(infer_ms, 95)),
                                 "n": len(infer_ms)}])
            out = RESULTS_DIR / "webcam_fps.csv"
            row.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(row.to_string(index=False))
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if infer_ms:
        print(f"Inferencia media: {np.mean(infer_ms):.1f} ms "
              f"(≈{1000 / np.mean(infer_ms):.0f} FPS máx.)")


if __name__ == "__main__":
    main()

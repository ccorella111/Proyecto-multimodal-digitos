"""Inferencia compartida por la app Streamlit y la demo de webcam."""
from __future__ import annotations

import time
from collections import deque
from math import gcd
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.signal import resample_poly

from src.audio.model import SR, CTCModel, LogMel
from src.audio.prepare_audio import peak_norm, trim
from src.audio.text import greedy_decode, words_to_digits
from src.vision.models import build_model, eval_transform

torch.set_num_threads(max(1, torch.get_num_threads()))


def center_square(img: np.ndarray, frac: float = 1.0) -> tuple[np.ndarray, tuple]:
    """Recorta un cuadrado centrado (lado = frac * lado menor). Devuelve recorte y caja."""
    h, w = img.shape[:2]
    s = int(min(h, w) * frac)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s], (x0, y0, s, s)


class ImageClassifier:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.arch, self.classes = ck["arch"], ck["classes"]
        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.tf = eval_transform(ck["img_size"])
        self.val_acc = ck.get("val_acc")
        dummy = np.zeros((ck["img_size"], ck["img_size"], 3), np.uint8)
        for _ in range(3):  # calentamiento: la primera inferencia siempre es más lenta
            self.predict_rgb(dummy)

    @torch.no_grad()
    def predict_rgb(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """rgb: arreglo HxWx3 uint8. Devuelve (probabilidades, ms)."""
        t0 = time.perf_counter()
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        p = torch.softmax(self.model(x), 1)[0].cpu().numpy()
        return p, (time.perf_counter() - t0) * 1000

    def predict_pil(self, img: Image.Image, crop_frac: float | None = None):
        rgb = np.asarray(img.convert("RGB"))
        if crop_frac:
            rgb, _ = center_square(rgb, crop_frac)
        return self.predict_rgb(rgb)


def draw_label(frame_bgr, text, box=None, sub=None):
    """Dibuja la región de interés (esquinas) y una etiqueta discreta arriba a la izquierda.

    text: texto principal (p. ej. "3  92%"); sub: texto secundario más pequeño.
    """
    h, w = frame_bgr.shape[:2]
    white, accent = (245, 245, 245), (138, 93, 47)  # BGR de #2f5d8a
    if box is not None:
        x, y, bw, bh = box
        L = max(12, bw // 8)
        for (cx, cy, dx, dy) in ((x, y, 1, 1), (x + bw, y, -1, 1),
                                 (x, y + bh, 1, -1), (x + bw, y + bh, -1, -1)):
            cv2.line(frame_bgr, (cx, cy), (cx + dx * L, cy), white, 2, cv2.LINE_AA)
            cv2.line(frame_bgr, (cx, cy), (cx, cy + dy * L), white, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = max(0.5, w / 900)
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    sw = cv2.getTextSize(sub, font, scale * 0.55, 1)[0][0] if sub else 0
    pad = int(10 * scale)
    pw, ph = max(tw, sw) + 2 * pad + 4, th + 2 * pad + (int(th * 0.9) if sub else 0)
    x0, y0 = pad, pad
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph), (28, 28, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame_bgr, 0.28, 0, frame_bgr)
    cv2.rectangle(frame_bgr, (x0, y0), (x0 + 3, y0 + ph), accent, -1)
    cv2.putText(frame_bgr, text, (x0 + pad + 4, y0 + pad + th), font, scale, white, 1,
                cv2.LINE_AA)
    if sub:
        cv2.putText(frame_bgr, sub, (x0 + pad + 4, y0 + ph - pad), font, scale * 0.55,
                    (170, 170, 175), 1, cv2.LINE_AA)
    return frame_bgr


def classify_video(path, clf: ImageClassifier, out_path, crop_frac: float | None = None,
                   smooth: int = 5, stride: int = 1, max_width: int = 640,
                   progress=None) -> dict:
    """Clasifica un video cuadro a cuadro y escribe un MP4 (H.264) anotado.

    smooth: promedio móvil de probabilidades sobre los últimos N cuadros
    clasificados (reduce el parpadeo de etiquetas). stride: clasificar 1 de
    cada N cuadros. Devuelve métricas de rendimiento y predicciones por cuadro.
    """
    import imageio.v2 as imageio

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el video")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    writer = imageio.get_writer(str(out_path), fps=fps_in, codec="libx264",
                                quality=7, macro_block_size=2, pixelformat="yuv420p")
    hist = deque(maxlen=max(1, smooth))
    infer_ms, per_frame, i = [], [], 0
    probs = np.zeros(len(clf.classes))
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] > max_width:
            s = max_width / frame.shape[1]
            frame = cv2.resize(frame, (max_width, int(frame.shape[0] * s) // 2 * 2))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = None
        if crop_frac:
            rgb, box = center_square(rgb, crop_frac)
        if i % stride == 0:
            p, ms = clf.predict_rgb(rgb)
            infer_ms.append(ms)
            hist.append(p)
            probs = np.mean(hist, axis=0)
        k = int(probs.argmax())
        per_frame.append({"frame": i, "t": i / fps_in, "pred": clf.classes[k],
                          "prob": float(probs[k])})
        draw_label(frame, f"{clf.classes[k]}   {probs[k]:.0%}", box, sub=clf.arch)
        writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
        if progress and total:
            progress(min(i / total, 1.0))
    cap.release()
    writer.close()
    wall = time.perf_counter() - t_start
    infer = np.array(infer_ms) if infer_ms else np.array([np.nan])
    return {"frames": i, "frames_clasificados": len(infer_ms), "fps_video": fps_in,
            "ms_por_cuadro_media": float(np.mean(infer)),
            "ms_por_cuadro_p95": float(np.percentile(infer, 95)),
            "fps_clasificacion": float(1000 / np.mean(infer)),
            "fps_extremo_a_extremo": i / wall,  # incluye decodificar, dibujar y codificar
            "segundos_totales": wall, "per_frame": per_frame}


class SpeechRecognizer:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu",
                 emulate_8k: bool = True):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model = CTCModel(**ck["config"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.feat = LogMel().to(device)
        self.device = device
        self.info = {k: ck.get(k) for k in ("val_wer", "val_cer", "n_train", "epoch")}
        # FSDD se grabó a 8 kHz: el modelo nunca vio energía por encima de 4 kHz.
        # Limitar el micrófono a esa banda reduce el desajuste de dominio.
        self.emulate_8k = emulate_8k
        rng = np.random.default_rng(0)
        self.transcribe(rng.normal(0, 0.1, SR).astype(np.float32), SR)  # calentamiento

    def preprocess(self, wave: np.ndarray, sr: int) -> np.ndarray:
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        wave = wave.astype(np.float32)
        if self.emulate_8k and sr > 8000:
            g = gcd(sr, 8000)
            wave = resample_poly(wave, 8000 // g, sr // g)
            sr = 8000
        if sr != SR:
            g = gcd(sr, SR)
            wave = resample_poly(wave, SR // g, sr // g)
        w = peak_norm(trim(wave.astype(np.float32)))
        pad = np.zeros(int(0.15 * SR), np.float32)  # como en los datos de entrenamiento
        return np.concatenate([pad, w, pad]).astype(np.float32)

    @torch.no_grad()
    def transcribe(self, wave: np.ndarray, sr: int, chunk_s: float = 10.0) -> dict:
        t0 = time.perf_counter()
        w = self.preprocess(wave, sr)
        t1 = time.perf_counter()
        texts = []
        step = int(chunk_s * SR)
        for s in range(0, max(len(w), 1), step):
            seg = torch.from_numpy(w[s:s + step])[None].to(self.device)
            if seg.shape[1] < 1600:  # < 0.1 s
                continue
            x = self.feat(seg)
            lp, ol = self.model(x, torch.tensor([x.shape[-1]], device=self.device))
            texts.append(greedy_decode(lp[0].argmax(-1)[: ol[0]].cpu()))
        text = " ".join(t for t in texts if t)
        t2 = time.perf_counter()
        return {"text": text, "digits": words_to_digits(text) if text else "",
                "duration_s": len(w) / SR, "ms_total": (t2 - t0) * 1000,
                "ms_modelo": (t2 - t1) * 1000, "audio_proc": w}

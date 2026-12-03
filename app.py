"""Aplicación multimodal: clasificación de imagen/video (señas de dígitos) y
transcripción de audio (dígitos hablados, CTC).

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import io
import tempfile
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from PIL import Image

from src import ui
from src.common import MODELS_DIR, RESULTS_DIR
from src.inference import ImageClassifier, SpeechRecognizer, center_square, classify_video

st.set_page_config(page_title="Clasificación multimodal de dígitos", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

LOG = RESULTS_DIR / "app_latency_log.csv"
VIDEO_TARGET_FPS = 5      # requisito: al menos 5 cuadros por segundo
AUDIO_TARGET_S = 5.0      # requisito: transcripción en menos de 5 segundos
ARCH_NAMES = {"resnet18": "ResNet-18", "mobilenet_v3_large": "MobileNetV3-Large",
              "efficientnet_b0": "EfficientNet-B0"}


def html(s: str, target=st):
    target.markdown(s, unsafe_allow_html=True)


LOG_COLS = ["timestamp", "modality", "model", "ms", "fps", "fps_e2e", "frames", "audio_s"]


def log_latency(**row):
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    pd.DataFrame([row]).reindex(columns=LOG_COLS).to_csv(
        LOG, mode="a", header=not LOG.exists(), index=False)


def read_log() -> pd.DataFrame | None:
    try:
        return pd.read_csv(LOG, on_bad_lines="skip")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


@st.cache_resource
def load_classifier(path: str) -> ImageClassifier:
    return ImageClassifier(path)


@st.cache_resource
def load_recognizer(path: str, emulate_8k: bool) -> SpeechRecognizer:
    return SpeechRecognizer(path, emulate_8k=emulate_8k)


def arch_label(p: Path) -> str:
    a = p.stem.replace("vision_", "")
    return ARCH_NAMES.get(a, a)


# ----------------------------------------------------------------- barra lateral
with st.sidebar:
    vis_ckpts = sorted(MODELS_DIR.glob("vision_*.pt"))
    ctc_ckpts = sorted(MODELS_DIR.glob("ctc*.pt"))

    html(ui.side_section("Visión", "scan"))
    vis_choice = st.selectbox("Modelo", vis_ckpts, format_func=arch_label,
                              key="vis") if vis_ckpts else None
    use_crop = st.toggle("Recorte cuadrado central", value=True,
                         help="El modelo se entrenó con recortes de la mano. "
                              "En fotos o videos propios, centra la mano.")
    crop_frac = st.slider("Tamaño del recorte", 0.3, 1.0, 0.8, 0.05,
                          disabled=not use_crop)
    crop_frac = crop_frac if use_crop else None
    smooth = st.slider("Suavizado temporal (cuadros)", 1, 15, 5,
                       help="Promedio móvil de probabilidades en video")
    stride = st.slider("Clasificar 1 de cada N cuadros", 1, 5, 1)

    st.divider()
    html(ui.side_section("Voz", "audio-lines"))
    ctc_choice = st.selectbox("Modelo", ctc_ckpts, format_func=lambda p: p.stem,
                              key="ctc") if ctc_ckpts else None
    emulate_8k = st.toggle("Limitar a banda de 8 kHz", value=True,
                           help="FSDD se grabó a 8 kHz; filtrar el micrófono a esa banda "
                                "reduce el desajuste con los datos de entrenamiento.")

clf = load_classifier(str(vis_choice)) if vis_choice else None
asr = load_recognizer(str(ctc_choice), emulate_8k) if ctc_choice else None

# ----------------------------------------------------------------------- cabecera
meta = []
if clf:
    meta.append(f"visión: {ARCH_NAMES.get(clf.arch, clf.arch)}")
if asr:
    meta.append(f"voz: {Path(ctc_choice).stem} (CNN+BiGRU, CTC)")
html(f"""
<div class="app-header">
  <div>
    <h1>Clasificación multimodal de dígitos</h1>
    <div class="sub">Lenguaje de señas 0–9 en imagen y video · dígitos hablados en inglés</div>
  </div>
  <div class="meta">{'<br>'.join(ui.esc(m) for m in meta)}</div>
</div>""")

if not vis_ckpts or not ctc_ckpts:
    st.error("No hay modelos en `models/`. Ejecuta `python run_all.py` antes de abrir la "
             "aplicación (ver README).")
    st.stop()

tab_img, tab_vid, tab_aud, tab_res = st.tabs(["Imagen", "Video", "Audio", "Resultados"])

# ----------------------------------------------------------------------- imagen
with tab_img:
    left, right = st.columns([1, 1], gap="large")
    with left:
        html(ui.section("Entrada", "image"))
        src = st.segmented_control("Fuente", ["Archivo", "Cámara"], default="Archivo",
                                   label_visibility="collapsed")
        up = (st.camera_input("Cámara", label_visibility="collapsed") if src == "Cámara"
              else st.file_uploader("Imagen", type=["jpg", "jpeg", "png", "bmp", "webp"],
                                    label_visibility="collapsed"))
        img = Image.open(up).convert("RGB") if up is not None else None
        if img is not None:
            shown = center_square(np.asarray(img), crop_frac)[0] if crop_frac else img
            st.image(shown, caption="Región enviada al modelo", width=320)
    with right:
        html(ui.section("Resultado", "activity"))
        if img is None:
            html(ui.empty("Sube una imagen o toma una foto para clasificarla", "hand"))
        else:
            probs, ms = clf.predict_pil(img, crop_frac)
            k = int(probs.argmax())
            html(f'<div class="prediction"><div class="digit">{clf.classes[k]}</div>'
                 f'<div class="txt">dígito predicho<br>confianza {probs[k]:.1%}</div></div>')
            html(ui.stats(ui.stat("Inferencia", f"{ms:.1f} ms", "preprocesamiento + modelo",
                                  "timer"),
                          ui.stat("Equivalente", f"{1000 / ms:.0f} img/s", "lote de 1, CPU",
                                  "gauge")))
            html('<div class="note">Probabilidad por clase</div>')
            html(ui.prob_bars(clf.classes, probs))
            log_latency(modality="imagen", model=clf.arch, ms=ms)

# ------------------------------------------------------------------------ video
with tab_vid:
    html(ui.section("Clasificación cuadro a cuadro", "film"))
    html('<div class="note">Graba tu mano haciendo los dígitos frente a un fondo liso, '
         'centrada en el cuadro. El resultado es un video anotado con la predicción de '
         'cada cuadro.</div>')
    vup = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv", "webm"],
                           label_visibility="collapsed")
    run = st.button("Procesar video", type="primary", disabled=vup is None)
    if vup is not None and run:
        tmpdir = Path(tempfile.mkdtemp())
        inp = tmpdir / f"in{Path(vup.name).suffix}"
        inp.write_bytes(vup.read())
        out = tmpdir / "anotado.mp4"
        bar = st.progress(0.0, text="Procesando cuadros")
        res = classify_video(inp, clf, out, crop_frac, smooth, stride,
                             progress=lambda f: bar.progress(f, text=f"Procesando cuadros "
                                                                     f"({f:.0%})"))
        bar.empty()
        ok = res["fps_clasificacion"] >= VIDEO_TARGET_FPS
        html(ui.stats(
            ui.stat("Cuadros", f"{res['frames']}", f"{res['fps_video']:.0f} FPS de origen",
                    "layers"),
            ui.stat("Tiempo por cuadro", f"{res['ms_por_cuadro_media']:.1f} ms",
                    f"p95 {res['ms_por_cuadro_p95']:.1f} ms", "timer"),
            ui.stat("FPS de clasificación", f"{res['fps_clasificacion']:.1f}",
                    ui.badge(ok, "cumple ≥ 5 FPS" if ok else "por debajo de 5 FPS"), "gauge"),
            ui.stat("FPS extremo a extremo", f"{res['fps_extremo_a_extremo']:.1f}",
                    "incluye decodificar y codificar", "cpu")))
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.video(str(out))
            st.download_button("Descargar video anotado", out.read_bytes(),
                               "video_anotado.mp4", "video/mp4")
        with c2:
            pf = pd.DataFrame(res["per_frame"])
            pf["dígito"] = pf.pred.astype(int)
            chart = (alt.Chart(pf).mark_line(interpolate="step-after", color=ui.ACCENT,
                                             strokeWidth=1.5)
                     .encode(x=alt.X("t:Q", title="tiempo (s)"),
                             y=alt.Y("dígito:Q", scale=alt.Scale(domain=[0, 9]),
                                     axis=alt.Axis(values=list(range(10)), labelOverlap=False),
                                     title="dígito"),
                             tooltip=["t", "pred", alt.Tooltip("prob:Q", format=".0%")])
                     .properties(height=300, title="Predicción a lo largo del tiempo")
                     .configure_view(strokeWidth=0)
                     .configure_axis(grid=True, gridColor="#ecece8", labelColor=ui.MUTED,
                                     titleColor=ui.MUTED, domain=False)
                     .configure_title(fontSize=13, fontWeight=500, anchor="start"))
            st.altair_chart(chart, width="stretch")
        log_latency(modality="video", model=clf.arch, ms=res["ms_por_cuadro_media"],
                    fps=res["fps_clasificacion"], fps_e2e=res["fps_extremo_a_extremo"],
                    frames=res["frames"])

# ------------------------------------------------------------------------ audio
with tab_aud:
    left, right = st.columns([1, 1], gap="large")
    with left:
        html(ui.section("Entrada", "mic"))
        html('<div class="note">Di una secuencia corta de dígitos en inglés, '
             'por ejemplo “three one four”, con pausas breves entre palabras.</div>')
        rec = st.audio_input("Grabar", label_visibility="collapsed") \
            if hasattr(st, "audio_input") else None
        aup = st.file_uploader("Subir audio", type=["wav", "flac", "ogg", "mp3"])
        aud = aup or rec
    with right:
        html(ui.section("Transcripción", "activity"))
        if aud is None:
            html(ui.empty("Graba o sube un audio para transcribirlo", "audio-lines"))
        else:
            data, sr = sf.read(io.BytesIO(aud.getvalue()), dtype="float32")
            t0 = time.perf_counter()
            r = asr.transcribe(data, sr)
            total_s = time.perf_counter() - t0
            ok = total_s < AUDIO_TARGET_S
            html(f'<div class="transcript">{ui.esc(r["text"] or "(sin texto)")}'
                 f'<div class="digits">{ui.esc(r["digits"] or "—")}</div></div>')
            html(ui.stats(
                ui.stat("Latencia", f"{total_s * 1000:.0f} ms",
                        ui.badge(ok, "cumple < 5 s" if ok else "supera 5 s"), "timer"),
                ui.stat("Duración", f"{r['duration_s']:.2f} s", "tras preprocesar",
                        "audio-lines"),
                ui.stat("Tiempo real", f"{total_s / max(r['duration_s'], 1e-6):.3f}×",
                        "procesamiento / duración", "gauge")))
            with st.expander("Audio preprocesado (entrada del modelo)"):
                st.audio(r["audio_proc"], sample_rate=16000)
            log_latency(modality="audio", model=Path(ctc_choice).stem, ms=total_s * 1000,
                        audio_s=r["duration_s"])

# ------------------------------------------------------------------- resultados
with tab_res:
    vdir, adir = RESULTS_DIR / "vision", RESULTS_DIR / "audio"
    html(ui.section("Visión · conjunto de prueba", "scan"))
    if (vdir / "comparison.csv").exists():
        v = pd.read_csv(vdir / "comparison.csv")
        lat_col = next(c for c in v.columns if c.startswith("lat_total_ms"))
        tbl = pd.DataFrame({
            "Modelo": v.modelo.map(lambda a: ARCH_NAMES.get(a, a)),
            "Accuracy": v.accuracy, "F1 macro": v.f1_macro,
            "Precisión": v.precision_macro, "Recall": v.recall_macro,
            "Latencia (ms)": v[lat_col], "Parámetros (M)": v.params_M,
            "Tamaño (MB)": v.tamano_MB})
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns[1:5]} |
                                      {c: "{:.1f}" for c in tbl.columns[5:]}),
                     hide_index=True, width="stretch")
        archs = list(v.modelo)
        cols = st.columns(len(archs), gap="large")
        for c, a in zip(cols, archs):
            with c:
                html(f'<div class="note"><b>{ui.esc(ARCH_NAMES.get(a, a))}</b></div>')
                for f in (vdir / f"confusion_{a}.png", vdir / f"curves_{a}.png"):
                    if f.exists():
                        st.image(str(f), width="stretch")
    else:
        html(ui.empty("Ejecuta python -m src.vision.evaluate_vision", "chart-column"))

    html(ui.section("Voz · validación", "audio-lines"))
    if (adir / "comparison.csv").exists():
        a = pd.read_csv(adir / "comparison.csv")
        tbl = pd.DataFrame({"Modelo": a.modelo, "Audios de entrenamiento": a.n_train,
                            "WER": a.WER, "CER": a.CER,
                            "Enunciados exactos": a.exactitud_enunciado,
                            "Latencia media (ms)": a.lat_media_ms_cpu, "RTF": a.RTF_cpu})
        st.dataframe(tbl.style.format({"WER": "{:.3f}", "CER": "{:.3f}",
                                       "Enunciados exactos": "{:.1%}",
                                       "Latencia media (ms)": "{:.1f}", "RTF": "{:.3f}"}),
                     hide_index=True, width="stretch")
        for f in sorted(adir.glob("curves_*.png")):
            st.image(str(f), width="stretch")
        for f in sorted(adir.glob("examples_*.md")):
            with st.expander(f"Aciertos y fallos · {f.stem.replace('examples_', '')}"):
                st.markdown(f.read_text(encoding="utf-8"))
    else:
        html(ui.empty("Ejecuta python -m src.audio.evaluate_ctc", "chart-column"))

    html(ui.section("Latencias medidas en esta sesión", "timer"))
    lg = read_log() if LOG.exists() else None
    if lg is not None and "ms" in lg and len(lg):
        summ = (lg.groupby("modality").ms.agg(["size", "mean", "max"])
                .rename(columns={"size": "Mediciones", "mean": "Media (ms)",
                                 "max": "Máximo (ms)"}))
        summ.index.name = "Modalidad"
        st.dataframe(summ.style.format({"Media (ms)": "{:.1f}", "Máximo (ms)": "{:.1f}"}),
                     width="stretch")
    else:
        html('<div class="note">Aún no hay mediciones. Usa las pestañas anteriores.</div>')

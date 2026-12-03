# Aplicación multimodal con deep learning: señas y voz de dígitos

En una sola interfaz (Streamlit), la aplicación:

1. **Clasifica imágenes** de señas de dígitos 0–9 (ASL) con *transfer learning*, comparando **ResNet-18** y **MobileNetV3-Large** (EfficientNet-B0 es opcional).
2. **Clasifica video cuadro a cuadro**, ya sea un archivo subido o la webcam en tiempo real, y mide los FPS.
3. **Transcribe audio**: secuencias de dígitos habladas en inglés (p. ej. *"three one four"*), con un modelo **CNN + BiGRU entrenado con pérdida CTC** (estilo DeepSpeech2), evaluado con **WER** y **CER**.

Los conjuntos de datos están documentados en [`DATASETS.md`](DATASETS.md).

---

## 1. Instalación

Requisitos: Python 3.10–3.13 y unos 3 GB libres. No hace falta GPU, aunque acelera el entrenamiento.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

- **GPU NVIDIA (opcional):** instala antes PyTorch con CUDA siguiendo <https://pytorch.org/get-started/locally/> y después el resto con `pip install -r requirements.txt`.
- El primer entrenamiento de visión descarga los pesos de ImageNet de `download.pytorch.org` (unos 50 MB). Los datos se descargan de GitHub (unos 90 MB). Ambas descargas necesitan internet.

## 2. Entrenar con los notebooks (un notebook por modelo)

Todo se ejecuta en tu PC, dentro de esta carpeta. Cada modelo tiene su propio notebook en `notebooks/`:

| Notebook | Modelo | Qué guarda |
|---|---|---|
| `01_vision_resnet18.ipynb` | ResNet-18, transfer learning en 2 fases | `models/vision_resnet18.pt`, `results/vision/*resnet18*` |
| `02_vision_mobilenetv3.ipynb` | MobileNetV3-Large, transfer learning en 2 fases | `models/vision_mobilenet_v3_large.pt`, `results/vision/*mobilenet*` |
| `03_voz_ctc.ipynb` | CNN + BiGRU con CTC (2 000 audios y experimento con 100) | `models/ctc.pt`, `models/ctc_n100.pt`, `results/audio/` |

Cada notebook prepara sus datos si aún no existen, explica el modelo, entrena, muestra las curvas y evalúa (métricas, matriz de confusión o WER/CER, ejemplos de errores y latencia en este equipo). Los dos de visión usan la misma partición, y la tabla `results/vision/comparison.csv` reúne a ambos.

**Cómo abrirlos:**

- **VS Code:** abre la carpeta `proyecto`, abre un notebook, *Select Kernel → .venv* y *Run All*.
- **Jupyter en el navegador:** con el `.venv` activado, `jupyter notebook notebooks`.

Tiempos medidos en CPU (laptop del equipo): ResNet-18 ~17 min, MobileNetV3 ~13 min y voz ~42 min (36 del modelo completo y 6 del de 100 audios). `RAPIDO = True` en la primera celda hace una corrida corta para comprobar que todo funciona. La app (`streamlit run app.py`) usa directamente los modelos que dejan los notebooks en `models/`.


## 2b. Ejecutar todo desde la terminal (alternativa)

```bash
python run_all.py --quick   # prueba rápida (~5 min en CPU): verifica que todo funciona
python run_all.py           # experimento completo
```

Tiempos orientativos del experimento completo:

| Paso | CPU de 4–8 núcleos | GPU |
|---|---|---|
| Preparar datos | ~1 min | ~1 min |
| ResNet-18 (15 épocas) | 15–30 min | ~2 min |
| MobileNetV3 (15 épocas) | 10–20 min | ~2 min |
| CTC (30 épocas, 2 000 audios) | 20–40 min | ~5 min |
| CTC con 100 audios (60 épocas) | ~3 min | <1 min |

### Paso a paso (equivalente)

```bash
# Datos
python -m src.vision.prepare_images          # descarga, deduplica y divide 70/15/15
python -m src.audio.prepare_audio            # descarga FSDD, 16 kHz, enunciados de 1-4 dígitos

# Visión: dos modelos con la MISMA partición
python -m src.vision.train_vision --arch resnet18
python -m src.vision.train_vision --arch mobilenet_v3_large
python -m src.vision.train_vision --arch efficientnet_b0    # opcional, tercer modelo
python -m src.vision.evaluate_vision         # prueba: accuracy, matriz de confusión, P/R/F1, latencia

# Voz con CTC
python -m src.audio.train_ctc --epochs 30
python -m src.audio.train_ctc --epochs 60 --max-train 100 --tag n100      # solo 100 audios
python -m src.audio.train_ctc --epochs 30 --no-augment --tag noaug        # ablación (opcional)
python -m src.audio.evaluate_ctc             # WER/CER, curvas, aciertos y fallos, latencia
```

> **Importante:** ejecuta `evaluate_vision` y `evaluate_ctc` **en el mismo equipo de la demostración**, porque el enunciado pide la latencia medida en ese equipo.

## 3. Aplicación

```bash
streamlit run app.py
```

Se abre en el navegador (<http://localhost:8501>) con cuatro pestañas:

| Pestaña | Qué hace | Qué mide |
|---|---|---|
| Imagen | Sube una imagen o toma una foto con la cámara; muestra el dígito y las probabilidades | ms por imagen |
| Video | Sube un video; lo clasifica cuadro a cuadro y genera un video anotado descargable | ms/cuadro, FPS de clasificación (objetivo ≥ 5) y FPS de extremo a extremo |
| Audio | Graba con el micrófono o sube un WAV; muestra la transcripción y los dígitos | latencia (objetivo < 5 s) y factor de tiempo real |
| Resultados | Tablas y gráficos de `results/` | — |

Cada inferencia hecha en la app se registra en `results/app_latency_log.csv`, para reportar latencias reales de la demostración.

### Demo en tiempo real con webcam

```bash
python live_webcam.py                      # usa MobileNet si existe
python live_webcam.py --model models/vision_resnet18.pt --crop 0.6
```

Teclas: `r` empieza o detiene la grabación del video anotado, `s` guarda los FPS en `results/webcam_fps.csv` y `q` sale.

### Consejos para la demostración
- **Video:** usa un fondo liso y buena luz, con la mano centrada dentro del recuadro y la palma hacia la cámara. Los datos de entrenamiento son recortes cercanos de la mano.
- **Audio:** di dígitos **en inglés** con pausas cortas entre ellos. FSDD solo tiene 6 hablantes hombres, así que con otras voces el error será mayor; esto es esperable y sirve para el análisis.
- Ten preparado un video de respaldo grabado con antelación (`data/video/`) por si la webcam falla.

## 4. Resultados generados

| Archivo | Contenido | Uso |
|---|---|---|
| `data/images/stats.json`, `data/audio/stats.json` | conteos por clase y partición, horas de audio | Metodología: datos |
| `results/vision/comparison.md` | accuracy, F1/precisión/recall macro, latencia, parámetros y tamaño por modelo | Resultados: comparación |
| `results/vision/report_<modelo>.csv` | precisión, recall y F1 **por clase** | Resultados |
| `results/vision/confusion_<modelo>.png` | matriz de confusión (prueba) | Resultados |
| `results/vision/curves_<modelo>.png` | pérdida y exactitud por época (fase de cabeza y de ajuste fino) | Resultados |
| `results/vision/errors_<modelo>.csv` | imágenes mal clasificadas | Análisis de errores |
| `results/audio/comparison.md` | WER, CER, exactitud por enunciado, latencia y RTF por modelo | Resultados: voz |
| `results/audio/curves_<modelo>.png` | pérdida CTC (train/val) y WER/CER por época | Resultados: voz |
| `results/audio/examples_<modelo>.md` | ejemplos de aciertos y fallos | Análisis |
| `results/audio/substitutions_<modelo>.csv` | palabras que el modelo confunde | Análisis |
| `results/audio/by_length_<modelo>.csv` | WER según la longitud del enunciado | Análisis |
| `results/app_latency_log.csv`, `results/webcam_fps.csv` | latencias medidas durante la demo | Resultados: latencia |

## 5. Decisiones de diseño

**Fine-tuning en dos fases** (`src/vision/train_vision.py`):
- *Fase 1* (5 épocas): backbone congelado; solo se entrena la cabeza nueva, con AdamW, lr = 1e-3 y OneCycle. Así una cabeza aleatoria no daña los pesos preentrenados con gradientes grandes.
- *Fase 2* (10 épocas): se descongela el último bloque (ResNet `layer4`; MobileNetV3 `features.13–16`; EfficientNet `features.6–8`) y se entrena con lr = 1e-4, 10 veces menor. Con ~1 400 imágenes, descongelar toda la red tiende a sobreajustar.
- Las BatchNorm de las capas congeladas se mantienen en modo `eval`, para no corromper sus estadísticas con lotes de 32.
- Se usa *label smoothing* de 0.1 y se guarda el mejor modelo según la **validación** (la prueba solo se usa al final).
- Aumento de datos: recorte aleatorio, volteo horizontal (mano izquierda o derecha), rotación de ±15° y variación de color.

**Modelo CTC** (`src/audio/model.py`): log-Mel de 80 bandas → 2 capas Conv2D (núcleos de 41×11 y 21×11, submuestreo ×2 en tiempo) → 2 BiGRU de 192 unidades → capa lineal sobre 29 símbolos (blank, espacio, apóstrofo, a–z). Tiene ~1.9 M parámetros. La decodificación es voraz (*greedy*). Aumento de datos: velocidad, ganancia, ruido y SpecAugment.

### Interfaz

- Los íconos son de [Lucide](https://lucide.dev) (licencia ISC). Están guardados en `assets/icons/` para que la demo funcione sin internet; si falta alguno, `src/ui.py` lo descarga de la CDN de jsDelivr.
- Los estilos están en `src/ui.py` (CSS) y el tema en `.streamlit/config.toml`.

## 6. Estructura

```
├── app.py                  # aplicación Streamlit integrada
├── .streamlit/config.toml  # tema de la interfaz
├── assets/icons/           # íconos Lucide (SVG)
├── live_webcam.py          # demo en tiempo real con OpenCV
├── run_all.py              # pipeline completo (local)
├── notebooks/              # un notebook por modelo (01 ResNet, 02 MobileNet, 03 voz)
├── requirements.txt
├── DATASETS.md             # documentación de datos
├── src/
│   ├── common.py           # rutas, semillas, descarga de datos
│   ├── inference.py        # predictores de imagen/video/audio
│   ├── ui.py               # estilos y componentes visuales
│   ├── notebook_utils.py   # ayudas para los notebooks
│   ├── vision/             # prepare_images, models, train_vision, evaluate_vision
│   └── audio/              # prepare_audio, text, model, train_ctc, evaluate_ctc
├── data/                   # (generado) raw/, images/, audio/, video/
├── models/                 # (generado) vision_*.pt, ctc*.pt
└── results/                # (generado) tablas y figuras
```

## 7. Problemas frecuentes

| Problema | Solución |
|---|---|
| `cv2.imshow` falla con "not implemented" | Tienes `opencv-python-headless`: `pip uninstall opencv-python-headless && pip install opencv-python` |
| No aparece el grabador de audio | Actualiza Streamlit (`pip install -U streamlit`, ≥ 1.50) y permite el micrófono en el navegador. Como alternativa, sube un WAV |
| La webcam no abre | Prueba `--camera 1` y cierra otras apps que usen la cámara |
| Error de descarga de pesos | Revisa la conexión. `--no-pretrained` solo sirve para probar el código |
| Mac con Apple Silicon | El entrenamiento de visión usa MPS automáticamente; CTC usa CPU (MPS no implementa CTC) |

## 8. Licencias de los datos

- Sign Language Digits Dataset: Apache 2.0. Cita: Mavi (2020), arXiv:2011.08927.
- Free Spoken Digit Dataset: CC BY-SA 4.0. Los enunciados derivados heredan esta licencia.

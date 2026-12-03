# Documentación de los conjuntos de datos

Este documento cubre lo que exige el enunciado para cada conjunto: fuente, licencia, procedimiento de etiquetado, número de ejemplos por clase y preprocesamiento aplicado. Todas las cifras salen de `data/images/stats.json` y `data/audio/stats.json`, que se regeneran en cada ejecución con semilla 42.

| Modalidad | Fuente | Licencia | Ejemplos usados | Mínimo exigido |
|---|---|---|---|---|
| Imágenes | Sign Language Digits Dataset | Apache 2.0 | 2 062 imágenes, 10 clases | 200 imágenes, 2 clases |
| Audio | Free Spoken Digit Dataset (FSDD) | CC BY-SA 4.0 | 3 000 grabaciones → 2 300 enunciados | 100 audios |
| Video | Grabación propia (ver §3) | Propia | ≥ 1 video | 1 video |

---

## 1. Imágenes: Sign Language Digits Dataset

### Fuente y licencia
- **Repositorio:** <https://github.com/ardamavi/Sign-Language-Digits-Dataset>
- **Autores:** estudiantes de Turkey Ankara Ayrancı Anadolu High School (Zeynep Dikle y Arda Mavi, coordinadores).
- **Licencia:** Apache License 2.0. Permite el uso, la modificación y la redistribución si se conserva el aviso de licencia y se cita la fuente.
- **Cita:** Mavi, A. (2020). *A New Dataset and Proposed Convolutional Neural Network Architecture for Classification of American Sign Language Digits*. arXiv:2011.08927.
- **Consentimiento:** las imágenes muestran solo manos (no caras). Las publicaron sus autores bajo licencia abierta y no se recolectaron datos personales nuevos.

### Descripción
- Señas de los dígitos 0–9 del lenguaje de señas americano (ASL): **10 clases**.
- 218 participantes, cada uno con 10 muestras (una por dígito). Tras la depuración de los autores quedan 2 062 imágenes.
- Imágenes RGB de 100 × 100 px en las que la mano ocupa casi todo el cuadro, sobre fondos variados.

### Procedimiento de etiquetado
Las etiquetas vienen dadas por la carpeta (`Dataset/0` … `Dataset/9`). Los autores las asignaron al recolectar los datos: cada estudiante hizo la seña pedida. En este proyecto no se reetiquetó nada. Para verificar las etiquetas se pueden revisar las imágenes mal clasificadas que lista `results/vision/errors_<modelo>.csv`.

### Partición (70/15/15, estratificada, semilla 42)

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| 0 | 143 | 31 | 31 | 205 |
| 1 | 144 | 31 | 31 | 206 |
| 2 | 144 | 31 | 31 | 206 |
| 3 | 144 | 31 | 31 | 206 |
| 4 | 144 | 31 | 32 | 207 |
| 5 | 144 | 31 | 32 | 207 |
| 6 | 144 | 31 | 32 | 207 |
| 7 | 144 | 31 | 31 | 206 |
| 8 | 145 | 31 | 32 | 208 |
| 9 | 142 | 31 | 31 | 204 |
| **Total** | **1 438** | **310** | **314** | **2 062** |

`data/images/splits.csv` guarda, para cada imagen, su partición y el archivo de origen.

### Control de fuga de datos
1. **Duplicados:** para cada imagen se calcula un hash perceptual de diferencias (dHash) de 256 bits. Las imágenes a una distancia de Hamming de 10 bits o menos se agrupan con *union-find*, y cada grupo se asigna completo a una sola partición. Un script verifica (`assert`) que ningún grupo aparezca en dos particiones. **Resultado: 0 duplicados exactos y 0 casi-duplicados.** La distancia mínima entre dos imágenes distintas es de unos 20 bits.
   - Nota metodológica: un dHash de 64 bits (8×8) marcaba como "duplicadas" 226 imágenes, el 30 % de ellas con etiquetas distintas. Eran falsos positivos causados por fondos e iluminación parecidos, y por eso se usa el hash de 256 bits.
2. **Limitación:** el dataset no incluye el identificador del participante, así que no se puede garantizar que las 10 señas de una misma persona caigan en la misma partición. Una misma mano o un mismo fondo puede aparecer en entrenamiento y en prueba con dígitos *distintos*, lo que puede inflar algo la exactitud de prueba. Para medir la generalización real, la demostración usa un video propio, con otra mano, otra cámara y otro fondo.
3. El conjunto de prueba solo se usa en `evaluate_vision.py`. La selección de modelo y de época usa validación.

### Preprocesamiento
- **En disco:** ninguno. Se copian los JPG originales a `data/images/{train,val,test}/{clase}/`.
- **Al cargar (entrenamiento):** `RandomResizedCrop(224, escala 0.75–1)`, volteo horizontal (simula la mano izquierda o derecha y la cámara en espejo), rotación de ±15°, `ColorJitter(0.3, 0.3, 0.3, 0.05)` y normalización con la media y la desviación estándar de ImageNet.
- **Al cargar (validación, prueba e inferencia):** redimensionado a 224 × 224 y normalización de ImageNet.
- **En la app y la webcam:** recorte cuadrado central opcional, para que la entrada se parezca a las imágenes de entrenamiento (la mano llena el cuadro).

---

## 2. Audio: Free Spoken Digit Dataset (FSDD)

### Fuente y licencia
- **Repositorio:** <https://github.com/Jakobovski/free-spoken-digit-dataset> (versionado con DOI en Zenodo).
- **Licencia:** Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0). Hay que atribuir la fuente y publicar los derivados (los enunciados concatenados) bajo la misma licencia.
- **Consentimiento:** las grabaciones las aportaron voluntariamente sus autores para publicarlas bajo licencia abierta.

### Descripción
- 3 000 grabaciones WAV mono a 8 kHz: 6 hablantes × 10 dígitos × 50 repeticiones, en inglés.
- Hablantes, todos hombres: `george` (acento griego), `jackson` (EE. UU.), `lucas` (alemán), `nicolas` (belga/francés), `theo` (EE. UU.), `yweweler` (alemán).
- Los autores recortaron cada grabación para dejar el mínimo silencio.

### Procedimiento de etiquetado
La transcripción original viene en el nombre del archivo: `{dígito}_{hablante}_{repetición}.wav`. El script `prepare_audio.py` construye **enunciados de 1 a 4 dígitos** concatenando grabaciones del mismo hablante con silencios aleatorios (50–250 ms al inicio y 50–300 ms entre palabras). La transcripción del enunciado es la secuencia de palabras correspondiente, p. ej. `four nine four two`. Así la tarea pasa a ser reconocimiento de **secuencias**, que es donde CTC aporta algo frente a un clasificador. Para cada enunciado, `data/audio/metadata.csv` guarda las grabaciones de origen (columna `sources`), lo que lo hace trazable.

### Partición y conteos

| | Grabaciones de origen | Enunciados | Horas | Palabras/enunciado | Duración media |
|---|---|---|---|---|---|
| Entrenamiento | 2 700 (repeticiones 5–49) | 2 000 | 0.874 h | 2.45 | 1.57 s |
| Validación | 300 (repeticiones 0–4) | 300 | 0.130 h | 2.44 | 1.56 s |

- **Sin fuga:** primero se reparten las *grabaciones originales*, siguiendo la partición de prueba oficial de FSDD (repeticiones 0–4), y después se construyen los enunciados dentro de cada partición. Un `assert` verifica que ninguna grabación de origen aparezca en ambas particiones.
- **Variante más difícil** (`--split speaker --val-speaker lucas`): un hablante entero queda solo para validación y mide la generalización a voces nuevas.
- **Experimento con el mínimo exigido:** `train_ctc.py --max-train 100` entrena con solo 100 enunciados, para analizar el efecto de tener pocos datos.
- El 13.5 % de los enunciados de entrenamiento y el 11.7 % de los de validación contienen la misma palabra dos veces seguidas (p. ej. `five five zero`), lo que obliga al modelo a usar el símbolo *blank* de CTC para separar las repeticiones.

### Preprocesamiento
1. Lectura, conversión a mono y **remuestreo de 8 kHz a 16 kHz** (`scipy.signal.resample_poly`, filtro polifásico).
2. Recorte de silencio en los extremos (umbral de energía de −35 dB respecto al máximo, con margen de 20 ms).
3. Normalización de pico a −1 dBFS.
4. Escritura como **WAV PCM de 16 bits, mono, 16 kHz** (formato uniforme).
5. **Transcripciones normalizadas:** minúsculas, dígitos convertidos a palabras y solo los caracteres `[a-z' ]`, con espacios simples.
6. **Características (al cargar):** log-Mel de 80 bandas, ventana de 25 ms, salto de 10 ms y normalización por enunciado.
7. **Aumento de datos (solo en entrenamiento):** perturbación de velocidad ×0.9–1.1 (prob. 0.5), ganancia ×0.5–1.2, ruido gaussiano con SNR de 10–40 dB (prob. 0.6) y SpecAugment (2 máscaras de frecuencia de ≤ 15 bandas y 2 de tiempo de ≤ 20 tramas).

### Sesgos y limitaciones conocidas
- **Ancho de banda:** el audio original es de 8 kHz y no tiene energía por encima de 4 kHz. Un micrófono a 16 kHz o más sí la tiene. Por eso la app limita por defecto la entrada a esa banda (casilla "Limitar audio a banda de 8 kHz").
- **Diversidad:** solo 6 hablantes, todos hombres y la mayoría no nativos. Se espera más error con voces femeninas, infantiles o con otros acentos.
- **Vocabulario cerrado:** 10 palabras. El modelo predice caracteres, pero en la práctica solo ha visto esas palabras.

---

## 3. Video de prueba propio

| Campo | Valor |
|---|---|
| Archivo | `data/video/prueba1.mp4` |
| Dispositivo y resolución | 1280×720, H.264 con audio AAC, ~30 FPS efectivos (velocidad de cuadros variable) |
| Duración / n.º de cuadros | 19.5 s / 584 cuadros |
| Contenido | Mano haciendo las señas 0→9, unos 2 s cada una, frente a una pared lisa |
| Persona grabada | Integrante del equipo [nombre], con su consentimiento; solo aparece la mano |
| Etiquetado | Intervalos estables de cada seña marcados a mano (precisión de ~0.25 s en los bordes); se excluyen las transiciones: 404 cuadros evaluables |
| Resultado | Exactitud por cuadro con recorte del 80 % y suavizado de 5 cuadros: ResNet-18 81.2 %, MobileNetV3 72.8 % (ver el paper) |

Recomendaciones: buena iluminación, la mano centrada y ocupando ~70 % del recuadro, y la palma hacia la cámara, como en las imágenes de entrenamiento. El video no forma parte del conjunto de entrenamiento: solo se usa para la demostración y la medición de FPS.

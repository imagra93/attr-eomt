# TODO de attr-eomt

Mejoras por probar, con lo que cuesta cada una y cómo decidir si se queda. La rama `feature/new-optims-mv` ya trae
hechas las que eran claras ([sección 2](#2-hecho-en-esta-rama)). Las demás necesitan tu dataset y una GPU.

1. [Por dónde empezar](#1-por-dónde-empezar)
2. [Hecho en esta rama](#2-hecho-en-esta-rama)
3. [Cuántas fotos a la vez](#3-cuántas-fotos-a-la-vez)
4. [Objetos pequeños y detección](#4-objetos-pequeños-y-detección)
5. [Multivista](#5-multivista)
6. [Enlaces entre fotos y atributos](#6-enlaces-entre-fotos-y-atributos)
7. [Lo que cuesta cada parámetro](#7-lo-que-cuesta-cada-parámetro)
8. [Entrenar más rápido](#8-entrenar-más-rápido)
9. [Datos y augmentations](#9-datos-y-augmentations)
10. [Inferencia](#10-inferencia)
11. [Ya probado o descartado](#11-ya-probado-o-descartado)
12. [Fuentes](#12-fuentes)

**De dónde sale cada cifra**

- **Medido (5090)**: pruebas anteriores del repo, anotadas en el [CHANGELOG](CHANGELOG.md).
- **Medido (CUDA)**: esta rama, 2026-12-16, en una RTX 5090 de 32 GB con torch 2.12.1 (CUDA 13.0), con
  [bench.py](scripts/bench.py) (fotos inventadas) o con el entrenador sobre fotos reales. Lo detalla la
  [sección 13](#13-medido-en-cuda-y-tiempos-por-resolución).
- **Medido (M1)**: en el portátil. Sirve para comparar dos versiones, no como tiempo absoluto.
- **Estimado**: cuenta de las operaciones y los bytes de cada paso, pasada a tiempo de una RTX 5090. Donde se pudo
  contrastar, acierta: predice 11,6 % y 18,6 % menos de tiempo al congelar 8 y 12 bloques, y el CHANGELOG midió
  9-18 % y 16-25 %.
- **Simulado**: casos sintéticos con solución conocida. Comprueban que el código es correcto y hacia dónde mejora. No
  dicen cuánto mAP dará con tus fotos.
- **Publicado**: resultado de un paper en su propio dataset.
- **Sin probar**: solo razonado.

**Cuándo se queda un cambio.** Dos entrenamientos iguales con distinta semilla difieren hasta en 0,003 de mAP
(CHANGELOG). Por eso cada idea se compara con la base en 2 semillas, sobre un subconjunto de 6-8 mil fotos, y se queda
si `segm/mAP_small` sube más de 0,003 y `segm/mAP` no baja. Si la idea es solo de velocidad, se queda si va más rápido
y el mAP no baja más de 0,003. Las ideas se prueban de una en una.

## 1. Por dónde empezar

Ordenadas por lo que prometen frente a lo que cuesta probarlas.

| | Idea | Qué esperar | Trabajo |
|---|---|---|---|
| 1 | [DET-1](#det-1-primeros-planos-al-entrenar-y-tiles-al-predecir): primeros planos y tiles | Publicado: de +5 a +7 AP con tiles, de +12,7 a +14,5 si además se entrena con recortes | Solo configuración |
| 2 | [VEL-1](#vel-1-máscaras-intermedias-a-la-mitad-de-resolución): máscaras intermedias a 92 px | Medido (CUDA): -23 % de tiempo y -2,7 GiB al entrenar con fotos reales. Falta ver su mAP | Una constante |
| 3 | [DET-2](#det-2-896-px): entrenar a 896 px | Publicado: 45,2 a 48,8 AP al pasar de 640 a 1280 px. Medido (CUDA): con VEL-1, +38-40 % de tiempo frente a hoy | Un parámetro, con VEL-1 |
| 4 | [ENL-1](#enl-1-enlazar-con-probabilidades-en-vez-de-con-un-filtro-exacto): enlazar con probabilidades | Simulado: F1 de 0,81 a 0,93 con objetos parecidos. No hay que entrenar | Código incluido |
| 5 | [DET-3](#det-3-más-objetos-por-foto-y-apagarlo-a-mitad): mosaico y copy-paste, apagados a mitad | Publicado: +1,3 a +2,1 AP en pequeños | Pocas líneas |
| 6 | [DET-4](#det-4-emparejar-los-objetos-pequeños-a-resolución-completa): emparejar los pequeños a resolución completa | Simulado: error del dice de 0,08 a 0,01 | Código incluido |
| 7 | [MV-1](#mv-1-supervisar-la-atención-y-entrenar-con-grupos-mayores): supervisar la atención entre fotos | Sin probar. Ahora es barato | Solo configuración |
| 8 | [VEL-2](#vel-2-torchcompile): `torch.compile` | Medido (CUDA): de -8 a -10 % por paso y 1-2 GiB menos. El repo original de EoMT lo usa por defecto | Pocas líneas |

## 2. Hecho en esta rama

Nada de esto cambia la arquitectura ni los checkpoints.

| Cambio | Dónde | Qué gana |
|---|---|---|
| Las máscaras de referencia se preparan una vez por paso, no una por cada una de las 5 predicciones | `MaskTargets` y `GtMasks` en [loss.py](eomt/loss.py) | Tiempo, sobre todo con muchos objetos |
| Los 5 emparejamientos se resuelven juntos, con una sola espera a la GPU | `match_predictions` en [loss.py](eomt/loss.py) | Antes había 5 esperas por paso |
| Coste BCE del emparejamiento con un producto en vez de dos | `pair_wise_sigmoid_cross_entropy_loss` | Tiempo |
| Queries, keys y values en una sola proyección al entrenar | `Attention.qkv` en [model.py](eomt/model.py) | Evita 2 de cada 3 copias a bf16 |
| Atención entre fotos sin copiar los tokens de cada foto una vez por foto | `CrossViewAttention.attend_others` | La memoria crece con las fotos, no con su cuadrado |
| Supervisión de la atención entre fotos sin bucles por objeto | `xview_attention_loss` en [aux_cls.py](eomt/aux_cls.py) | Hace viable usar `attn_w` |
| AdamW fusionado en CUDA y media móvil (EMA) en bloque | [train.py](eomt/engine/train.py), [ema.py](eomt/ema.py) | Menos lanzamientos a la GPU |
| **Corrección**: los puntos de la atención deformable se calculan en fp32 | `attention_centroid`, `deform_values` | En bf16 se desplazaban 0,76 px de media y hasta 2,3 px. Es el único cambio que altera los números, y los acerca a fp32 |
| **Corrección**: entrenar con procesos de datos ya no falla en macOS ni con Python 3.14 | `build_val_transform` en [transforms.py](eomt/data/transforms.py) | `main` se paraba con `workers` mayor que 0 |

**Comprobado.** En fp64 la loss de `main` y la de la rama difieren en 5e-9 (relativo), los emparejamientos son los
mismos y los gradientes coinciden hasta 2e-16. [test_equivalence.py](tests/test_equivalence.py) compara cada pieza con
su versión anterior.

**Velocidad de entrenamiento**, `main` frente a la rama:

| | Antes | Ahora | |
|---|---|---|---|
| S, 644 px, 10 objetos por foto (medido, M1) | 1579 ms | 1499 ms | -5,1 % |
| S, 448 px, 30 objetos (medido, M1) | 1702 ms | 1572 ms | -7,6 % |
| B, 448 px, 10 objetos (medido, M1) | 1832 ms | 1774 ms | -3,2 % |
| L, 644 px, por foto (estimado, 5090) | 56,5 ms | 53,0 ms | -6,1 % |
| B, 644 px, por foto (estimado, 5090) | 35,6 ms | 32,6 ms | -8,3 % |
| S, 644 px, por foto (estimado, 5090) | 17,6 ms | 15,9 ms | -9,6 % |
| L, 50 objetos, por foto (estimado, 5090) | 66,2 ms | 59,7 ms | -9,9 % |

**Medido en CUDA** (RTX 5090; ms por foto, la memoria es el pico):

| | `main` | Rama | |
|---|---|---|---|
| L, 644 px, `batch` 1 / 2 / 4 (bench) | 92,5 / 81,8 / 77,3 ms | 86,6 / 77,0 / 72,3 ms | -6 % |
| L, `batch` 4, 50 objetos por foto (bench) | 89,4 ms, 29,9 GiB | 81,9 ms, 28,1 GiB | -8 % |
| B, `batch` 1 / 2 / 4 (bench) | 63,2 / 52,4 / 48,0 ms | 57,9 / 47,9 / 43,5 ms | -9 % |
| S, `batch` 1 / 2 / 4 / 8 (bench) | 41,7 / 30,9 / 25,8 / 24,2 ms | 37,8 / 27,8 / 23,1 / 21,9 ms | -10 % |
| L, entrenador con fotos reales, una sola foto por paso, `batch` 2 | 6,08 pasos/s, 15,8 GiB | 6,49 pasos/s, 15,5 GiB | -6 % |
| L, post multivista con fotos reales (grupos de hasta 4, LoRA) | 5,27 grupos/s, 22,5 GiB | 5,58 grupos/s, 21,8 GiB | -6 % |
| L, paso de post, `trainable: new`, 4 / 8 fotos (bench) | 48,3 / 48,7 ms, 15,3 / 28,5 GiB | 44,4 / 46,0 ms, 15,0 / 26,9 GiB | -8 % / -6 % |
| L, paso de post, `query_blocks`, 4 fotos (bench) | 62,2 ms, 19,6 GiB | 58,0 ms, 19,2 GiB | -7 % |
| Inferencia L / B / S, cualquier lote (bench) | | igual que `main` | 0 % |

**Mismos resultados, medido en CUDA:**

- Tests: todos pasan en la GPU, incluido el de AdamW fusionado. Los dos que fallan también fallan en `main`: necesitan
  OpenCV, que no estaba instalado.
- Un checkpoint de una sola foto validado con las dos versiones: el mismo `segm/mAP` (0,1551), y diferencias de 0,001 o
  menos en todas las métricas de objetos pequeños. Uno multivista: `mAP_set` 0,4233 frente a 0,4232, `mAP_alone`
  0,4106 frente a 0,4107 y `match/f1` 0,7216 frente a 0,7212. La corrección de la atención deformable no cambia lo que
  predicen los modelos ya entrenados.
- El entrenador, 3 épocas con la misma semilla y los mismos datos: la loss de la primera época, 12,382 frente a
  12,380; el mAP final, dentro del ruido de una validación pequeña.
- TensorRT ([tensorrt_check.py](scripts/tensorrt_check.py)): todas las pasadas en TensorRT, la misma salida dos veces y
  al cargar los motores de disco, y más cerca de fp32 que bf16. Una foto: 63 de 64 fotos iguales a fp32 (bf16: 62),
  1,91 veces más rápido que bf16. Grupos de fotos de un sujeto: enlaces iguales a los de fp32, 1,76 veces más rápido.
  Frente a los motores de `main`, con las mismas fotos y checkpoints, la misma velocidad a ±0,5 ms: una foto 11,5 frente a
  11,0-11,4 ms; lotes de 8, 10,5-10,6 frente a 10,4-10,7; grupos, 11,5 frente a 11,7.

## 3. Cuántas fotos a la vez

### ¿Van más rápido los lotes que las fotos de una en una?

Sí, en los tres tamaños, más cuanto menor es el modelo. Medido en CUDA (bench, red sola en PyTorch bf16, 644 px):

| ms por foto | 1 foto | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Inferencia L | 21,5 | 19,3 | 18,3 (-15 %) | 18,4 | 18,8 | 18,7 (22,2 GiB) |
| Inferencia B | 11,7 | 9,5 | 8,9 (-24 %) | 8,9 | 9,1 | 9,1 |
| Inferencia S | 8,6 | 5,2 | 4,3 | 4,1 (-52 %) | 4,1 | 4,2 |
| Entrenamiento L (`batch`) | 86,6 | 77,0 | 72,3 (-17 %) | no cabe | | |
| Entrenamiento B (`batch`) | 57,9 | 47,9 | 43,5 (-25 %) | no cabe | | |
| Entrenamiento S (`batch`) | 37,8 | 27,8 | 23,1 | 21,9 (-42 %) | no cabe | |

Antes, en el M1 y con la estimación:

| | 1 foto | 2 | 4 | 8 |
|---|---|---|---|---|
| Inferencia S, ms por foto (medido, M1) | 345 | 308 | 294 | 283 (-18 %) |
| Inferencia B, ms por foto (medido, M1) | 821 | 792 | 783 (-5 %) | no medido |
| Inferencia L, ms por foto (medido, 5090, fotos de 12 MP) | 23,8 | | | 23,6 (-1 %) |
| Entrenamiento S a 448 px, ms por foto (medido, M1) | 841 | 734 | 699 (-17 %) | no cabe |

Lanzar las unas 3.100-3.500 operaciones de un paso cuesta 16-21 ms de CPU, sea cual sea el lote (estimado). Una foto
de S ocupa la GPU 16 ms, así que de una en una manda la CPU. Una de L la ocupa 53 ms y la CPU no estorba.

Al entrenar, subir `batch` no cambia la receta: el optimizador avanza cada `nominal_batch` fotos (16) en cualquier caso.

### Cuántas caben

**Medido en CUDA, 32 GB** (bench, 644 px, 10 objetos por foto; la estimación de abajo era optimista en B y en
multivista):

| Máximo de fotos en 32 GB | Medido: cabe / no cabe | Estimado |
|---|---|---|
| Entrenar (`batch`), S / B / L | 8 / 4 / 4 caben; 16 / 8 / 8 no | 15 / 8 / 5 |
| Predecir un grupo junto, L | 32 cabe (22,3 GiB); 48 no | 47 |
| Post-entrenar, `trainable: new`, L | 8 cabe (26,9 GiB; `main` 28,5); 12 no | 9 |
| Post-entrenar, `query_blocks`, L | 4 cabe (19,2 GiB); 8 no | 6 |

Todo estimado a 644 px y 10 objetos por foto, con pesos, gradientes, AdamW y EMA incluidos. Entre paréntesis, `main`
cuando cambia. La búsqueda paró en 64 fotos.

| Máximo de fotos | 24 GB | 32 GB | 48 GB | 80 GB |
|---|---|---|---|---|
| **Entrenar** (`batch`), S / B / L | 11 / 5 / 3 | 15 / 8 / 5 | 23 / 12 / 8 | 39 / 21 / 14 |
| **Predecir fotos sueltas**, S / B / L | más de 32 | más de 32 | más de 32 | más de 32 |
| **Predecir un grupo junto**, S | 64 (62) | 64 | 64 | 64 |
| **Predecir un grupo junto**, B | 46 (40) | 62 (50) | 64 | 64 |
| **Predecir un grupo junto**, L | 34 (32) | 47 (41) | 64 (55) | 64 |
| **Post-entrenar multivista**, `trainable: new`, S | 17 (14) | 23 (19) | 35 (27) | 59 (41) |
| **Post-entrenar multivista**, `trainable: new`, B | 9 (8) | 12 (11) | 18 (16) | 32 (25) |
| **Post-entrenar multivista**, `trainable: new`, L | 6 | 9 (8) | 14 (12) | 24 (19) |
| **Post-entrenar multivista**, `query_blocks`, S | 13 (12) | 18 (16) | 28 (23) | 47 (35) |
| **Post-entrenar multivista**, `query_blocks`, B | 7 (6) | 9 (8) | 14 (13) | 25 (21) |
| **Post-entrenar multivista**, `query_blocks`, L | 4 | 6 | 10 | 19 (16) |

Pico de memoria de L en la rama, en GiB (estimado):

| Fotos | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Entrenar | 10,5 | 15,2 | 24,7 | 43,6 | 81,3 | |
| Predecir fotos sueltas | 2,6 | 3,1 | 4,3 | 6,6 | 11,3 | 20,6 |
| Predecir un grupo junto | | 3,2 | 4,4 | 6,7 | 11,4 | 20,7 |
| Post-entrenar, `new` | | 9,0 | 15,0 | 26,8 | 50,5 | 97,9 |
| Post-entrenar, `query_blocks` | | 11,5 | 19,0 | 34,0 | 64,1 | 124,1 |

### ¿Colapsa multivista con muchas fotos?

**En memoria y tiempo, no.** Con 4-8 fotos, lo normal, `main` ya iba bien. A partir de ahí su memoria crecía con el
cuadrado de las fotos: un grupo de 64 con L pedía 56 GiB. En la rama pide 39 y crece en línea recta. El cálculo por
foto sube un 19 % con 16 fotos y un 39 % con 32, frente a una foto sola (estimado).

**En calidad, no se sabe.** El modelo se entrena con grupos de hasta 4 (`max_views: 4`) y `predict_set` rechaza más. Con
16 fotos, cada query reparte su atención entre 15 fotos, cuando solo ha aprendido con 3. Para medirlo se valida el mismo
modelo con grupos de 2, 4, 8 y 16 y se mira en qué punto deja de subir la diferencia entre `sets/segm/mAP_set` y
`sets/segm/mAP_alone`. Si cae pronto, las salidas son entrenar con grupos mayores (MV-1) o mostrar a cada foto solo sus
más parecidas (MV-4).

## 4. Objetos pequeños y detección

Un objeto de 15 px a 644 px ocupa poco más de un patch de 14 px. Casi todo lo de esta sección ataca ese límite.

### DET-1. Primeros planos al entrenar y tiles al predecir

- **Qué.** En la configuración, `aug: {zoom_prob: 0.3, zoom_scale: [2.0, 3.5], zoom_small_px: 32}`. Al predecir,
  `tiles=True`. Los dos ya existen y vienen apagados.
- **Por qué.** El modelo ve los objetos pequeños 2-3 veces mayores al entrenar y también al predecir. Publicado (SAHI):
  de +5 a +7 AP solo con tiles, y de +12,7 a +14,5 si además se entrena con recortes.
- **Coste.** Nada al entrenar. La inferencia se multiplica por el número de tiles más uno.
- **Cómo probarlo.**
  ```bash
  python scripts/train.py --data run.yaml --name det1 --set aug.zoom_prob=0.3 \
      --set 'aug.zoom_scale=[2.0, 3.5]' --set aug.zoom_small_px=32
  python scripts/val.py runs/train/det1
  python scripts/val.py runs/train/det1 --tiles
  ```

### DET-2. 896 px

- **Qué.** `--imgsz 896`, partiendo del mejor checkpoint de 644 px: el repo adapta los embeddings de posición.
- **Por qué.** El mismo objeto ocupa 1,9 veces más patches. Publicado (EoMT-L, COCO): 45,2 AP a 640 px y 48,8 a 1280.
- **Coste (estimado, L).** +103 % de tiempo y +90 % de memoria por foto. Con VEL-1, +64 % y +32 %.
- **Coste (medido, CUDA, L, entrenador con fotos reales; [sección 13](#13-medido-en-cuda-y-tiempos-por-resolución)).**
  Frente a `main` a 644 px: +79 % de tiempo y +55 % de memoria; con VEL-1, +38 % y +22 %. 770 px con VEL-1 cuesta lo
  mismo que 644 px en `main`. El post multivista a 896 px solo cabe en 32 GB con VEL-1 (27,3 GiB), y va un 40 % más lento
  que hoy a 644 px.
- **Cómo probarlo.** Primero 770 px, que cuesta +31 % (medido; con VEL-1, lo mismo que hoy). Si `mAP_small` sube, 896 px
  con VEL-1.

### DET-3. Más objetos por foto, y apagarlo a mitad

- **Qué.** `aug: {mosaic_prob: 0.5, copy_paste_prob: 0.3}` durante la primera mitad del entrenamiento, y 0 después.
- **Por qué.** Con emparejamiento uno a uno, una foto con 3 objetos da solo 3 queries positivas. Publicado (DEIM, junto
  con DET-8): de +1,3 a +2,1 AP en objetos pequeños y la mitad de épocas.
- **Qué falta.** Hoy las probabilidades son fijas. Cada proceso de datos guarda su copia del dataset, así que cambiarlas
  en el principal no les llega. Hace falta un valor compartido (código sin probar):
  ```python
  # eomt/data/transforms.py, TrainAugment.__init__
  self.progress = torch.zeros(1).share_memory_()      # lo ven todos los procesos de datos
  # TrainAugment.__call__, en el bucle que sortea mosaic / copy_paste / mixup (multi_until: campo nuevo de AugConfig)
  if float(self.progress) < c.multi_until and _coin(p):
  # eomt/engine/train.py, al empezar cada época
  train_ds.transform.progress.fill_(epoch / epochs)
  ```
- **Coste.** Más carga en los datos (4 fotos por mosaico): mirar `train/data_wait`. Con 50 objetos por foto, +13 % en L,
  +20 % en B y +42 % en S (estimado).
- **Cómo probarlo.** Tres entrenamientos: base, siempre encendido y apagado a mitad.

### DET-4. Emparejar los objetos pequeños a resolución completa

- **Qué.** Calcular el coste de los objetos pequeños en una ventana de 64 px a la resolución de la máscara de referencia,
  en vez de en la rejilla de 184 px.
- **Por qué.** En la rejilla, un objeto de 6 px cubre 2-3 celdas y su coste es ruido. Simulado con discos, el mayor error
  del dice frente a resolución completa:

  | Diámetro | Rejilla (hoy) | Ventana |
  |---|---|---|
  | 6 px | 0,083 | 0,008 |
  | 12 px | 0,064 | 0,012 |
  | 32 px | 0,020 | 0,004 |

  Hacerlo con toda la imagen ya se descartó en el repo, porque casi duplicaba el paso. La ventana son unos 33 MB por
  foto y predicción.
- **Código.** Se usa en `HungarianMatcher.costs` solo para los objetos que caben en la ventana:
  ```python
  def crop_costs(logits, masks, side=64):
      """BCE y dice (Q, G) a la resolución del GT, leyendo solo una ventana alrededor de cada uno: fuera el GT es 0.
      logits (Q, h, w); masks (G, H, W)."""
      (h, w), (g, H, W) = logits.shape[-2:], masks.shape
      ys, xs = torch.arange(H, device=masks.device) + 0.5, torch.arange(W, device=masks.device) + 0.5
      mass = masks.flatten(1).sum(1)
      cy = (masks.sum(2) * ys).sum(1) / mass.clamp(min=1e-6)
      cx = (masks.sum(1) * xs).sum(1) / mass.clamp(min=1e-6)
      y0 = (cy - side / 2).round().long().clamp(0, H - side)
      x0 = (cx - side / 2).round().long().clamp(0, W - side)
      at = torch.arange(side, device=masks.device)
      rows = (y0[:, None] + at)[:, :, None].expand(-1, -1, side)
      cols = (x0[:, None] + at)[:, None, :].expand(-1, side, -1)
      y = masks[torch.arange(g, device=masks.device)[:, None, None], rows, cols].flatten(1)      # (G, side²)
      grid = torch.stack([2 * (cols + 0.5) / W - 1, 2 * (rows + 0.5) / H - 1], -1).flatten(1, 2)
      x = F.grid_sample(logits[None], grid[None].to(logits), padding_mode="border", align_corners=False)[0]
      per_cell = H * W / (h * w)
      soft = F.softplus(logits).flatten(1).sum(1) * per_cell      # las sumas sobre toda la imagen, de la rejilla
      prob = logits.sigmoid().flatten(1).sum(1) * per_cell
      bce = (soft[:, None] - (x * y).sum(-1)) / (H * W)
      dice = 1 - (2 * (x.sigmoid() * y).sum(-1) + 1) / (prob[:, None] + mass + 1)
      return bce, dice
  ```
- **Cómo probarlo.** Antes de entrenar: con un modelo entrenado, contar en cuántos objetos pequeños cambia la query
  asignada. Si cambia en menos del 1-2 %, no merece la pena.

### DET-5. Puntos de la BCE dentro de los objetos pequeños

- **Qué.** El 25 % de los puntos de la BCE (3.136 de 12.544) se sortea por toda la imagen. Sortearlos en la caja del
  objeto, ampliada.
- **Por qué.** Un objeto de 8×8 px recibe hoy medio punto de media de ese 25 %.
- **Dónde.** `uncertain_points` en [loss.py](eomt/loss.py), pasándole las cajas. Coste nulo. Sin probar.

### DET-6. Dónde mira la atención deformable

- **Qué.** Cada query toma muestras alrededor del centro de masas de su atención sobre toda la imagen. Si parte de esa
  atención está dispersa, el centro se va hacia el medio de la foto. Con un 10 % dispersa y el objeto a un cuarto de
  imagen del centro, el error es de 16 px, y el alcance inicial es de 14-28 px. Con un 50 %, son 80 px.
- **Primero, diagnosticar.** Con un modelo entrenado, medir la distancia entre ese punto y el centro del objeto, por
  tamaños. Si en los pequeños supera el semilado del objeto, hay margen.
- **Arreglo.** Centro de masas solo en los 3 patches alrededor del máximo, o el de la máscara intermedia de la propia
  query. Se cambia en `attention_centroid` ([model.py](eomt/model.py)).

### DET-7. Partir de un EoMT ya entrenado en COCO

- **Qué.** Cargar los pesos públicos de EoMT-L en COCO en vez de solo DINOv2. Son de patch 16 a 640 px: hay que
  reescalar la proyección de patches a 14 y las posiciones de 40×40 a 46×46.
- **Por qué.** Hoy el decodificador de máscaras y las queries empiezan de cero. Debería ayudar más cuanto menor sea tu
  dataset. Sin probar.
- **Cómo probarlo.** Comparar el mAP de las épocas 3, 6 y 12 con el de la base.

### DET-8. Loss de clase MAL

- **Qué.** Para una query emparejada, con `q` la IoU de su máscara y `p` su probabilidad:
  `-(q^γ · log p + (1 - q^γ) · log(1 - p))`. Para las demás: `-p^γ · log(1 - p)`. Sustituye al objetivo `(1 + IoU) / 2`.
- **Por qué.** Penaliza más los emparejamientos de baja calidad, frecuentes en los pequeños. Va con DET-3.
- **Dónde.** `loss_labels` en [loss.py](eomt/loss.py). Es una loss de sigmoide y el modelo usa softmax con "sin objeto":
  cambia la inferencia y hay que volver a fijar el umbral. Coste nulo.

### DET-9. Queries con ruido (denoising)

- **Qué.** Al entrenar, añadir queries creadas a partir de los objetos reales con caja y clase alteradas (DN-DETR, DINO).
- **Cuidado.** Aquí los patches también atienden a las queries, así que las nuevas filtrarían la respuesta. Necesitan su
  propia llamada de atención, con los patches y su grupo como keys. Es un cambio grande: después de DET-1 a DET-4.

### DET-10. Queries iniciadas con los mejores patches

- **Qué.** En vez de 200 queries fijas, sumarles el contenido de los patches con más probabilidad de objeto (RT-DETR,
  DQ-DETR). Requiere una cabeza por patch y su loss. Útil en fotos con muchos objetos. Sin probar.

### DET-11. Atención por ventanas a alta resolución

- **Qué.** En los bloques congelados, atención dentro de ventanas y global en uno de cada 3-4 (ViTDet, RF-DETR).
- **Por qué.** La atención es cerca del 25 % del cálculo de un bloque a 644 px y del 40 % a 896. Solo compensa con DET-2.
  Cambia lo que calcula DINOv2, así que hay que volver a ajustarlo.

### DET-12. Atributos que también lean la imagen

- **Qué.** Dar a las cabezas de atributos, además de la query, la media de las features bajo su máscara.
- **Por qué.** Un atributo de textura o material depende de detalle que la query puede no guardar. Se mide con
  `aux_acc/<atributo>`. Las máscaras ya están calculadas, así que cuesta poco. Sin probar.

## 5. Multivista

### MV-1. Supervisar la atención y entrenar con grupos mayores

- **Qué.** `multiview: {attn_w: 0.2, sets: {max_views: 8, sizes: {4: 0.5, 8: 0.5}}}`. `attn_w` premia que cada query mire
  el mismo objeto en las otras fotos. Hoy vale 0, y en `main` era lento de calcular.
- **Cómo probarlo.** Por separado: `attn_w` 0,1 / 0,2 / 0,5 y, aparte, grupos de 8. Con L y 8 fotos hacen falta 27 GiB
  (estimado).
- **Se queda si** suben `sets/segm/mAP_linked_set` y `sets/match/f1`.

### MV-2. Qué parte se entrena

- **Qué.** `trainable: query_blocks`, o `lora: {rank: 8, blocks: 4}`. Con `new` solo aprenden los módulos añadidos, y las
  features siguen siendo las de una foto sola.
- **Cuidado.** Con `query_blocks` y con `lora` cambia también la predicción de una foto sola: vigilar `segm/mAP`.

### MV-3. Marcar de qué foto viene cada token

- **Qué.** Sumar a las keys de las otras fotos un vector aprendido, iniciado a 0. Hoy una query no distingue la foto 2 de
  la 3, solo su contenido. Va en `CrossViewAttention.forward`. Coste casi nulo. Sin probar.

### MV-4. Mirar menos tokens de las otras fotos

- **Qué.** Promediar 2×2 los tokens de las otras fotos, o mostrar a cada foto solo las `k` más parecidas (`photo_embed` ya
  da esa similitud, y `similar_groups` la usa para formar grupos).
- **Por qué.** Divide el cálculo entre fotos por 3-4 y evita que la atención se diluya con grupos grandes. Solo si la
  [sección 3](#colapsa-multivista-con-muchas-fotos) muestra que la ganancia cae.

### MV-5. Atención entre fotos en más bloques

- **Qué.** Añadirla también en algunos bloques bajos, con puerta iniciada a 0, como el agregador de VGGT, que alterna
  atención dentro de cada foto y entre fotos. Hoy solo la tienen los 4 últimos.
- **Cuidado.** Más memoria y el tronco deja de ser el mismo para una foto sola y en grupo. Cambio grande. Sin probar.

### MV-6. Queries compartidas por todo el grupo

- **Qué.** Unas queries por sujeto, no por foto, que predicen la máscara del mismo objeto en todas (VidEoMT, SegVGGT).
- **Por qué.** La identidad sale de la propia query y el emparejador sobra. Es lo más cercano al estado del arte, y lo que
  más cambia: matching, losses, métricas e inferencia. Mejor en una rama aparte.

### MV-7. Más enlaces de entrenamiento sin etiquetar

- **Qué.** Usar un modelo geométrico para proponer qué objetos son el mismo y entrenar el emparejador con los seguros.
- **Licencias.** De VGGT solo el checkpoint VGGT-1B-Commercial permite uso comercial. Depth Anything 3 Giant es CC BY-NC.

## 6. Enlaces entre fotos y atributos

### ENL-1. Enlazar con probabilidades en vez de con un filtro exacto

- **Qué.** Hoy dos detecciones solo pueden ser el mismo objeto si su clase y sus atributos coinciden exactamente. Un
  atributo mal leído en una foto rompe el enlace: con un acierto de 0,94, coinciden en las dos fotos el 88 % de las
  veces, y ese es el techo de recall. La propuesta suma la clase y los atributos como evidencia, y une grupos por la
  media de todos sus pares.
- **Simulado** (F1 de los enlaces, con las funciones del repo):

  | Caso | Filtro: clase | Filtro: clase y atributo | Sin filtro | Propuesta: clase | Propuesta: clase y atributo |
  |---|---|---|---|---|---|
  | Emparejador bueno, atributo al 0,94 | 0,979 | 0,920 | 0,995 | 0,993 | **0,997** |
  | Objetos parecidos, atributo al 0,935 | 0,807 | 0,846 | 0,795 | 0,845 | **0,931** |
  | Objetos parecidos, atributo al 0,99 | 0,818 | 0,925 | 0,795 | 0,848 | **0,948** |
  | Igual con 10 fotos, atributo al 0,932 | 0,848 | 0,864 | 0,842 | 0,880 | **0,950** |
  | Igual con 10 fotos, atributo al 0,986 | 0,860 | 0,933 | 0,842 | 0,880 | **0,967** |

- **Sin tocar código**, probar `gate` con y sin cada atributo. En la simulación, filtrar por el atributo resta con un
  emparejador bueno (0,979 a 0,920) y suma con objetos parecidos (0,807 a 0,846).
- **Código.**
  ```python
  def evidence(prob, prior=None):
      """(M, C) probabilidades -> (M, M): log P(misma categoría) / P(al azar). Las filas a 0 no opinan."""
      has = prob.sum(1) > 0
      prior = prob[has].mean(0) if prior is None else prior
      llr = np.log(np.clip(prob @ (prob / np.clip(prior, 1e-4, None)).T, 1e-6, None))
      return np.where(has[:, None] & has[None], llr, 0.0)

  def soft_link(sim, photo, probs, thres, weights=None):
      """Identidad de cada detección. sim (M, M): probabilidades del SetMatcher; probs: una matriz (M, C) por evidencia."""
      m = len(photo)
      p = np.clip(sim.astype(np.float64), 1e-5, 1 - 1e-5)
      w = np.log(p) - np.log1p(-p) - thres
      for k, q in enumerate(probs):
          w += (1.0 if weights is None else weights[k]) * evidence(q.astype(np.float64))
      w[photo[:, None] == photo[None]] = -1e9      # dos detecciones de una foto nunca son la misma
      np.fill_diagonal(w, 0.0)
      total, size, members = w.copy(), np.ones(m), {i: [i] for i in range(m)}
      alive = np.ones(m, bool)
      while True:
          mean = total / np.outer(size, size)
          mean[~alive], mean[:, ~alive] = -np.inf, -np.inf
          np.fill_diagonal(mean, -np.inf)
          i, j = divmod(int(mean.argmax()), m)
          if m < 2 or mean[i, j] <= 0:
              break
          total[i] += total[j]; total[:, i] += total[:, j]; size[i] += size[j]
          alive[j] = False; members[i] += members.pop(j)
      identity = np.empty(m, dtype=int)
      for c, group in enumerate(sorted(members.values(), key=min)):
          identity[group] = c
      return identity
  ```
- **Para conectarlo.** Las probabilidades de los atributos ya están en `res["aux"][atributo]["probs"]`. Las de clase no:
  en `predict_set` ([predict.py](eomt/engine/predict.py)), añadir
  `res["class_probs"] = out["class_queries_logits"][b, q].float().softmax(-1)[:, :-1].cpu()`. Para puntuarlo, que
  `_link_record` las guarde y `_cluster_counts` llame a `soft_link` ([validate.py](eomt/engine/validate.py)).
- **Cómo probarlo.** No hay que entrenar. Elegir `thres` con la mitad de los sujetos y medir `sets/match/cluster_f1` en
  la otra mitad.

### ENL-2. Atributos numéricos como evidencia

- **Qué.** Un atributo de regresión (superficie, precio) no puede filtrar enlaces hoy. Como evidencia sí: cuánto más
  probable es esa diferencia entre dos fotos del mismo objeto que entre dos objetos cualesquiera. El error típico de la
  cabeza sale de la validación. Va con ENL-1.

### ENL-3. Dar más información al emparejador

- **Qué.** Sumar a su entrada las probabilidades de clase y atributos y la media de las features bajo la máscara. Hoy solo
  ve el embedding de la query y la caja. Va en `SetMatcher` ([matcher.py](eomt/matcher.py)), con la capa nueva iniciada a
  0 para no romper los checkpoints.

### ENL-4. Supervisar cada capa del emparejador y usar posiciones relativas

- **Qué.** Aplicar la loss a las 3 capas y no solo a la última, y codificar la posición de un objeto respecto a los otros
  de su foto (LightGlue). Son dos pruebas separadas. Coste nulo.

### ENL-5. Emparejar todas las fotos a la vez

- **Qué.** Las fotos de grupos distintos se enlazan por parejas, sin ver el resto. El emparejador es pequeño: puede
  recibir todas las detecciones del sujeto de una vez. Para entrenarlo con muchas fotos basta guardar los embeddings.

### ENL-6. Escribir en cada detección el atributo de su identidad

- **Qué.** El atributo votado entre fotos está en `out["identities"][id]["attributes"]`, pero cada detección conserva el
  suyo. Añadir una opción que lo copie hace los atributos consistentes entre fotos. Es pequeño y seguro.
- **Cómo probarlo.** Acierto por detección antes y después.

### ENL-7. Recalibrar solo el "sin pareja"

- **Qué.** Al cambiar de dataset, ajustar solo ese valor del emparejador (`SetMatcher.bin`, un número) y no todo el
  módulo (SegMASt3R). Con pocos sujetos etiquetados es suficiente para ver si ayuda.

## 7. Lo que cuesta cada parámetro

Estimado para una RTX 5090 con `batch` 4 y 10 objetos por foto. Cada celda: tiempo / memoria por foto frente a los
valores por defecto, que son 53,0 ms y 4,43 GiB en L, 32,6 ms y 3,14 GiB en B, y 15,9 ms y 1,72 GiB en S.

| Parámetro | L | B | S |
|---|---|---|---|
| `imgsz: 448` | -52 % / -49 % | -51 % / -50 % | -52 % / -50 % |
| `imgsz: 518` | -36 % / -34 % | -35 % / -34 % | -36 % / -35 % |
| `imgsz: 770` | +46 % / +41 % | +45 % / +41 % | +45 % / +42 % |
| `imgsz: 896` | +103 % / +90 % | +101 % / +90 % | +102 % / +92 % |
| `imgsz: 1036` | +183 % / +152 % | +177 % / +153 % | +178 % / +155 % |
| `imgsz: 1288` | +375 % / +287 % | +357 % / +289 % | +362 % / +293 % |
| `freeze_blocks: 0` (en L son 8) | +12 % / +16 % | por defecto | por defecto |
| `freeze_blocks: 4` | +6 % / +8 % | -6 % / -8 % | -5 % / -7 % |
| `freeze_blocks: 6` | | -9 % / -12 % | -7 % / -11 % |
| `freeze_blocks: 8` | por defecto | -13 % / -16 % | -10 % / -15 % |
| `freeze_blocks: 12` | -6 % / -8 % | | |
| `freeze_blocks: 16` | -12 % / -16 % | | |
| `detail_width: 0` | -9 % / -7 % | -14 % / -9 % | -22 % / -16 % |
| `num_upscale_blocks: 3`, sin detalle | +11 % / +22 % | +9 % / +22 % | 0 % / +13 % |
| `fpn_scales: [1, 0.5]`, sin detalle | -18 % / -15 % | -24 % / -18 % | -29 % / -24 % |
| `fpn_scales: null`, sin detalle | -21 % / -19 % | -28 % / -22 % | -32 % / -27 % |
| 1,5 veces más queries | +5 % / +1 % | +6 % / +1 % | +5 % / +1 % |
| La mitad de queries | -4 % / -1 % | -6 % / -1 % | -5 % / -1 % |
| Máscaras intermedias a 92 px (VEL-1) | -20 % / -30 % | -24 % / -32 % | -22 % / -30 % |
| `imgsz: 896` con VEL-1 | +64 % / +32 % | +55 % / +29 % | +59 % / +34 % |
| 50 objetos por foto | +13 % / +10 % | +20 % / +14 % | +42 % / +26 % |
| 100 objetos por foto | +28 % / +23 % | +46 % / +32 % | +94 % / +59 % |

**Qué haría con cada uno**

- **`imgsz`**: es lo que más pesa, en coste y en objetos pequeños. Ver DET-2.
- **`freeze_blocks`**: dejar 8 en L. Con 12 ya se perdieron 0,007 de mAP (CHANGELOG). En B y S, probar 4.
- **`detail_width`**: no tocar. Quitarla ahorra, pero está para los objetos pequeños.
- **`num_queries`**: cuesta poco. Subirlo solo si tus fotos pasan de 100 objetos.
- **`ema_decay`**: con menos de 40.000 pasos, más de la mitad de la media viene de la fase con máscaras en la atención
  (README). Para entrenamientos cortos, probar `optim.mask_anneal_span=[0.1667, 0.6667]` o un `ema_decay` de 0,999. No
  cuesta nada.
- **`warmup_steps`**: `[500, 1000]` son muchos pasos en un dataset pequeño. Con 5.000 pasos en total, son el 30 %. Probar
  `[200, 400]`.
- **`min_scale` / `max_scale`**: con el 0,1-2,0 por defecto, el 35 % de la entrada es relleno (fotos 4:3). A escala 0,1
  un objeto de 60 px queda en 6. Para objetos pequeños, probar 0,5-2,0.

## 8. Entrenar más rápido

En L, el tiempo estimado se reparte así (en `main`): bloques 8-19 del ViT, 26 %; ampliación de las máscaras
(`ScaleBlock`), 24 %; atención a la pirámide, 9 %; emparejamiento, 6 %; bloques congelados, 6 %. Entre el 56 % (L) y el
80 % (S) del tiempo lo limita la memoria de la GPU y no el cálculo.

### VEL-1. Máscaras intermedias a la mitad de resolución

- **Qué.** `INTERMEDIATE_UPSCALE_STEPS = 1` en [model.py](eomt/model.py). Las 4 predicciones intermedias pasan de 184 a
  92 px. La final no cambia.
- **Por qué.** Estimado: -20 % de tiempo y -30 % de memoria en L. Es la mayor ganancia que queda.
- **Medido (CUDA, L, 644 px).** Bench: -18 % por paso con `batch` 2 (77,0 a 61,0 ms por foto), -2,7 GiB. Entrenador
  con fotos reales: -23 % (6,49 a 8,42 pasos/s, 15,5 a 12,8 GiB), y -22 % en el post multivista (5,58 a 7,11
  grupos/s). A 896 px, bench: -18 % (146,6 a 119,5 ms por foto), 25,2 a 19,9 GiB. Se prueba sin tocar el código: el
  módulo lee la constante en cada paso, así que basta `eomt.model.INTERMEDIATE_UPSCALE_STEPS = 1` antes de entrenar.
  Falta su efecto en el mAP, sobre todo en `mAP_small`.
- **Riesgo.** La supervisión intermedia ve peor los objetos muy pequeños. Es lo que hay que medir. Combina bien con
  DET-4 y DET-5.

### VEL-2. torch.compile

- **Qué.** Compilar los bloques que se repiten. [bench.py](scripts/bench.py) ya lo hace con `--compile`. Si en CUDA baja
  más de un 5 %, añadir una opción al entrenador.
- **Estado.** Los bloques compilan sin cortes del grafo en CPU.
- **Medido (CUDA, L, 644 px, bench).** Paso de entrenamiento con `batch` 1 / 2 / 4: 86,3 / 74,7 / 68,5 a
  77,4 / 68,2 / 63,2 ms por foto (de -8 a -10 %), y 0,6-2,1 GiB menos. Post multivista, `trainable: new`, 4 fotos:
  44,4 a 39,4 ms por foto (-11 %); `query_blocks`: 58,0 a 51,4 (-11 %). Inferencia de un grupo: 18,4 a 16,0 ms por foto
  (-13 %). Pasa el umbral del 5 %: merece la opción en el entrenador. No medido junto con VEL-1, ni el tiempo de
  compilar al empezar.

### VEL-3. El mayor `batch` que quepa

- **Qué.** Con `nominal_batch: 16`, usar `batch: 8` o `16` en S y B en vez de 4 y acumular menos. La receta no cambia. En
  L la ganancia es pequeña ([sección 3](#3-cuántas-fotos-a-la-vez)).
- **Medido (CUDA, bench, 644 px).** En L, `batch` 4 frente a 2: -6 % por foto (77,0 a 72,3 ms), y cabe en 32 GB con 10
  objetos por foto (25,8 GiB) y con 50 (28,1 GiB). En B, 4 frente a 2: -9 %; 8 no cabe. En S, 8 frente a 4: -5 %.

### VEL-4. Congelar bloques en B y S

- **Qué.** `optim.freeze_blocks: 4`. Estimado: -6 % en B y -5 % en S. En L, congelar 8 mejoró el mAP (CHANGELOG).

### VEL-5. Recalcular la ampliación de máscaras en vez de guardarla

- **Qué.** `torch.utils.checkpoint` en `ScaleBlock`. Estimado: -36 % de memoria a cambio de un 7 % más de cálculo. Solo
  si la memoria impide subir `imgsz` o el grupo de fotos.

### VEL-6. Una pirámide y una ampliación más estrechas

- **Qué.** `ScaleBlock` y la pirámide trabajan a la anchura del ViT (1024 en L). Bajarlas a 256-512, como Mask2Former,
  ahorraría buena parte de ese 33 %. Cambia la arquitectura y no carga los checkpoints de ahora. Sin probar.

### VEL-7. Menores, no merecen la pena todavía

- Hacer el backward de cada predicción en cuanto se calcula: menos memoria, más complicado.
- Resolver los emparejamientos en la CPU mientras la GPU sigue con la loss.
- Esperas de `gate_indices` (0,2 %), suma de ceros de DDP, atención separada en queries y patches (1-2 %).

## 9. Datos y augmentations

### DAT-1. Primero, mirar si los datos frenan

- **Qué.** La columna `train/data_wait` de `metrics.csv` es la parte de la época esperando datos. Por debajo del 2-3 %,
  nada de esta sección acelera el entrenamiento. Por encima, subir `workers` antes de tocar código.

### DAT-2. Decodificar más rápido

- **Qué.** Leer los JPEG con torchvision, como ya hace la inferencia (`decode_image` y `orient` en
  [preprocess.py](eomt/preprocess.py)), en vez de con PIL. Va en `CocoInstanceSeg._load_raw`, manteniendo la regla de
  `open_image` sobre el tamaño anotado. Debe dar los mismos píxeles: comprobarlo con un test.

### DAT-3. Enviar las máscaras como uint8

- **Qué.** Viajan como float32 entre procesos y a la GPU: 1,6 MB por objeto a 644 px. En uint8 son 4 veces menos. Se
  redondean a 1/255, un cambio insignificante.

### DAT-4. Recortar antes de ampliar

- **Qué.** Cuando la escala sorteada es mayor que 1, se amplía la foto entera y luego se recorta. Recortar primero, con
  margen para la interpolación, ahorra hasta 4 veces ese trabajo. Con una foto de 12 MP se nota poco, porque casi siempre
  se reduce.

### DAT-5. Menos relleno

- **Qué.** Parte de la entrada es relleno gris, que cuesta lo mismo que la foto:

  | Patches de solo relleno (simulado) | 4:3 | 16:9 | 1:1 |
  |---|---|---|---|
  | Entrenar, escala 0,1-2,0 (por defecto) | 35 % | 47 % | 30 % |
  | Entrenar, escala 0,4-1,6 | 34 % | 47 % | 22 % |
  | Entrenar con mosaico | 14 % | 20 % | 11 % |
  | Inferencia | 24 % | 43 % | 0 % |

  El mosaico (DET-3) lo reduce a menos de la mitad. Para inferencia, ver INF-3.

### DAT-6. Augmentations en la GPU

- **Qué.** Pasar a la GPU color, ruido, desenfoque y normalización. Solo si DAT-1 muestra que los datos frenan aun con
  más `workers`. Cambia los números aleatorios: no repite entrenamientos anteriores.

### DAT-7. Una sola pasada de validación

- **Qué.** Con atributos, cada validación pasa dos veces por las fotos: una para el mAP y otra para los atributos
  (`photos_aux`). Juntarlas ahorra casi la mitad de ese tiempo. Comprobar que las métricas no cambian.

## 10. Inferencia

### INF-1. Lotes

- Con S y B, `predict(..., batch=8)`. Con L da igual ([sección 3](#3-cuántas-fotos-a-la-vez)).

### INF-2. TensorRT

- Medido (5090): L va 2,0 veces más rápido, y 1,5 con un grupo de 4 fotos. Con los cambios de esta rama hay que volver a
  pasar [tensorrt_check.py](scripts/tensorrt_check.py). `torch.export` ya se comprobó con grupos de 2 y 3 fotos.

### INF-3. Entrada rectangular

- **Qué.** Predecir una foto 4:3 a 644×490 en vez de rellenarla hasta 644×644: 24 % menos de patches (43 % en 16:9). Hay
  que recortar los embeddings de posición a la zona con foto. Motores TensorRT: uno por forma.
- **Cuidado.** El modelo se entrena con relleno. Comprobar que el mAP se mantiene.

### INF-4. Máscaras solo de las queries que se quedan

- **Qué.** Hoy se calculan las 200 máscaras de 368 px de cada foto (108 MB) y se usan unas pocas. Elegir antes las
  queries por su puntuación de clase y calcular solo esas. Mismo resultado. Es lo que limita la memoria al predecir
  muchas fotos a la vez.

### INF-5. Fusionar tokens parecidos

- **Qué.** Unir patches casi iguales en los bloques bajos y separarlos antes de las máscaras (ALGM). Puede perder objetos
  pequeños: solo si la velocidad manda.

## 11. Ya probado o descartado

**Opciones que el repo ya tuvo y retiró:** `o2m_k` (varias queries por objeto), `match_full_res`, `match_class_weight`,
`quality_detach`, `sem_weight`, `box_head`, `hires_*`, `aux_balance`. En multivista: grupos sintéticos, refinador,
tipos de vista, InfoNCE, negativos difíciles, `linked_w` y `consistency_*`.

**Descartado ahora:**

- **DINOv3 para objetos pequeños.** En DEIMv2-S casi no los mejora (31,4 AP frente a 30,4 de DEIM-S, sin DINOv3), mientras
  que los grandes suben 4,6. Además, su licencia es propia, no Apache-2.0.
- **Formato `channels_last`.** Sin ganancia en la parte convolucional, que es pequeña.

## 12. Fuentes

- EoMT: [paper](https://arxiv.org/abs/2503.19108) y [código](https://github.com/tue-mps/eomt)
- Detección y objetos pequeños: [DEIM](https://arxiv.org/abs/2412.04234), [DEIMv2](https://arxiv.org/abs/2509.20787),
  [RF-DETR](https://arxiv.org/abs/2511.09554), [SAHI](https://arxiv.org/abs/2202.06934),
  [ASAHI](https://arxiv.org/abs/2604.19233), [DQ-DETR](https://arxiv.org/abs/2404.03507),
  [Dome-DETR](https://arxiv.org/abs/2505.05741), [MS-DETR](https://arxiv.org/abs/2401.03989),
  [SAM 3](https://arxiv.org/abs/2511.16719)
- Multivista: [VGGT](https://arxiv.org/abs/2503.11651), [VidEoMT](https://arxiv.org/abs/2602.17807),
  [SegVGGT](https://arxiv.org/abs/2603.19926), [VGGT-Segmentor](https://arxiv.org/abs/2604.13596),
  [FAST3DIS](https://arxiv.org/abs/2603.25993), [MV-SAM](https://arxiv.org/abs/2601.17866)
- Emparejar entre fotos: [LightGlue](https://arxiv.org/abs/2306.13643), [SegMASt3R](https://arxiv.org/abs/2510.05051),
  [RoMa v2](https://arxiv.org/abs/2511.15706), [máscaras consistentes entre vistas](https://arxiv.org/abs/2602.18996)
- Fusión de tokens: [ALGM](https://arxiv.org/abs/2406.09936)
- Licencias: [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license),
  [Depth Anything 3 Giant](https://huggingface.co/depth-anything/da3-giant)

## 13. Medido en CUDA y tiempos por resolución

Una RTX 5090 de 32 GB, torch 2.12.1 (CUDA 13.0), 2026-12-16. "Rama": esta rama tal cual. "+VEL-1": además, máscaras
intermedias a 92 px ([VEL-1](#vel-1-máscaras-intermedias-a-la-mitad-de-resolución), puesto en memoria antes de
entrenar). `torch.compile` no está en el entrenador: se mide aparte ([VEL-2](#vel-2-torchcompile)) y restaría otro
8-11 %.

**Cómo.** El entrenador, una época sobre unos cientos de fotos reales, con dos recetas de L: una sola foto por paso
(8 bloques congelados, `batch` 2, rama de detalle con atención deformable, atributos) y post multivista (grupos de hasta
4 fotos, `batch` 1, LoRA en 8 bloques, bloques de queries y emparejador). La velocidad es la de la parte estable de la
época; la memoria, el pico del entrenamiento. Un post entrena a la resolución de su checkpoint de partida, así que el de
cada resolución parte de un entrenamiento de una sola foto a esa resolución. Los datos no frenan en ningún caso
(`train/data_wait` de 0,007 a 0,022). Estas épocas cortas solo miden tiempo: su validación es demasiado pequeña para
decir nada del mAP.

**Una sola foto por paso** (minutos por cada 10.000 fotos en una GPU; pico de memoria):

| px | `main` | Rama | Rama + VEL-1 |
|---|---|---|---|
| 644 | 13,7 min, 15,8 GiB | 12,8 min, 15,5 GiB | 9,9 min, 12,8 GiB |
| 770 | | 17,9 min, 19,6 GiB | 13,7 min, 15,8 GiB |
| 896 | | 24,5 min, 24,5 GiB | 18,9 min, 19,2 GiB |
| 1036 | | 36,1 min, 18,4 GiB (`batch` 1: 2 no cabe) | 26,2 min, 23,7 GiB |

Con la atención enmascarada que se va retirando a lo largo del entrenamiento, lo mismo a ±3 %: a 896 px, 25,0 min y
24,8 GiB (rama) y 20,3 min y 19,6 GiB (+VEL-1).

**Post multivista** (minutos por cada 10.000 grupos de hasta 4 fotos en una GPU; pico):

| px | `main` | Rama | Rama + VEL-1 |
|---|---|---|---|
| 644 | 31,6 min, 22,5 GiB | 29,9 min, 21,8 GiB | 23,5 min, 16,4 GiB |
| 770 | | 41,6 min, 29,1 GiB | 31,9 min, 21,4 GiB |
| 896 | | no cabe | 44,4 min, 27,3 GiB |
| 1036 | | no cabe | no cabe con 4; con grupos de hasta 3, 50,1 min y 27,2 GiB; de 2, 41,4 min |

**Inferencia** (bench, red sola en PyTorch bf16, L, ms por foto con lotes de 1 / 4): 644 px, 21,5 / 18,3; 770 px,
30,4 / 25,2 (+41 %); 896 px, 41,3 / 36,8 (+92 %). TensorRT va unas 1,8-1,9 veces más rápido que bf16 a 644 px; a otras
resoluciones no está medido.

**Con dos GPU**, cada una va a 0,87-0,89 de la velocidad de una sola (medido en entrenamientos completos de las dos
recetas).

**Qué sale de aquí**

- Las optimizaciones de esta rama y VEL-1 juntas abaratan el entrenamiento a 644 px un 27 % (una foto por paso) y un
  26 % (post multivista) frente a `main`.
- Con ellas, entrenar a 770 px cuesta lo mismo que hoy a 644 px en `main`, y a 896 px un 38 % más (una foto) y un 40 %
  más (post).
- **VEL-1 es lo que hace caber el post multivista a 896 px** en 32 GB: sin ella no cabe. Va justo (27,3 GiB): con
  fotos de más objetos que las medidas, el margen lo dan `torch.compile` (1-2 GiB menos) o grupos de hasta 3 fotos.
- A 1036 px el post solo cabe con grupos de hasta 3 fotos.
- Una salida barata: el primer entrenamiento, el más largo, a 644 px, y los siguientes a 896 (los embeddings de
  posición se adaptan al cargar).
- Falta lo principal: cuánto mAP dan VEL-1 y la resolución. Hace falta un entrenamiento completo de cada uno.

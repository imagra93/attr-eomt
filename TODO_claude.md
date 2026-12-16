# Trabajo pendiente para Claude en el servidor

Para una sesión de Claude Code sin memoria de lo anterior, en una máquina con GPU NVIDIA y el dataset del usuario. Las
ideas, con su código y su coste, están en [TODO.md](TODO.md). Aquí van las reglas, los comandos, el orden y dónde
apuntar los resultados.

## Reglas

- Responder en español. Código, commits, README y CHANGELOG, en inglés.
- Commits solo con la identidad de los commits que ya hay en el repo (`git log -1 --format='%an'`). Sin `Co-Authored-By`
  ni ninguna otra línea de atribución. Comprobar `git config user.name` y `user.email` antes del primero.
- No hacer push, ni PR, ni publicar versiones sin que el usuario lo pida.
- El repo es público: no escribir en él rutas, nombres ni imágenes del dataset. Los resultados, en porcentajes y métricas.
- Un cambio por experimento. Decir siempre qué está medido y qué no.
- No empezar entrenamientos de más de unas horas sin acordar antes con el usuario el plan y el tiempo de GPU.

## Estado

- Rama `feature/new-optims-mv`, desde `main` (8b297b6, versión 3.2.0). Lo hecho está en la
  [sección 2 de TODO.md](TODO.md#2-hecho-en-esta-rama).
- Comprobado en un Mac sin CUDA: los tests, la igualdad con `main` en fp64 y los tiempos en su GPU integrada.
- **Sin comprobar:** todo lo de CUDA (tiempos, memoria, AdamW fusionado, TensorRT, varias GPU) y cualquier efecto en el
  mAP. Los tiempos y memorias de una RTX 5090 que aparecen en TODO.md como estimados no se han medido nunca.

## Preparación

Pedir al usuario: la ruta de su `run.yaml`, un checkpoint entrenado (y uno multivista, si hay), una carpeta con fotos y
cuánto tiempo de GPU hay.

```bash
git worktree add ../attr-eomt-main main      # main al lado, para comparar
pip install -e ".[dev]"
nvidia-smi                                   # nada más usando la GPU mientras se mide
```

## Tareas

Marcar cada una al terminarla y apuntar el resultado en [Resultados](#resultados).

### A. Verificar la rama (menos de una hora)

- [x] **A1. Tests.** `python -m pytest -q`. En el Mac se saltaban los que necesitan CUDA, entre ellos el de AdamW
      fusionado. *Correcto si* no falla ninguno.
- [x] **A2. Velocidad y memoria al entrenar**, rama y `main`:
      ```bash
      for s in l b s; do
        python scripts/bench.py step --size $s --batch 1 2 4 8 16
        python scripts/bench.py step --size $s --batch 1 2 4 8 16 --package ../attr-eomt-main
      done
      python scripts/bench.py step --size l --batch 4 --instances 50
      python scripts/bench.py step --size l --batch 4 --instances 50 --package ../attr-eomt-main
      ```
      *Esperado:* la rama entre un 6 y un 10 % más rápida. *Si va más lenta en algo*, buscar qué cambio es antes de
      seguir.
- [x] **A3. Lotes frente a una en una**, al predecir: `python scripts/bench.py infer --size l --batch 1 2 4 8 16 32`, y lo
      mismo con `b` y `s`. *Esperado:* ganancia clara en S, pequeña en B y casi nula en L.
- [x] **A4. Cuántas fotos juntas**: `python scripts/bench.py views --size l`, en la rama y con
      `--package ../attr-eomt-main`. *Esperado:* memoria en línea recta en la rama. Corregir las tablas de la sección 3
      de TODO.md con lo medido.
- [x] **A5. TensorRT**: `python scripts/tensorrt_check.py best.pt fotos/`, y con un modelo multivista y una carpeta por
      sujeto, `--tensorrt "sets=on"`. *Correcto si* TensorRT se aleja de fp32 más o menos lo mismo que bf16 y ninguna
      pasada se queda en PyTorch.
- [x] **A6. Un entrenamiento corto igual en las dos versiones.** Misma semilla y mismos datos:
      ```bash
      python scripts/train.py --data run.yaml --size l --seed 0 --epochs 3 --name rama
      (cd ../attr-eomt-main && PYTHONPATH=. python scripts/train.py --data run.yaml --size l --seed 0 --epochs 3 --name main)
      ```
      Usar la ruta absoluta de `run.yaml`. *Correcto si* el mAP difiere en menos de 0,003. No serán idénticos: la rama
      corrige los puntos de la atención deformable y redondea distinto en bf16.
- [x] **A7. Varias GPU**, si las hay: lo mismo con `--device 0,1` y una época. *Correcto si* entrena y valida sin errores.

### B. Diagnósticos con un modelo ya entrenado (sin entrenar)

- [x] **B1. ¿Frenan los datos?** Mirar `train/data_wait` en `metrics.csv` de A6. *Por debajo de 0,03*, saltarse la sección 9
      de TODO.md.
- [ ] **B2. ¿Colapsa multivista con muchas fotos?** Con el script [`vistas.py`](#vistaspy). Usar sujetos con tantas fotos
      como el grupo mayor: un sujeto con menos da grupos más pequeños. *Apuntar* en qué punto deja de subir la ganancia.
- [ ] **B3. ¿Mira la atención deformable a los objetos?** Con [`referencia.py`](#referenciapy). *Si* en los pequeños la
      distancia supera el semilado, hacer DET-6. Si no, descartarla.
- [ ] **B4. ¿Cambia el emparejamiento con la ventana?** Con la función de DET-4: en los objetos pequeños de validación,
      contar en cuántos cambia la query asignada y si la nueva tiene mejor IoU a resolución completa. *Si* cambia en menos
      del 1-2 %, descartar DET-4.
- [ ] **B5. Enlaces con probabilidades** (ENL-1). Hay que conectar el código, no entrenar. Elegir el umbral con la mitad de
      los sujetos y medir `sets/match/cluster_f1` en la otra. *Se queda si* mejora en las dos mitades al intercambiarlas.
- [ ] **B6. Tiles**: `python scripts/val.py <run> --tiles` frente a sin tiles. Es la mitad barata de DET-1.

### C. Ideas que necesitan entrenar

Antes, fijar la base: un subconjunto de 6-8 mil fotos (o todas, si hay menos), 2 semillas y los mismos datos siempre.
Cada idea, primero con una semilla. Si no llega a +0,002 en `segm/mAP_small`, no gastar la segunda.

Regla para quedarse un cambio: con 2 semillas, `segm/mAP_small` sube más de 0,003 y `segm/mAP` no baja. Si es solo de
velocidad: más rápido y el mAP no baja más de 0,003.

- [ ] **C1.** VEL-1, máscaras intermedias a 92 px. Va primero porque abarata todo lo demás.
- [ ] **C2.** DET-1, primeros planos (con y sin tiles al validar).
- [ ] **C3.** DET-2, 770 y 896 px, con lo que saliera de C1.
- [ ] **C4.** VEL-2, `torch.compile`: medir con `bench.py step --compile`. Si baja más de un 5 %, añadir la opción.
- [ ] **C5.** DET-3, mosaico y copy-paste: base, siempre encendido, y apagado a mitad.
- [ ] **C6.** DET-4 y DET-5, si B4 dio margen. Por separado.
- [ ] **C7.** DET-6, si B3 dio margen.
- [ ] **C8.** MV-1: `attn_w` 0,1 / 0,2 / 0,5 y, aparte, grupos de 8 fotos.
- [ ] **C9.** MV-2: `query_blocks` y `lora`.
- [ ] **C10.** ENL-6 (sin entrenar) y ENL-3, ENL-4 (entrenan solo el emparejador: `multiview: {xview: false}`).
- [ ] **C11.** DET-7, pesos de COCO. DET-8, loss MAL.
- [ ] **C12.** Parámetros sin coste: `optim.mask_anneal_span=[0.1667, 0.6667]`, `optim.warmup_steps=[200, 400]`,
      `aug.min_scale=0.5`.

Lo que se quede: commit en inglés (`feat:`, `fix:`), con test, entrada en el CHANGELOG, y marcado en TODO.md. Lo que no:
a la sección 11 de TODO.md con su cifra, para no repetirlo.

Los cambios grandes (DET-9, DET-10, DET-11, MV-5, MV-6) se hablan antes con el usuario.

## Dónde mirar

| Qué | Dónde |
|---|---|
| Métricas por época | `runs/train/<nombre>/metrics.csv`: `val/segm/mAP`, `val/segm/mAP_small`, `train/data_wait` |
| Multivista | `val/sets/segm/mAP_alone`, `mAP_set`, `mAP_linked_set`; `val/sets/match/f1`, `cluster_f1` |
| Atributos | `val/aux_acc/<atributo>` |
| Comparar dos modelos en los mismos grupos | `scripts/val.py B --multiview --run A --sets-file A/val_sets.json` |
| Revisar una configuración sin entrenar | `scripts/train.py --data run.yaml --check` |
| Subir una foto por encima de `max_views` al predecir | `model.model.xview_cfg["max_views"] = N` |

## Scripts

Los dos se han probado con fotos sintéticas en CPU: funcionan, pero sus cifras de entonces no significan nada.

### vistas.py

```python
"""Calidad según cuántas fotos van juntas: python vistas.py <run o best.pt de multivista> [2 4 8 ...]"""
import sys
from eomt import EoMT

if __name__ == "__main__":  # los procesos que leen los datos importan este fichero
    m = EoMT(sys.argv[1])
    mv = m._run_config(None)["multiview"]  # los ajustes de multivista con los que se entrenó
    print("| fotos | mAP sola | mAP en grupo | ganancia | enlaces F1 | identidades F1 |\n|---|---|---|---|---|---|")
    for v in [int(x) for x in sys.argv[2:]] or [2, 3, 4, 6, 8, 12, 16]:
        sets = {**mv["sets"], "max_views": v, "sizes": {v: 1.0}, "groups": None, "p_random": 0.0}
        r = m.val(multiview={**mv, "sets": sets})
        alone, joint = r["sets/segm/mAP_alone"], r["sets/segm/mAP_set"]
        print(f"| {v} | {alone:.4f} | {joint:.4f} | {joint - alone:+.4f} | {r['sets/match/f1']:.4f} "
              f"| {r['sets/match/cluster_f1']:.4f} |", flush=True)
```

### referencia.py

```python
"""Dónde mira la atención deformable: python referencia.py best.pt run.yaml [fotos]"""
import sys
from collections import defaultdict
import torch
from eomt import EoMT
from eomt.api import _resolve_data
from eomt.aux_cls import match_queries
from eomt.data import CocoInstanceSeg, build_val_transform, collate_train

m = EoMT(sys.argv[1])
net, cfg = m.model.eval(), _resolve_data(sys.argv[2])
dev, size = next(net.parameters()).device, int(net.image_size)
ds = CocoInstanceSeg(cfg["val_images"], cfg["val_json"], size, transform=build_val_transform(size), attributes=False)
seen = []  # por bloque de queries: (referencia (Q, 2), puntos muestreados (Q, cabezas * niveles * puntos, 2)), en px
def hook(mod, args):
    q, ref, values = args
    off = mod.offsets(mod.norm(q)).view(*q.shape[:2], mod.heads, mod.levels, mod.points, 2).float()
    cells = torch.tensor([v.shape[-2:][::-1] for v in values], device=q.device)[:, None]  # (niveles, 1, 2): ancho, alto
    seen.append((ref[0].float() * size, ((ref[:, :, None, None, None].float() + off / cells) * size)[0].flatten(1, 3)))
for d in net.eomt.detail_branch.deform:
    d.register_forward_pre_hook(hook)
rows = defaultdict(list)
for i in range(min(len(ds), int(sys.argv[3]) if len(sys.argv) > 3 else 500)):
    x, masks, classes, *_ = collate_train([ds[i]])
    masks, classes = [masks[0].to(dev)], [classes[0].to(dev)]
    seen.clear()
    with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16):
        out = net(x.to(dev))
    (q, t), = match_queries(net, out, masks, classes)
    for qi, ti in zip(q.tolist(), t.tolist()):
        ys, xs = torch.nonzero(masks[0][ti] > 0.5, as_tuple=True)
        if not len(ys):
            continue
        lo, hi = torch.stack([xs.min(), ys.min()]), torch.stack([xs.max(), ys.max()]) + 1
        centre, area = (lo + hi) / 2, len(ys)
        bucket = "pequeño" if area < 32**2 else "mediano" if area < 96**2 else "grande"
        for block, (ref, pts) in enumerate(seen):
            inside = ((pts[qi] >= lo) & (pts[qi] < hi)).all(-1).float().mean()
            rows[bucket, block].append((float((ref[qi] - centre).norm()), float((hi - lo).max()) / 2, float(inside)))
print("| objeto | bloque | n | distancia referencia-centro (px, mediana) | semilado (px) | puntos dentro de su caja |\n|---|---|---|---|---|---|")
for (bucket, block), r in sorted(rows.items()):
    dist, half, inside = (torch.tensor(c) for c in zip(*r))
    print(f"| {bucket} | {block} | {len(r)} | {dist.median():.1f} | {half.median():.1f} | {100 * inside.mean():.0f} % |")
```

## Resultados

Añadir una fila por medición. Sin datos del dataset que no sean métricas.

| Fecha | Tarea | Commit | GPU | Base | Con el cambio | Semillas | Decisión |
|---|---|---|---|---|---|---|---|
| 2026-12-16 | A1 tests | 0acda65 | RTX 5090 x2 | | todos pasan en CUDA (AdamW fusionado y DDP incluidos); los 2 que fallan necesitan OpenCV, también en `main` | | hecho |
| 2026-12-16 | A2 paso de entrenamiento | 0acda65 | RTX 5090 | `main` | -6 % L, -9 % B, -10 % S, -8 % L con 50 objetos; algo menos de memoria | | se queda |
| 2026-12-16 | A3 lotes al predecir | 0acda65 | RTX 5090 | 1 foto | lote 4: -15 % L, -24 % B; S -52 % con 8; la rama, igual que `main` | | sección 3 |
| 2026-12-16 | A4 fotos juntas | 0acda65 | RTX 5090 | `main` | post `new` 8 fotos: 28,5 a 26,9 GiB; paso de post -7/-8 %; predecir un grupo: igual | | sección 3 |
| 2026-12-16 | A5 TensorRT | 0acda65 | RTX 5090 | bf16 | todo en TensorRT, idéntico al repetir y desde disco; más cerca de fp32 que bf16; enlaces como fp32; 1,91x (foto) y 1,76x (grupos) | | correcto |
| 2026-12-16 | A6 entrenamiento corto | 0acda65 | RTX 5090 | `main` | loss de la época 1: 12,382 frente a 12,380; mAP dentro del ruido. Checkpoints ya entrenados: mismas métricas con las dos versiones | 1 | correcto |
| 2026-12-16 | A7 dos GPU | 0acda65 | RTX 5090 x2 | | una foto y post multivista entrenan y validan | | correcto |
| 2026-12-16 | B1 datos | 0acda65 | RTX 5090 | | `train/data_wait` 0,001-0,02 en todo, también a 1036 px | | sin sección 9 |
| 2026-12-16 | VEL-1, VEL-2, resolución | 0acda65 | RTX 5090 | rama | VEL-1 -23 % (fotos reales), compile -8/-11 %; tiempos por resolución en la sección 13 de TODO.md | | falta el mAP |

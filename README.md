# contrast-improvement-biospecke-images

Herramientas en Python para procesar secuencias de speckle, generar resúmenes de imagen y calcular métricas de contraste.

## Instalación rápida con `uv`

```bash
cd contrast-improvement-biospecke-images
uv venv
uv pip install -e .
```

## Procesamiento de frames

Aplica mejoras cuadro a cuadro y guarda el resultado en otra carpeta:

```bash
uv run contrast-process \
  --input ../MaizeSeed \
  --output data/processed/he \
  --method he
```

### Otros métodos disponibles

```bash
# CLAHE clásico
uv run contrast-process \
  --input ../MaizeSeed \
  --output data/processed/clahe \
  --method clahe \
  --param clip_limit=2.5 \
  --param tile_grid_size="[8,8]"

# Morfología multiescala
uv run contrast-process \
  --input ../MaizeSeed \
  --output data/processed/morph \
  --method morphology-multiscale \
  --param iterations=3 \
  --param min_radius=1 \
  --param max_radius=3 \
  --param shape='"disk"'

# Morfología multiescala con OCCO activado
uv run contrast-process \
  --input ../MaizeSeed \
  --output data/processed/morph-occo \
  --method morphology-multiscale \
  --param iterations=3 \
  --param min_radius=1 \
  --param max_radius=3 \
  --param shape='"disk"' \
  --param occo=true
```

> Consulta todos los métodos disponibles con `uv run contrast-process --list-methods`.

## Resúmenes temporales

Genera una única imagen a partir de la secuencia (ejemplo: AVD):

```bash
uv run bslt \
  --input data/processed/morph \
  --method avd \
  --output reports/morph-avd.png
```

## Métricas

Calcula métricas sobre pares original/procesado:

```bash
uv run contrast-metrics \
  --reference ../MaizeSeed/000.png \
  --processed data/processed/morph/000.png \
  --metrics contrast,entropy,ssim,psnr,cir
```

Para evaluar secuencias completas:

```bash
uv run contrast-metrics \
  --reference-dir ../MaizeSeed \
  --processed-dir data/processed/morph \
  --metrics entropy,ssim,psnr,cir \
  --export reports/morph-metrics.csv
```

Listado de métricas disponibles: `uv run contrast-metrics --list-metrics`.

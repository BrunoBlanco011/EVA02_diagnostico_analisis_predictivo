# EVA02 — Diagnóstico y análisis predictivo sobre mediciones eléctricas de una planta solar

Proyecto de minería de datos sobre `2107_electrical_data.csv`: mediciones
eléctricas de 24 inversores fotovoltaicos cada 5 minutos, de 2017-11-01 a
2023-11-07 (~6 años, 632,952 registros). Ver `PLAN.md` para el plan
completo de análisis por etapa, y `data/processed/data_profile.json` para
el perfilado de datos que fundamenta las decisiones del plan.

## Estructura

```
data/raw/          dataset crudo (no incluido en el repo, ver abajo)
data/processed/    cache parquet + reporte de perfilado (gitignored, se regenera)
notebooks/         notebook principal del proyecto (entregable)
reports/           reporte en LaTeX (report.tex) + figuras exportadas (entregable)
src/eva02/         código reutilizable (carga de datos, features, modelos, gráficos)
scripts/           utilidades de una sola vez (perfilado inicial, generador del notebook)
```

## Cómo reproducir

1. Coloca `2107_electrical_data.csv` en `data/raw/` (el archivo pesa
   438 MB; no se distribuye en este repositorio — se comparte por el
   canal indicado por el profesor).
2. Crea el entorno virtual e instala dependencias:
   ```
   python -m venv .venv
   .venv/Scripts/pip install -r requirements.txt
   ```
3. Ejecuta `notebooks/EVA02_diagnostico_analisis_predictivo.ipynb` de
   inicio a fin con el kernel de `.venv`. La primera vez que se corre,
   `src/eva02/data.py` parsea el CSV y guarda un cache en
   `data/processed/2107_electrical_data.parquet` para que las siguientes
   ejecuciones sean rápidas.

Todo el código usa rutas relativas a la raíz del repo (`pathlib`, ver
`src/eva02/data.py`) — no hay rutas absolutas hardcodeadas.

## Reporte en PDF

`reports/report.tex` es la fuente del reporte (portada, índice y 17
secciones, con las figuras de `reports/figures/` ya embebidas). Esta
máquina no tiene un motor LaTeX instalado, así que el PDF no se compiló
aquí — para generarlo:

1. Antes de compilar, edita en `report.tex` los macros `\StudentName`,
   `\StudentID` y `\StudentGroup` (están al inicio del archivo) con tus
   datos reales.
2. Compílalo con cualquier distribución LaTeX (MiKTeX, TeX Live) o
   súbelo a [Overleaf](https://overleaf.com) junto con la carpeta
   `figures/` completa. Requiere el paquete `babel` con soporte de
   español; todo lo demás son paquetes estándar (`booktabs`,
   `graphicx`, `listings`, `hyperref`, `geometry`, `fancyhdr`).

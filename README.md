# Asistente Personal Core (`asistente_core`)

Núcleo portable en Python para el asistente personal en español diseñado para desarrollarse rápido en **Google Colab** y desplegarse sin reescritura en la **PC local** (FastAPI + SQLite/FTS5 + Ollama).

## Estructura

* `asistente/config.py`: Carga de configuración `.env` / variables de entorno (solo stdlib).
* `asistente/storage.py`: Almacén SQLite serializado en escritor único (`WAL`, `PRAGMA secure_delete=ON`, FTS5 `unicode61 remove_diacritics 2`, confirmaciones atómicas, reconciliación tras corte y respaldos).
* `asistente/router.py`: Enrutador determinista en español con guardas explícitas de negación y ambigüedad.
* `asistente/llm.py`: Adaptadores intercambiables (`mock`, `ollama`, `openai_compat` con tope de gasto).
* `asistente/engine.py`: Orquestador de ejecuciones, memoria acotada (preferencias + hasta 3 fragmentos) y confirmaciones.
* `asistente/api.py`: API HTTP `/v1` y stream SSE sobre FastAPI.
* `eval/`: Corpus inicial en español (`corpus_es.json`) y evaluador por capas (`run_eval.py`).
* `scripts/bench_local_hw.py`: Medición en CPU/RAM/swap local leyendo `/proc/meminfo` y `/proc/vmstat`.
* `notebooks/colab_workbench.ipynb`: Cuaderno lanzador para Google Colab.

## 1. Ejecutar pruebas locales (sin instalar dependencias)

```bash
cd "asistente_core"
python3 -m unittest discover -s tests -v
python3 eval/run_eval.py --mode C --backend mock
```

## 2. Subir a Git y probar en Google Colab

```bash
git init
git add .
git commit -m "Inicializar nucleo portable del asistente"
```

Abre `notebooks/colab_workbench.ipynb` en Google Colab (GPU T4), indica tu `REPO_URL`, deja `ASISTENTE_DB_PATH=/tmp/asistente_colab.db` y ejecuta el comparativo de `qwen2.5:1.5b` vs `qwen2.5:3b`.

## 3. Ejecutar API HTTP y benchmark en la PC local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn asistente.api:app --host 127.0.0.1 --port 8000
```

Para validar RAM, swap y TTFT reales contra Ollama local:

```bash
python3 scripts/bench_local_hw.py --model qwen2.5:3b --runs 5 --ctx 2048 --threads 4
```


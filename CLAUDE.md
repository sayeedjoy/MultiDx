# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MultiDx is a multi-disease clinical prediction app with explainable AI (XAI). It has two independent apps:

- `backend/`: a FastAPI service (Python 3.11) that serves four models: ovarian cancer, PCOS and Hepatitis B (tabular scikit-learn `.pkl`), and brain tumor MRI (PyTorch `.pth`, image upload).
- `frontend/`: Next.js 15 (App Router, React 19, Tailwind v4, shadcn/ui, Biome). It has one page per disease: `/ovarian`, `/pcos`, `/hepatitis` and `/brain-tumor`.

There is no automated test suite in either app.

## Commands

Backend (run from `backend/`):
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000   # Swagger UI at /docs
python retrain_model.py                      # regenerates model .pkl files in app/model/
docker compose up --build                    # local container (4G memory limit)
```
Use `scikit-learn>=1.6.0` for local development. The server deployment pins `scikit-learn==1.5.1`. A pickle saved with one version may not load under the other.

Frontend (run from `frontend/`):
```bash
pnpm install
pnpm dev            # next dev --turbopack on :3000
pnpm build
pnpm lint           # biome check (4-space indent; components/ui/** excluded)
pnpm check-types    # tsc --noEmit
```
Set `BACKEND_URL` (default `http://localhost:8000`) in `frontend/.env`.

## Architecture

### Request flow
Browser → Next.js route handler in `frontend/src/app/api/predict/**/route.ts` → FastAPI. The browser never calls the backend directly. Each route handler proxies to `${BACKEND_URL}/predict/<model>?include_xai=true` and passes the backend's status code and error `detail` back unchanged. `/api/predict` (no suffix) is the ovarian model. For a new model, add a backend route, a proxy route handler, a page, and a component folder (`<disease>-components/`).

### Backend model pipeline
- `app/model/registry.py`: `MODEL_REGISTRY` maps a model key (`ovarian`, `hepatitis_b`, `pcos`, `brain_tumor`) to its file path and **feature order**. The feature order must match the column order used in training exactly.
- `app/schemas/input_schema.py`: Pydantic request models. PCOS and Hepatitis B use field **aliases** equal to the original CSV headers (for example `"Cycle(R/I)"`). Their routes call `model_dump(by_alias=True)`, so their registry feature order uses those raw header strings. Ovarian uses snake_case names from `FEATURE_ORDER` in `app/utils/config.py`.
- `app/services/preprocessing.py` → `ordered_feature_vector`: builds the vector from the registry order and raises `FeatureOrderError` (HTTP 400) when a feature is missing.
- `app/model/predictor.py`: the facade, with lazy per-key loading (`ensure_model_loaded`), `predict` and `warmup` (runs at startup and does not raise). It dispatches to `loaders/` (sklearn or PyTorch) and `predictors/` (tabular or image). It also re-exports underscore-prefixed aliases for backward compatibility. Ovarian loading may trigger `retrain_model_if_needed`. Ovarian and Hepatitis B validate the model's feature count against the registry.
- Brain tumor: `services/image_preprocessing.py` → `predictors/image_predictor.py`, with optional test-time augmentation (`services/tta_predictor.py`, controlled by an environment variable). `pytorch_loader.py` reads normalization statistics from the checkpoint. `BRAIN_TUMOR_MODEL_ARCH` overrides the architecture when the file holds a bare state_dict.
- `app/main.py` startup: `download_model_if_needed()` fetches the ovarian `model.pkl` from a CDN only when no local copy exists. If `MODEL_PATH` is set explicitly, the download also needs `ALLOW_MODEL_DOWNLOAD=1`. `utils/config.py` resolves `MODEL_PATH` through several fallbacks (env → `/app/app/model/model.pkl` → `/opt/models/model.pkl` → local `app/model/model.pkl`).
- `routes/predict.py` imports an optional `test_case_generator` module from the backend root. That module is not in the repo, so the `/test-case/*` endpoints return 503. The frontend has its own test-case generators in `frontend/src/lib/*test-case-generator.ts`.

### XAI
`app/services/xai/` has tabular explainers (SHAP, LIME, PDP, ICE, ALE) and image variants (`image_*_explainer.py`). `compute_all_xai_explanations` and `compute_all_image_xai_explanations` in `xai/__init__.py` run them. XAI failures never fail a prediction: they come back as `{"error": ...}` inside the `xai` field. Image XAI is CPU-heavy, so environment variables control it: `XAI_ENABLED`, `XAI_PARALLEL` (keep false), `XAI_ESSENTIAL_ONLY`, `XAI_TIMEOUT_SECONDS`, and per-method knobs such as `SHAP_IMAGE_PATCH_SIZE` and `LIME_IMAGE_NUM_SAMPLES` (see `backend/.env.example`). On the frontend, `src/types/xai.ts` describes the response shape and `src/components/xai/` renders it with ECharts and Recharts.

## Deployment notes
- Root `nixpacks.toml` and `.nixpacksignore` build **only the backend**; the Dokploy root directory must be `backend`. See `docs/DOKPLOY_SETUP.md` and `docs/HostGuide.md`.
- Model binaries live in `backend/app/model/` and are committed to the repo. `*.pth` files go through Git LFS (`.gitattributes`).
- Set CORS through `ALLOWED_ORIGINS`, a comma-separated list.

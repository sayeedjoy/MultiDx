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
python retrain_model.py                      # writes app/model/model.pkl locally; upload it to S3 to deploy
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
- `app/schemas/input_schema.py`: Pydantic request models. PCOS and Hepatitis B use field **aliases** equal to the original CSV headers (for example `"Cycle(R/I)"`). Their routes call `model_dump(by_alias=True)`, so their registry feature order uses those raw header strings. Ovarian works the same way: its aliases are the Q-SEAL feature names (`AG`, `BASO%`, `LYM#`, ...) listed in `FEATURE_ORDER` in `app/utils/config.py`.
- `app/services/preprocessing.py` → `ordered_feature_vector`: builds the vector from the registry order and raises `FeatureOrderError` (HTTP 400) when a feature is missing.
- `app/model/predictor.py`: the facade, with lazy per-key loading (`ensure_model_loaded`), `predict` and `warmup` (runs at startup and does not raise). It dispatches to `loaders/` (sklearn or PyTorch) and `predictors/` (tabular or image). It also re-exports underscore-prefixed aliases for backward compatibility. Ovarian and Hepatitis B validate the model's feature count against the registry.
- Model files download into `MODEL_DIR` (default `app/model`; the Docker image sets `/opt/models` so it can be a persistent volume — never mount a volume on `app/model`, which holds code). Model files come from S3, not the repo or the Docker image. Each registry entry names an env var holding a public URL (`OVARIAN_MODEL_URL`, `HEPATITIS_B_MODEL_URL`, `PCOS_MODEL_URL`, `BRAIN_TUMOR_MODEL_URL`). When a file is missing, `ensure_model_loaded` downloads it through `app/model/downloader.py`, which writes to a `.part` file and renames it only when complete. Nothing retrains or replaces a downloaded model at load time. `retrain_model.py` is manual only, and its output has to be uploaded to S3.
- Ovarian is the Q-SEAL ensemble, not an sklearn estimator: a joblib bundle (`ovarian.pkl`) holding an encoder, 5 scalers, 20 PyTorch nets (4 architectures × 5 folds), a logistic-regression meta-learner and a frozen threshold of 0.595. `app/model/qseal.py` loads it (registering itself as `qseal_corrected` for unpickling) and wraps it as `QSealEnsemble`, with sklearn-style `predict`/`predict_proba`, so the tabular predictor and XAI work unchanged. The API takes the 12 features already **encoded** as bin indices (0-2, MCH 0-3), the same form as the held-out test CSV. Class 1 = malignant.
- Brain tumor: `services/image_preprocessing.py` → `predictors/image_predictor.py`, with optional test-time augmentation (`services/tta_predictor.py`, controlled by an environment variable). `pytorch_loader.py` reads normalization statistics from the checkpoint. `BRAIN_TUMOR_MODEL_ARCH` overrides the architecture when the file holds a bare state_dict.
- `app/main.py` startup calls `predictor.warmup()`, which downloads and loads every model. `/health` calls `ensure_model_loaded` too, so a failed download is retried on each health check. For the ovarian model only, `utils/config.py` lets the `MODEL_PATH` env var override the destination path.
- `routes/predict.py` imports an optional `test_case_generator` module from the backend root. That module is not in the repo, so the `/test-case/*` endpoints return 503. The frontend has its own test-case generators in `frontend/src/lib/*test-case-generator.ts`.

### XAI
`app/services/xai/` has tabular explainers (SHAP, LIME, PDP, ICE, ALE) and image variants (`image_*_explainer.py`). `compute_all_xai_explanations` and `compute_all_image_xai_explanations` in `xai/__init__.py` run them. PDP, ICE and ALE do not depend on the request, so they are cached per model and precomputed in a background thread at startup. Tabular SHAP uses KernelExplainer capped by `SHAP_KERNEL_BACKGROUND_SAMPLES` and `SHAP_KERNEL_NSAMPLES`. Routes are plain `def` (not `async def`) so blocking inference runs in FastAPI's threadpool instead of stalling the event loop. XAI failures never fail a prediction: they come back as `{"error": ...}` inside the `xai` field. Image XAI is CPU-heavy, so environment variables control it: `XAI_ENABLED`, `XAI_PARALLEL` (keep false), `XAI_ESSENTIAL_ONLY`, `XAI_TIMEOUT_SECONDS`, and per-method knobs such as `SHAP_IMAGE_PATCH_SIZE` and `LIME_IMAGE_NUM_SAMPLES` (see `backend/.env.example`). On the frontend, `src/types/xai.ts` describes the response shape and `src/components/xai/` renders it with ECharts and Recharts.

## Deployment notes
- Root `nixpacks.toml` and `.nixpacksignore` build **only the backend**; the Dokploy root directory must be `backend`. See `docs/DOKPLOY_SETUP.md` and `docs/HostGuide.md`.
- Model binaries are git-ignored and docker-ignored. The image's health check allows 300s for the first download, because the brain tumor `.pth` is about 110 MB.
- Set CORS through `ALLOWED_ORIGINS`, a comma-separated list.

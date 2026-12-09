# MultiDx — Multi-Disease Clinical AI Prediction System

![MultiDx Feature Image](frontend/public/opengraph.webp)

> **Research & Thesis Notice:** MultiDx is an educational and research clinical AI prototype. It is **not** a certified medical device and must **not** be used for real-world diagnosis or treatment decisions. Always consult licensed healthcare professionals.

Full-stack clinical risk prediction web application combining a **FastAPI** backend with a **Next.js 15** frontend. Supports four medical conditions with interactive **Explainable AI (XAI)** visualizations (**SHAP**, **LIME**, **PDP**, **ICE**, and **ALE**) for both tabular biomarkers and MRI scans.

## Supported Models

| Condition | Input | Model / Stack | Endpoint | Page |
| --- | --- | --- | --- | --- |
| **Ovarian Cancer** | 12 encoded biomarkers (AG, Age, ALB, ALP, AST, BASO%, CA125, GLO, HE4, LYM#, MCH, PLT) | Q-SEAL ensemble: PyTorch + logistic meta-learner (`ovarian.pkl`) | `POST /predict` or `/predict/ovarian` | `/ovarian` |
| **PCOS** | 20 clinical & ultrasound features | scikit-learn (`pcos.pkl`) | `POST /predict/pcos` | `/pcos` |
| **Hepatitis B** | 15 clinical & lab features | scikit-learn (`Hepatitis_B.pkl`) | `POST /predict/hepatitis_b` | `/hepatitis` |
| **Brain Tumor** | MRI scan (JPEG/PNG) | PyTorch / PVTv2-B1 (`model_PTH.pth`) | `POST /predict/brain_tumor` | `/brain-tumor` |

All four models return a prediction, confidence score, and full XAI outputs (tabular feature attribution/dependence curves or patch-based MRI heatmaps). Tabular pages also include built-in positive/negative test case generators.

## Tech Stack

- **Backend:** FastAPI, Python 3.10+ (3.11 in Docker), PyTorch / timm, scikit-learn, SHAP, LIME, Pydantic, Uvicorn
- **Frontend:** Next.js 15 (App Router, React 19), TypeScript, Tailwind CSS v4, shadcn/ui, ECharts, Recharts, React Hook Form

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI entrypoint & startup model warmup
│   │   ├── routes/predict.py      # Prediction, health & model-info endpoints
│   │   ├── schemas/               # Pydantic request/response schemas
│   │   ├── model/                 # Registry, S3 downloader, sklearn/PyTorch loaders & predictors
│   │   ├── services/              # Tabular/image preprocessing, TTA & XAI explainers
│   │   └── utils/config.py        # Feature order & environment configuration
│   ├── Dockerfile & docker-compose.yml
│   ├── requirements.txt
│   └── retrain_model.py           # Manual local retraining script
├── frontend/
│   ├── src/
│   │   ├── app/                   # Pages (/ovarian, /pcos, /hepatitis, /brain-tumor) & /api/predict proxies
│   │   ├── components/            # Disease forms, shared UI, shadcn/ui & XAI visualizations
│   │   ├── lib/                   # Test-case generators, ECharts theme & utilities
│   │   └── types/xai.ts           # XAI response types
│   └── package.json
└── docs/
    ├── DOKPLOY_SETUP.md           # Dokploy self-hosted deployment guide
    └── HostGuide.md               # Multi-platform hosting & troubleshooting guide
```

## Quick Start

### Prerequisites

- **Python 3.10+**
- **Node.js 18+** and **pnpm** (or npm)

> **scikit-learn version note:** Use `scikit-learn>=1.6.0` for local development and `scikit-learn==1.5.1` for server deployment. Pickles saved with one version may not load under the other.

### 1. Backend

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # Configure model S3 URLs and CORS origins
uvicorn app.main:app --reload --port 8000
```

Alternatively, run via Docker from `backend/`: `docker compose up --build`.

### 2. Frontend

```bash
cd frontend
cp .env.example .env              # Set BACKEND_URL=http://localhost:8000
pnpm install
pnpm dev
```

### Local URLs

- **Web App:** `http://localhost:3000` (`/ovarian`, `/pcos`, `/hepatitis`, `/brain-tumor`)
- **API & Swagger Docs:** `http://localhost:8000` and `http://localhost:8000/docs`

## Configuration

See [backend/.env.example](backend/.env.example) and [frontend/.env.example](frontend/.env.example) for all options. Key variables:

- **Backend model URLs:** `OVARIAN_MODEL_URL`, `PCOS_MODEL_URL`, `HEPATITIS_B_MODEL_URL`, `BRAIN_TUMOR_MODEL_URL` — model binaries are excluded from Git (>100 MB) and downloaded automatically into `backend/app/model/` on startup when missing.
- **Backend server & CORS:** `PORT` (default `8000`), `ALLOWED_ORIGINS` (comma-separated frontend URLs).
- **Backend XAI tuning (critical for MRI CPU usage):** `XAI_ENABLED`, `XAI_PARALLEL=false`, `XAI_ESSENTIAL_ONLY`, `XAI_TIMEOUT_SECONDS`, `SHAP_IMAGE_PATCH_SIZE`, `SHAP_IMAGE_STRIDE`, `LIME_IMAGE_NUM_SAMPLES`.
- **Frontend:** `BACKEND_URL` (server-side proxy target), `NEXT_PUBLIC_APP_URL`.

## API Reference

Interactive request/response schemas are available at `/docs` when the backend is running.

| Method & Path | Input | Notes |
| --- | --- | --- |
| `POST /predict` | JSON (12 features) | Alias for `/predict/ovarian` |
| `POST /predict/ovarian` | JSON (12 features) | Ovarian cancer prediction + XAI |
| `POST /predict/pcos` | JSON (20 features) | PCOS prediction + XAI |
| `POST /predict/hepatitis_b` | JSON (15 features) | Hepatitis B prediction + XAI |
| `POST /predict/brain_tumor` | Multipart `file` (JPEG/PNG) | Brain tumor classification (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`) + image XAI |
| `GET /health` | — | Health check (retries missing model downloads) |
| `GET /model-info?model=<key>` | `ovarian` \| `pcos` \| `hepatitis_b` \| `brain_tumor` | Loaded status and feature count |

Pass `?include_xai=false` on prediction endpoints to skip XAI computation for faster responses. The browser calls Next.js proxy routes under `/api/predict/**`, which forward requests to `BACKEND_URL`.

## Deployment

- **Frontend (Vercel / Netlify):** Set root directory to `frontend`, build with `pnpm build`, and configure `BACKEND_URL` and `NEXT_PUBLIC_APP_URL`.
- **Backend (Dokploy / Docker / Railway / Render / Fly.io):** Set root directory to `backend` and use the **Dockerfile** build method (required on Dokploy instead of Nixpacks). Configure the `*_MODEL_URL` S3 environment variables and `ALLOWED_ORIGINS`.

For full step-by-step hosting instructions and troubleshooting, see [docs/DOKPLOY_SETUP.md](docs/DOKPLOY_SETUP.md) and [docs/HostGuide.md](docs/HostGuide.md).

## Adding a New Model

1. Upload the trained artifact and add its URL env var, path, and exact training feature order to `backend/app/model/registry.py`.
2. Define a Pydantic schema in `backend/app/schemas/input_schema.py` and route in `backend/app/routes/predict.py`.
3. Add a Next.js proxy handler in `frontend/src/app/api/predict/`, a disease page, and form components.

## License

For educational and research purposes only.

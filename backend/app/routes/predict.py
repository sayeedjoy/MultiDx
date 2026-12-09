"""Prediction and health endpoints."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.model import predictor
from app.model.registry import MODEL_REGISTRY
from app.schemas.input_schema import (
    BRAIN_TUMOR_CLASSES,
    HealthResponse,
    HepatitisBRequest,
    PcosRequest,
    PredictionRequest,
    PredictionResponse,
)
from app.services import image_preprocessing
from app.services.preprocessing import request_to_features
from app.services.xai import compute_all_xai_explanations, compute_all_image_xai_explanations
from app.utils.config import FeatureOrderError

logger = logging.getLogger(__name__)

# Add backend root to path to import test_case_generator
backend_root = Path(__file__).resolve().parent.parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# Try to import test_case_generator, but make it optional
try:
    from test_case_generator import generate_negative_cases, generate_positive_cases
    TEST_CASE_GENERATOR_AVAILABLE = True
except ImportError:
    logger.warning("test_case_generator not found. Test case endpoints will be disabled.")
    TEST_CASE_GENERATOR_AVAILABLE = False
    # Create dummy functions to avoid errors
    def generate_negative_cases(*args, **kwargs):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Test case generator not available"
        )
    def generate_positive_cases(*args, **kwargs):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Test case generator not available"
        )

# Routes are plain `def`, not `async def`: inference and XAI are blocking and take
# seconds, so FastAPI must run them in its threadpool. An `async def` route would
# block the event loop and stall every other request, including /health.
router = APIRouter(tags=["prediction"])


def _predict_with_model(payload, model_key: str, feature_order: list[str], include_xai: bool = True) -> PredictionResponse:
    """Shared prediction handler across models."""
    try:
        features = request_to_features(payload, feature_order)
    except FeatureOrderError as exc:
        logger.warning("Invalid feature payload for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Unexpected error during feature preprocessing for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Feature preprocessing failed: {str(exc)}"
        )

    try:
        predictor.ensure_model_loaded(model_key)
    except FileNotFoundError as exc:
        logger.error("Model file missing for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model file not found: {str(exc)}"
        )
    except Exception as exc:
        logger.error("Error loading model %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to load model: {str(exc)}"
        )

    try:
        result = predictor.predict(features, model_key=model_key)
    except FileNotFoundError as exc:
        logger.error("Model file missing during prediction for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model file not found: {str(exc)}"
        )
    except RuntimeError as exc:
        logger.error("Model not loaded for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model not loaded: {str(exc)}"
        )
    except ValueError as exc:
        logger.error("Model inference failed for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference error: {str(exc)}"
        )
    except Exception as exc:
        logger.error("Unexpected error during prediction for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}"
        )

    # Compute XAI explanations if requested
    xai_explanations = None
    if include_xai:
        try:
            logger.info("Computing XAI explanations for %s", model_key)
            xai_explanations = compute_all_xai_explanations(model_key, features)
            # Convert to dict for JSON serialization
            xai_explanations = {
                "shap": xai_explanations["shap"],
                "lime": xai_explanations["lime"],
                "pdp_1d": xai_explanations["pdp_1d"],
                "ice_1d": xai_explanations["ice_1d"],
                "ale_1d": xai_explanations["ale_1d"],
            }
        except Exception as exc:
            logger.warning("Failed to compute XAI explanations for %s: %s", model_key, exc, exc_info=True)
            # Don't fail the prediction if XAI fails, just log it
            xai_explanations = {"error": f"XAI computation failed: {str(exc)}"}

    try:
        return PredictionResponse(
            prediction=result.prediction,
            confidence=result.confidence,
            xai=xai_explanations
        )
    except Exception as exc:
        logger.error("Error creating response for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create response: {str(exc)}"
        )


@router.post("/predict", response_model=PredictionResponse)
def predict_endpoint(
    payload: PredictionRequest,
    include_xai: bool = True
) -> PredictionResponse:
    """Validate input, run inference, and return the ovarian model output."""
    config = MODEL_REGISTRY["ovarian"]
    try:
        # by_alias=True so keys match the model's feature names (e.g. "BASO%")
        data = payload.model_dump(by_alias=True)
        return _predict_with_model(data, "ovarian", config.feature_order, include_xai=include_xai)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Unexpected error in predict endpoint: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {str(exc)}"
        )


@router.post("/predict/ovarian", response_model=PredictionResponse)
def predict_ovarian(
    payload: PredictionRequest,
    include_xai: bool = True
) -> PredictionResponse:
    """Prediction endpoint for ovarian model (alias of /predict)."""
    config = MODEL_REGISTRY["ovarian"]
    return _predict_with_model(payload.model_dump(by_alias=True), "ovarian", config.feature_order, include_xai=include_xai)


@router.post("/predict/hepatitis_b", response_model=PredictionResponse)
def predict_hepatitis_b(
    payload: HepatitisBRequest,
    include_xai: bool = True
) -> PredictionResponse:
    """Prediction endpoint for hepatitis B model."""
    config = MODEL_REGISTRY["hepatitis_b"]
    # Use by_alias=True so payload keys match the CSV headers
    return _predict_with_model(payload.model_dump(by_alias=True), "hepatitis_b", config.feature_order, include_xai=include_xai)


@router.post("/predict/pcos", response_model=PredictionResponse)
def predict_pcos(
    payload: PcosRequest,
    include_xai: bool = True
) -> PredictionResponse:
    """Prediction endpoint for PCOS model."""
    config = MODEL_REGISTRY["pcos"]
    # Use by_alias=True so the payload keys match the original CSV headers
    return _predict_with_model(payload.model_dump(by_alias=True), "pcos", config.feature_order, include_xai=include_xai)


@router.post("/predict/brain_tumor", response_model=PredictionResponse)
def predict_brain_tumor(
    file: UploadFile = File(...),
    include_xai: bool = True
) -> PredictionResponse:
    """Prediction endpoint for brain tumor model (image-based)."""
    model_key = "brain_tumor"
    
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/jpg", "image/png"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Expected JPEG or PNG, got {file.content_type}"
        )
    
    # Read image bytes
    try:
        image_bytes = file.file.read()
        if len(image_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file provided"
            )
        # Limit file size to 10MB
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File too large. Maximum size is 10MB"
            )
    except Exception as exc:
        logger.error("Error reading image file: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read image file: {str(exc)}"
        )
    
    # Preprocess image
    try:
        image_tensor = image_preprocessing.preprocess_brain_mri_image(image_bytes)
    except Exception as exc:
        logger.error("Error preprocessing image: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image preprocessing failed: {str(exc)}"
        )
    
    # Load model
    try:
        predictor.ensure_model_loaded(model_key)
    except FileNotFoundError as exc:
        logger.error("Model file missing for %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model file not found: {str(exc)}"
        )
    except Exception as exc:
        logger.error("Error loading model %s: %s", model_key, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to load model: {str(exc)}"
        )
    
    # Run prediction
    try:
        result = predictor.predict_image(image_tensor, model_key=model_key)
    except Exception as exc:
        logger.error("Error during brain tumor prediction: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}"
        )
    
    # Map prediction index to class name
    prediction_idx = int(result.prediction)
    if 0 <= prediction_idx < len(BRAIN_TUMOR_CLASSES):
        prediction_class = BRAIN_TUMOR_CLASSES[prediction_idx]
    else:
        logger.warning("Invalid prediction index %d, using index as-is", prediction_idx)
        prediction_class = prediction_idx
    
    # Get per-class probabilities from the predictor
    all_probabilities = None
    try:
        from app.model.predictors.image_predictor import get_last_probabilities
        probs = get_last_probabilities(model_key)
        if probs and len(probs) == len(BRAIN_TUMOR_CLASSES):
            all_probabilities = {
                BRAIN_TUMOR_CLASSES[i]: round(prob, 4)
                for i, prob in enumerate(probs)
            }
    except Exception as exc:
        logger.debug("Could not retrieve per-class probabilities: %s", exc)
    
    # Compute XAI explanations if requested
    xai_explanations = None
    if include_xai:
        try:
            logger.info("Computing XAI explanations for %s", model_key)
            xai_explanations = compute_all_image_xai_explanations(model_key, image_tensor)
            # Convert to dict for JSON serialization
            xai_explanations = {
                "shap": xai_explanations["shap"],
                "lime": xai_explanations["lime"],
                "pdp_1d": xai_explanations["pdp_1d"],
                "ice_1d": xai_explanations["ice_1d"],
                "ale_1d": xai_explanations["ale_1d"],
            }
        except Exception as exc:
            logger.warning("Failed to compute XAI explanations for %s: %s", model_key, exc, exc_info=True)
            # Don't fail the prediction if XAI fails, just log it
            xai_explanations = {"error": f"XAI computation failed: {str(exc)}"}
    
    return PredictionResponse(
        prediction=prediction_class,  # Return class name as string
        confidence=result.confidence,
        all_probabilities=all_probabilities,
        xai=xai_explanations
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Lightweight readiness probe for cloud health checks.
    
    Returns OK if at least one model is loadable, with details about all models.
    This makes the endpoint more robust for partial deployments.
    """
    models_status = {}
    any_model_loaded = False
    
    for model_key in MODEL_REGISTRY.keys():
        try:
            predictor.ensure_model_loaded(model_key)
            models_status[model_key] = "ok"
            any_model_loaded = True
        except FileNotFoundError:
            models_status[model_key] = "model_file_missing"
        except Exception as exc:
            models_status[model_key] = f"error: {str(exc)[:100]}"
    
    if not any_model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "message": "No models available",
                "models": models_status
            },
        )

    return HealthResponse(status="ok")


@router.get("/model-info")
def model_info(model: str | None = None) -> dict:
    """
    Operational debug endpoint: shows which model path is used and feature counts.
    """
    model_key = model or "ovarian"
    if model_key not in MODEL_REGISTRY:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unknown model: {model_key}")
    try:
        predictor.ensure_model_loaded(model_key)
    except Exception:
        # Still return useful info even if model didn't load
        return predictor.get_model_info(model_key)
    return predictor.get_model_info(model_key)


@router.get("/test-case/negative")
def get_negative_test_case() -> dict:
    """
    Generate a single negative (normal/healthy) test case.
    
    Returns a JSON object with all 12 biomarker features in clinically
    realistic normal ranges. This can be used to auto-fill the prediction form
    for testing normal cases.
    """
    try:
        test_case = generate_negative_cases(n=1, random_state=None)
        return test_case
    except Exception as exc:
        logger.error("Failed to generate negative test case: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate test case: {str(exc)}",
        )


@router.get("/test-case/positive")
def get_positive_test_case() -> dict:
    """
    Generate a single positive (ovarian cancer) test case.
    
    Returns a JSON object with all 12 biomarker features showing patterns
    characteristic of ovarian cancer (elevated CA125, HE4, etc.). This can be
    used to auto-fill the prediction form for testing cancer cases.
    """
    try:
        test_case = generate_positive_cases(n=1, random_state=None)
        return test_case
    except Exception as exc:
        logger.error("Failed to generate positive test case: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate test case: {str(exc)}",
        )



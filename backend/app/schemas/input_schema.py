"""Pydantic schemas shared across the API."""

from typing import Any, Union

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Ovarian (Q-SEAL) payload: the 12 selected features, already encoded.

    Each value is the bin index produced by the model's train-fitted encoder
    (0-2, or 0-3 for MCH), the same representation as the held-out test CSV.
    Aliases are the bundle's feature names; routes dump with by_alias=True.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    ag: float = Field(..., alias="AG", description="Albumin/globulin ratio (encoded bin)")
    age: float = Field(..., alias="Age", description="Age (encoded bin)")
    alb: float = Field(..., alias="ALB", description="Albumin (encoded bin)")
    alp: float = Field(..., alias="ALP", description="Alkaline phosphatase (encoded bin)")
    ast: float = Field(..., alias="AST", description="Aspartate aminotransferase (encoded bin)")
    baso_pct: float = Field(..., alias="BASO%", description="Basophil percentage (encoded bin)")
    ca125: float = Field(..., alias="CA125", description="Cancer antigen 125 (encoded bin)")
    glo: float = Field(..., alias="GLO", description="Globulin (encoded bin)")
    he4: float = Field(..., alias="HE4", description="Human epididymis protein 4 (encoded bin)")
    lym_abs: float = Field(..., alias="LYM#", description="Lymphocyte absolute count (encoded bin)")
    mch: float = Field(..., alias="MCH", description="Mean corpuscular hemoglobin (encoded bin, 0-3)")
    plt: float = Field(..., alias="PLT", description="Platelet count (encoded bin)")


class PredictionResponse(BaseModel):
    """Response body returned by the /predict endpoint."""

    prediction: Union[int, float, str]  # str for brain tumor class names
    confidence: float | None = None
    all_probabilities: dict[str, float] | None = None  # Per-class probabilities for brain tumor
    xai: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Simple health check payload."""

    status: str


class HepatitisBRequest(BaseModel):
    """Payload for the hepatitis B model (15 features, ordered to match training columns)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    age: float = Field(..., alias="Age", description="Age in years")
    sex: float = Field(..., alias="Sex", description="Sex (encoded numeric)")
    fatigue: float = Field(..., alias="Fatigue", description="Fatigue indicator")
    malaise: float = Field(..., alias="Malaise", description="Malaise indicator")
    liver_big: float = Field(..., alias="Liver_big", description="Liver enlargement indicator")
    spleen_palpable: float = Field(..., alias="Spleen_palpable", description="Palpable spleen indicator")
    spiders: float = Field(..., alias="Spiders", description="Spider angioma indicator")
    ascites: float = Field(..., alias="Ascites", description="Ascites indicator")
    varices: float = Field(..., alias="Varices", description="Varices indicator")
    bilirubin: float = Field(..., alias="Bilirubin", description="Bilirubin level")
    alk_phosphate: float = Field(..., alias="Alk_phosphate", description="Alkaline phosphatase")
    sgot: float = Field(..., alias="Sgot", description="SGOT level")
    albumin: float = Field(..., alias="Albumin", description="Serum albumin level")
    protime: float = Field(..., alias="Protime", description="Prothrombin time")
    histology: float = Field(..., alias="Histology", description="Histology indicator")


class PcosRequest(BaseModel):
    """Payload for the PCOS model."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    marriage_status_years: float = Field(..., alias="Marraige Status (Yrs)", description="Years married")
    cycle_regular_irregular: float = Field(..., alias="Cycle(R/I)", description="Cycle regularity encoded")
    pulse_rate_bpm: float = Field(..., alias="Pulse rate(bpm)", description="Pulse rate")
    fsh_miu_ml: float = Field(..., alias="FSH(mIU/mL)", description="FSH level")
    age_years: float = Field(..., alias="Age (yrs)", description="Age in years")
    follicle_no_left: float = Field(..., alias="Follicle No. (L)", description="Follicle count left")
    bmi: float = Field(..., alias="BMI", description="Body Mass Index")
    skin_darkening_yn: float = Field(..., alias="Skin darkening (Y/N)", description="Skin darkening indicator")
    ii_beta_hcg_miu_ml: float = Field(..., alias="II beta-HCG(mIU/mL)", description="II beta-HCG level")
    bp_diastolic_mmhg: float = Field(..., alias="BP _Diastolic (mmHg)", description="Diastolic BP")
    hair_growth_yn: float = Field(..., alias="hair growth(Y/N)", description="Hair growth indicator")
    avg_f_size_left_mm: float = Field(..., alias="Avg. F size (L) (mm)", description="Average follicle size left")
    avg_f_size_right_mm: float = Field(..., alias="Avg. F size (R) (mm)", description="Average follicle size right")
    waist_hip_ratio: float = Field(..., alias="Waist:Hip Ratio", description="Waist-to-hip ratio")
    weight_kg: float = Field(..., alias="Weight (Kg)", description="Weight in kg")
    weight_gain_yn: float = Field(..., alias="Weight gain(Y/N)", description="Weight gain indicator")
    lh_miu_ml: float = Field(..., alias="LH(mIU/mL)", description="LH level")
    follicle_no_right: float = Field(..., alias="Follicle No. (R)", description="Follicle count right")
    hip_inch: float = Field(..., alias="Hip(inch)", description="Hip in inches")
    waist_inch: float = Field(..., alias="Waist(inch)", description="Waist in inches")


# XAI Explanation Schemas
class SHAPContribution(BaseModel):
    """SHAP contribution for a single feature."""

    feature: str
    value: float
    shap_value: float


class SHAPExplanation(BaseModel):
    """SHAP explanation response."""

    base_value: float | None = None
    contributions: list[SHAPContribution]
    prediction: float | None = None
    error: str | None = None


class LIMEFeatureImportance(BaseModel):
    """LIME feature importance for a single feature."""

    feature: str
    importance: float


class LIMEExplanation(BaseModel):
    """LIME explanation response."""

    feature_importance: list[LIMEFeatureImportance]
    prediction: float | None = None
    error: str | None = None


class PDP1DPlot(BaseModel):
    """1D Partial Dependence Plot data."""

    feature: str
    feature_index: int
    grid_values: list[float]
    predictions: list[float]


class PDP1DResponse(BaseModel):
    """1D PDP response."""

    pdp_plots: list[PDP1DPlot]
    error: str | None = None


class ICE1DCurve(BaseModel):
    """Individual curve in ICE plot."""

    sample_index: int
    predictions: list[float]


class ICE1DPlot(BaseModel):
    """1D Individual Conditional Expectation plot data."""

    feature: str
    feature_index: int
    grid_values: list[float]
    curves: list[ICE1DCurve]


class ICE1DResponse(BaseModel):
    """1D ICE response."""

    ice_plots: list[ICE1DPlot]
    error: str | None = None


class ALE1DPlot(BaseModel):
    """1D Accumulated Local Effects plot data."""

    feature: str
    feature_index: int
    bin_centers: list[float]
    ale_values: list[float]


class ALE1DResponse(BaseModel):
    """1D ALE response."""

    ale_plots: list[ALE1DPlot]
    error: str | None = None


class XAIResponse(BaseModel):
    """Combined XAI explanations response."""

    shap: SHAPExplanation | dict[str, Any]
    lime: LIMEExplanation | dict[str, Any]
    pdp_1d: PDP1DResponse | dict[str, Any]
    ice_1d: ICE1DResponse | dict[str, Any]
    ale_1d: ALE1DResponse | dict[str, Any]


# Brain Tumor Classification Classes
BRAIN_TUMOR_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
"""Class mapping for brain tumor model: 0=glioma, 1=meningioma, 2=notumor, 3=pituitary"""

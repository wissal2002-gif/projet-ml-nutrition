"""FastAPI service for the experimental reduced-feature classifier."""

import io
import logging
from pathlib import Path

import joblib
import numpy as np
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

try:
    from .schemas import FoodInput, HealthResponse, ModelInfo, PredictionResponse
except ImportError:
    from schemas import FoodInput, HealthResponse, ModelInfo, PredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

_FILE_PATH = Path(__file__).resolve()
_MODEL_CANDIDATES = (
    _FILE_PATH.parents[2] / "reports" / "reduced_feature_model.joblib",
    _FILE_PATH.parents[1] / "reports" / "reduced_feature_model.joblib",
)
MODEL_PATH = next(
    (candidate for candidate in _MODEL_CANDIDATES if candidate.is_file()),
    _MODEL_CANDIDATES[0],
)
model_data: dict = {}
model = None
threshold = 0.5
FEATURES = [
    "fat_g",
    "saturated_fat_g",
    "salt_g",
    "additives_count",
    "is_organic",
    "category",
]
TARGET_NOTE = (
    "La classe indique si le modèle associe ces caractéristiques à l'étiquette créée "
    "par la règle nutritionnelle. Le score n'est ni une mesure de glycémie ni une "
    "estimation du risque de diabète."
)

try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["pipeline"]
    threshold = float(model_data["threshold"])
    FEATURES = list(model_data["features"])
    log.info("Experimental model loaded from %s", MODEL_PATH)
except Exception:
    log.exception("Unable to load experimental model from %s", MODEL_PATH)

app = FastAPI(
    title="DiabetAlert — classification d'un risque glycémique synthétique",
    description=(
        "Prototype expérimental utilisant des variables sans fuite directe de la règle. "
        "La cible reste synthétique: les résultats ne sont pas médicaux."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

NUMERIC_FEATURES = [
    "fat_g",
    "saturated_fat_g",
    "salt_g",
    "additives_count",
    "is_organic",
]
NUMERIC_RANGES = {
    "fat_g": (0, 100),
    "saturated_fat_g": (0, 100),
    "salt_g": (0, 50),
    "additives_count": (0, 50),
    "is_organic": (0, 1),
}


def predict_rows(rows: pd.DataFrame) -> tuple[list[int], list[float]]:
    """Predict the synthetic target for rows containing the model inputs."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle expérimental non disponible")

    missing = set(FEATURES).difference(rows.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Colonnes manquantes : {', '.join(sorted(missing))}",
        )

    model_input = rows.loc[:, FEATURES].copy()
    for column in NUMERIC_FEATURES:
        converted = pd.to_numeric(model_input[column], errors="coerce")
        invalid = model_input[column].notna() & converted.isna()
        if invalid.any():
            raise HTTPException(
                status_code=400,
                detail=f"Valeurs numériques invalides dans la colonne {column}",
            )
        finite_values = converted.dropna().to_numpy(dtype=float)
        if not np.isfinite(finite_values).all():
            raise HTTPException(
                status_code=400,
                detail=f"Valeurs non finies dans la colonne {column}",
            )
        lower, upper = NUMERIC_RANGES[column]
        if not converted.dropna().between(lower, upper).all():
            raise HTTPException(
                status_code=400,
                detail=f"Valeurs hors limites dans la colonne {column}",
            )
        model_input[column] = converted

    organic_values = model_input["is_organic"].dropna()
    if not organic_values.isin([0, 1]).all():
        raise HTTPException(status_code=400, detail="is_organic doit valoir 0 ou 1")

    try:
        probabilities = model.predict_proba(model_input)[:, 1]
    except (TypeError, ValueError) as exc:
        log.warning("Invalid model input: %s", exc)
        raise HTTPException(status_code=400, detail="Entrées invalides pour le modèle") from exc

    predictions = (probabilities >= threshold).astype(int).tolist()
    return predictions, [round(float(value), 4) for value in probabilities]


@app.get("/", tags=["Info"])
async def root() -> dict:
    return {
        "message": "DiabetAlert — prototype expérimental",
        "description": TARGET_NOTE,
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok" if model is not None else "degraded",
        model_loaded=model is not None,
        version="2.0.0",
    )


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info() -> ModelInfo:
    if not model_data:
        raise HTTPException(status_code=503, detail="Modèle expérimental non chargé")

    evaluation = model_data["evaluation"]
    return ModelInfo(
        model_type=model_data["model_type"],
        version=model_data["version"],
        training_date=model_data["training_date"],
        threshold=threshold,
        f1_test=float(evaluation["f1"]),
        recall_test=float(evaluation["recall"]),
        precision_test=float(evaluation["precision"]),
        pr_auc_test=float(evaluation["pr_auc"]),
        n_features=len(FEATURES),
        features=FEATURES,
        target_note=TARGET_NOTE,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(food: FoodInput) -> PredictionResponse:
    predictions, probabilities = predict_rows(pd.DataFrame([food.model_dump()]))
    prediction = predictions[0]
    return PredictionResponse(
        prediction=prediction,
        prediction_label=(
            "Classe synthétique 1" if prediction else "Classe synthétique 0"
        ),
        probability=probabilities[0],
        threshold=round(threshold, 4),
        target_note=TARGET_NOTE,
    )


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(file: UploadFile = File(...)) -> StreamingResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Le fichier doit être un CSV")
    try:
        contents = await file.read()
        frame = pd.read_csv(io.BytesIO(contents), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Fichier CSV invalide") from exc

    if frame.empty:
        raise HTTPException(status_code=400, detail="Le CSV ne contient aucune ligne")

    predictions, probabilities = predict_rows(frame)
    frame["synthetic_class"] = predictions
    frame["class1_probability"] = probabilities
    frame["synthetic_class_label"] = [
        "Classe synthétique 1" if prediction else "Classe synthétique 0"
        for prediction in predictions
    ]
    frame["target_note"] = TARGET_NOTE

    output = io.StringIO()
    frame.to_csv(output, index=False)
    at_risk_count = sum(predictions)
    log.info(
        "Batch classified: %s/%s rows as synthetic class 1",
        at_risk_count,
        len(frame),
    )
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="predictions_{Path(file.filename).name}"'
        },
    )

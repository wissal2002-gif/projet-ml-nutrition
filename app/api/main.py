"""
main.py
=======
API REST FastAPI pour la prédiction du risque diabétique d'un aliment.

Endpoints :
    GET  /           → Page d'accueil
    GET  /health     → Vérification opérationnelle
    GET  /model/info → Métadonnées du modèle
    POST /predict    → Prédiction unitaire
    POST /predict/batch → Prédiction par lot (CSV)

Auteur  : Wissal & Imane
Date    : 2025-2026
Version : 1.0
"""

import io
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

try:
    from .schemas import (
        FoodInput, PredictionResponse, BatchPredictionResponse,
        ModelInfo, HealthResponse
    )
except ImportError:
    from schemas import (
        FoodInput, PredictionResponse, BatchPredictionResponse,
        ModelInfo, HealthResponse
    )

# ─────────────────────────────────────────────
# CONFIGURATION LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CHARGEMENT DU MODÈLE (une seule fois au démarrage)
# ─────────────────────────────────────────────
_FILE_PATH = Path(__file__).resolve()
MODEL_PATH = _FILE_PATH.parents[2] / "models" / "final_model.joblib"
if not MODEL_PATH.exists():
    MODEL_PATH = _FILE_PATH.parents[1] / "models" / "final_model.joblib"

model_info_data: dict = {}
model = None
threshold = 0.5

try:
    model_info_data = joblib.load(MODEL_PATH)
    model     = model_info_data["model"]
    threshold = model_info_data.get("threshold", 0.5)
    log.info(f"✅ Modèle chargé depuis {MODEL_PATH}")
    log.info(f"   Seuil de décision : {threshold:.2f}")
except Exception as e:
    log.error(f"❌ Impossible de charger le modèle : {e}")

# ─────────────────────────────────────────────
# FEATURES ATTENDUES PAR LE MODÈLE
# ─────────────────────────────────────────────
FEATURES = [
    'energy_kcal', 'carbohydrates_g', 'sugars_g', 'fat_g',
    'saturated_fat_g', 'proteins_g', 'salt_g', 'fiber_g',
    'glycemic_load', 'sugar_fiber_ratio', 'additives_count',
    'carb_protein_ratio', 'nova_group', 'nutriscore_numeric',
    'sugar_category'
]

SUGAR_CATEGORY_MAP = {'faible': 0, 'modere': 1, 'eleve': 2, 'tres_eleve': 3}

# ─────────────────────────────────────────────
# APPLICATION FASTAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="🍎 API Risque Diabétique Alimentaire",
    description=(
        "API de prédiction du risque glycémique d'un aliment pour les personnes diabétiques. "
        "Basée sur un modèle Random Forest entraîné sur 11 970 aliments (OFF + USDA). "
        "Seuil de décision optimisé selon la matrice de coût ADA."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — permet à Streamlit de communiquer avec FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────

def engineer_features(data: dict) -> np.ndarray:
    """
    Calcule les features dérivées si non fournies
    et retourne le vecteur de features prêt pour le modèle.
    """
    sugars    = data.get("sugars_g", 0)
    carbs     = data.get("carbohydrates_g", 0)
    fiber     = data.get("fiber_g", 0)
    proteins  = data.get("proteins_g", 0)

    # Features dérivées
    glycemic_load    = data.get("glycemic_load")    or (sugars * carbs / 100)
    sugar_fiber_ratio = data.get("sugar_fiber_ratio") or (sugars / (fiber + 1))
    carb_protein_ratio = data.get("carb_protein_ratio") or (carbs / (proteins + 1))

    # sugar_category
    if data.get("sugar_category"):
        sc = SUGAR_CATEGORY_MAP.get(data["sugar_category"], 1)
    else:
        if sugars <= 5:    sc = 0
        elif sugars <= 10: sc = 1
        elif sugars <= 22: sc = 2
        else:              sc = 3

    row = [
        data.get("energy_kcal", 0),
        carbs,
        sugars,
        data.get("fat_g", 0),
        data.get("saturated_fat_g", 0),
        proteins,
        data.get("salt_g", 0),
        fiber,
        glycemic_load,
        sugar_fiber_ratio,
        data.get("additives_count", 0),
        carb_protein_ratio,
        data.get("nova_group", 2),
        data.get("nutriscore_numeric", 3),
        sc
    ]
    return np.array(row).reshape(1, -1)


def get_confidence(proba: float, thresh: float) -> str:
    """Retourne le niveau de confiance de la prédiction."""
    distance = abs(proba - thresh)
    if distance > 0.3:   return "high"
    elif distance > 0.1: return "medium"
    else:                return "low"


def get_risk_level(proba: float) -> str:
    """Retourne le niveau de risque détaillé."""
    if proba < 0.2:   return "Très faible"
    elif proba < 0.4: return "Faible"
    elif proba < 0.6: return "Modéré"
    elif proba < 0.8: return "Élevé"
    else:             return "Très élevé"


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/", tags=["Info"])
async def root() -> dict:
    """Page d'accueil avec informations sur l'API."""
    return {
        "message": "🍎 API Prédiction Risque Diabétique Alimentaire",
        "version": "1.0.0",
        "description": "Prédit si un aliment est à risque pour les personnes diabétiques",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "GET  /health":        "Vérification opérationnelle",
            "GET  /model/info":    "Métadonnées du modèle",
            "POST /predict":       "Prédiction unitaire",
            "POST /predict/batch": "Prédiction par lot (CSV)"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health_check() -> HealthResponse:
    """Vérifie que l'API et le modèle sont opérationnels."""
    model_ok = model is not None
    log.info(f"Health check → model_loaded={model_ok}")
    return HealthResponse(
        status="ok" if model_ok else "degraded",
        model_loaded=model_ok,
        version="1.0.0"
    )


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info() -> ModelInfo:
    """Retourne les métadonnées du modèle."""
    if not model_info_data:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    eval_data = model_info_data.get("evaluation", {})
    return ModelInfo(
        model_type="RandomForestClassifier",
        version="1.0.0",
        training_date="2026-05",
        threshold=float(threshold),
        f1_test=eval_data.get("f1_test", 0.0),
        recall_test=eval_data.get("recall_test", 0.0),
        precision_test=eval_data.get("precision_test", 0.0),
        pr_auc_test=eval_data.get("pr_auc_test", 0.0),
        n_features=len(FEATURES),
        features=FEATURES
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(food: FoodInput) -> PredictionResponse:
    """
    Prédiction unitaire du risque diabétique d'un aliment.

    Retourne :
    - prediction : 0 (non risque) ou 1 (à risque)
    - probability : probabilité d'être à risque
    - threshold : seuil de décision utilisé
    - confidence : high / medium / low
    - risk_level : Très faible / Faible / Modéré / Élevé / Très élevé
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible")

    log.info(f"[PREDICT] sugars={food.sugars_g}g | carbs={food.carbohydrates_g}g | nova={food.nova_group}")

    try:
        X = engineer_features(food.model_dump())
        proba = float(model.predict_proba(X)[0][1])
        pred  = int(proba >= threshold)

        label      = "À risque diabétique 🔴" if pred == 1 else "Non à risque ✅"
        confidence = get_confidence(proba, threshold)
        risk_level = get_risk_level(proba)

        log.info(f"[PREDICT] → proba={proba:.3f} | pred={pred} | conf={confidence}")

        return PredictionResponse(
            prediction=pred,
            prediction_label=label,
            probability=round(proba, 4),
            threshold=round(threshold, 2),
            confidence=confidence,
            risk_level=risk_level
        )

    except Exception as e:
        log.error(f"[PREDICT] Erreur : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(file: UploadFile = File(...)):
    """
    Prédiction par lot depuis un fichier CSV.

    Le CSV doit contenir les colonnes nutritionnelles.
    Retourne un CSV enrichi des prédictions.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible")

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Le fichier doit être un CSV")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        log.info(f"[BATCH] Fichier reçu : {len(df)} lignes")

        predictions, probabilities, labels = [], [], []

        for _, row in df.iterrows():
            try:
                X = engineer_features(row.to_dict())
                proba = float(model.predict_proba(X)[0][1])
                pred  = int(proba >= threshold)
                predictions.append(pred)
                probabilities.append(round(proba, 4))
                labels.append("À risque" if pred == 1 else "Non risque")
            except Exception:
                predictions.append(-1)
                probabilities.append(-1.0)
                labels.append("Erreur")

        df["diabetic_risk"]       = predictions
        df["risk_probability"]    = probabilities
        df["risk_label"]          = labels

        # Retourner CSV enrichi
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)

        at_risk = sum(1 for p in predictions if p == 1)
        log.info(f"[BATCH] Résultat : {at_risk}/{len(df)} aliments à risque")

        return StreamingResponse(
            io.BytesIO(output.getvalue().encode()),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=predictions_{file.filename}"}
        )

    except Exception as e:
        log.error(f"[BATCH] Erreur : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur traitement batch : {str(e)}")

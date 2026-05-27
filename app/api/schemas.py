"""
schemas.py
==========
Schémas Pydantic pour la validation des entrées/sorties de l'API.
Basé sur les 15 features du modèle Random Forest tuné.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional


class FoodInput(BaseModel):
    """
    Schéma de validation pour une prédiction unitaire.
    Toutes les valeurs nutritionnelles sont pour 100g de produit.
    """

    # ── Macronutriments ──────────────────────────────────────────
    energy_kcal: float = Field(
        ..., ge=0, le=900,
        description="Énergie (kcal/100g)",
        example=250.0
    )
    carbohydrates_g: float = Field(
        ..., ge=0, le=100,
        description="Glucides totaux (g/100g)",
        example=30.0
    )
    sugars_g: float = Field(
        ..., ge=0, le=100,
        description="Sucres simples (g/100g)",
        example=15.0
    )
    fat_g: float = Field(
        ..., ge=0, le=100,
        description="Lipides totaux (g/100g)",
        example=10.0
    )
    saturated_fat_g: float = Field(
        ..., ge=0, le=100,
        description="Graisses saturées (g/100g)",
        example=3.0
    )
    proteins_g: float = Field(
        ..., ge=0, le=100,
        description="Protéines (g/100g)",
        example=5.0
    )
    salt_g: float = Field(
        ..., ge=0, le=50,
        description="Sel (g/100g)",
        example=0.5
    )
    fiber_g: float = Field(
        ..., ge=0, le=50,
        description="Fibres alimentaires (g/100g)",
        example=2.0
    )

    # ── Variables catégorielles ──────────────────────────────────
    nova_group: float = Field(
        ..., ge=1, le=4,
        description="Nova Group : degré de transformation (1=non transformé, 4=ultra-transformé)",
        example=3.0
    )
    nutriscore_numeric: int = Field(
        ..., ge=1, le=5,
        description="Nutri-Score encodé (1=A, 2=B, 3=C, 4=D, 5=E)",
        example=3
    )
    additives_count: int = Field(
        ..., ge=0, le=50,
        description="Nombre d'additifs alimentaires",
        example=2
    )

    # ── Features dérivées (calculées automatiquement si non fournies) ──
    glycemic_load: Optional[float] = Field(
        None, ge=0,
        description="Charge glycémique (calculée automatiquement si absent)",
        example=None
    )
    sugar_fiber_ratio: Optional[float] = Field(
        None, ge=0,
        description="Ratio sucres/fibres (calculé automatiquement si absent)",
        example=None
    )
    carb_protein_ratio: Optional[float] = Field(
        None, ge=0,
        description="Ratio glucides/protéines (calculé automatiquement si absent)",
        example=None
    )
    sugar_category: Optional[str] = Field(
        None,
        description="Catégorie sucres ADA (calculée automatiquement si absente)",
        example=None
    )

    @field_validator('sugars_g')
    @classmethod
    def sugars_not_exceed_carbs(cls, v, info):
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "energy_kcal": 450.0,
                "carbohydrates_g": 65.0,
                "sugars_g": 35.0,
                "fat_g": 15.0,
                "saturated_fat_g": 5.0,
                "proteins_g": 6.0,
                "salt_g": 0.8,
                "fiber_g": 1.5,
                "nova_group": 4.0,
                "nutriscore_numeric": 4,
                "additives_count": 8
            }
        }


class PredictionResponse(BaseModel):
    """Réponse de l'endpoint /predict"""
    prediction:       int   = Field(..., description="0=Non risque | 1=À risque diabétique")
    prediction_label: str   = Field(..., description="Label lisible de la prédiction")
    probability:      float = Field(..., description="Probabilité d'être à risque (classe 1)")
    threshold:        float = Field(..., description="Seuil de décision utilisé")
    confidence:       str   = Field(..., description="Niveau de confiance : high/medium/low")
    risk_level:       str   = Field(..., description="Niveau de risque détaillé")


class BatchPredictionResponse(BaseModel):
    """Réponse de l'endpoint /predict/batch"""
    total_items:    int   = Field(..., description="Nombre total d'aliments analysés")
    at_risk_count:  int   = Field(..., description="Nombre d'aliments à risque")
    at_risk_ratio:  float = Field(..., description="Proportion d'aliments à risque (%)")
    predictions:    list  = Field(..., description="Liste des prédictions détaillées")


class ModelInfo(BaseModel):
    """Réponse de l'endpoint /model/info"""
    model_type:       str   = Field(..., description="Type de modèle")
    version:          str   = Field(..., description="Version du modèle")
    training_date:    str   = Field(..., description="Date d'entraînement")
    threshold:        float = Field(..., description="Seuil de décision optimal")
    f1_test:          float = Field(..., description="F1-score sur test set")
    recall_test:      float = Field(..., description="Recall sur test set")
    precision_test:   float = Field(..., description="Precision sur test set")
    pr_auc_test:      float = Field(..., description="PR-AUC sur test set")
    n_features:       int   = Field(..., description="Nombre de features")
    features:         list  = Field(..., description="Liste des features")


class HealthResponse(BaseModel):
    """Réponse de l'endpoint /health"""
    status:      str = Field(..., description="Status de l'API")
    model_loaded: bool = Field(..., description="Modèle chargé et opérationnel")
    version:     str = Field(..., description="Version de l'API")

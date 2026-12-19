"""Pydantic schemas for the experimental reduced-feature classifier API."""

from pydantic import BaseModel, Field, field_validator


class FoodInput(BaseModel):
    """Input fields for one food; nutrition values are per 100 g."""

    fat_g: float = Field(..., ge=0, le=100, description="Lipides (g/100g)")
    saturated_fat_g: float = Field(
        ..., ge=0, le=100, description="Graisses saturées (g/100g)"
    )
    salt_g: float = Field(..., ge=0, le=50, description="Sel (g/100g)")
    additives_count: int = Field(..., ge=0, le=50, description="Nombre d'additifs")
    is_organic: int = Field(..., ge=0, le=1, description="Produit biologique (0 ou 1)")
    category: str = Field(
        ...,
        min_length=1,
        description="Catégorie du produit, par exemple 'snacks' ou 'beverages'",
    )

    @field_validator("category")
    @classmethod
    def category_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("La catégorie ne peut pas être vide")
        return normalized

    model_config = {
        "json_schema_extra": {
            "example": {
                "fat_g": 15.0,
                "saturated_fat_g": 5.0,
                "salt_g": 0.8,
                "additives_count": 8,
                "is_organic": 0,
                "category": "snacks",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Prediction against the synthetic rule-derived target."""

    prediction: int = Field(..., description="Classe synthétique : 0 ou 1")
    prediction_label: str = Field(..., description="Libellé de la classe synthétique")
    probability: float = Field(
        ..., description="Score de classe 1; non interprétable comme risque clinique"
    )
    threshold: float = Field(..., description="Seuil optimisé sur la validation")
    target_note: str = Field(..., description="Limite de validité de la cible")


class BatchPredictionResponse(BaseModel):
    total_items: int
    at_risk_count: int
    at_risk_ratio: float
    predictions: list


class ModelInfo(BaseModel):
    model_type: str
    version: str
    training_date: str
    threshold: float
    f1_test: float
    recall_test: float
    precision_test: float
    pr_auc_test: float
    n_features: int
    features: list[str]
    target_note: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

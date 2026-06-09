# 🍎 DiabetAlert — Prédiction du Risque Diabétique Alimentaire

> Projet de fin de module Machine Learning — 2ème année Cycle Ingénieurs GI  
> École Nationale des Sciences Appliquées de Tétouan — 2025-2026  
> **Auteurs :** Wissal & Imane

---

## 📋 Description

**DiabetAlert** est une application de Machine Learning qui prédit automatiquement si un aliment représente un **risque glycémique** pour une personne diabétique, à partir de ses caractéristiques nutritionnelles.

Le modèle est basé sur un **Random Forest** entraîné sur **11 970 aliments** issus de deux APIs publiques gratuites (Open Food Facts + USDA FoodData Central), avec un seuil de décision optimisé selon la matrice de coût ADA (American Diabetes Association).

### Performances du modèle final

| Métrique | Valeur | Objectif Phase 1 |
|---|---|---|
| **Recall** | 1.0000 | ≥ 0.85 ✅ |
| **F1-score** | 0.9636 | ≥ 0.75 ✅ |
| **Precision** | 0.9297 | ≥ 0.60 ✅ |
| **PR-AUC** | 0.9990 | ≥ 0.70 ✅ |
| **Seuil optimal** | 0.16 | — |

---

## 🚀 Installation et lancement

### Prérequis

- Python 3.11+ (recommandé) ou Python 3.14
- pip

### Option A — Sans Docker (développement local)

**1. Cloner le dépôt**
```bash
git clone https://github.com/wissal2002-gif/projet-ml-nutrition.git
cd projet-ml-nutrition
```

**2. Installer les dépendances**
```bash
# API FastAPI
pip install fastapi uvicorn pydantic scikit-learn imbalanced-learn joblib pandas numpy python-multipart

# Interface Streamlit
pip install streamlit requests
```

**3. Lancer l'API FastAPI (Terminal 1)**
```bash
cd app/api
uvicorn main:app --reload --port 8000
```

**4. Lancer l'interface Streamlit (Terminal 2)**
```bash
cd projet-ml-nutrition
streamlit run app/ui/streamlit_app.py
```

**5. Accéder à l'application**
- 🔌 API Swagger : http://localhost:8000/docs
- 🖥️ Interface UI : http://localhost:8501

---

### Option B — Avec Docker

**Prérequis :** Docker Desktop installé et démarré

```bash
# Construire et lancer les deux services
docker compose up --build

# Accéder à l'application
# API  → http://localhost:8000/docs
# UI   → http://localhost:8501

# Arrêter l'application
docker compose down
```

Le lancement Docker a été validé avec succès sur ce projet : les services `api` et `ui` démarrent ensemble, et l'API passe le healthcheck.

---

## 🔌 Utilisation de l'API

### Tester avec curl

**Prédiction unitaire :**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "energy_kcal": 450,
    "carbohydrates_g": 65,
    "sugars_g": 35,
    "fat_g": 15,
    "saturated_fat_g": 5,
    "proteins_g": 6,
    "salt_g": 0.8,
    "fiber_g": 1.5,
    "nova_group": 4,
    "nutriscore_numeric": 4,
    "additives_count": 8
  }'
```

**Réponse attendue :**
```json
{
  "prediction": 1,
  "prediction_label": "À risque diabétique 🔴",
  "probability": 0.9823,
  "threshold": 0.16,
  "confidence": "high",
  "risk_level": "Très élevé"
}
```

**Vérification santé :**
```bash
curl http://localhost:8000/health
```

**Infos modèle :**
```bash
curl http://localhost:8000/model/info
```

---

## 🗂️ Architecture du dépôt

```
projet-ml-nutrition/
│
├── app/                          # Code applicatif
│   ├── api/
│   │   ├── main.py               # API FastAPI (5 endpoints)
│   │   └── schemas.py            # Schémas Pydantic
│   └── ui/
│       └── streamlit_app.py      # Interface utilisateur
│
├── data/                         # Données
│   ├── raw/                      # Données brutes (non versionnées)
│   ├── processed/                # Datasets train/val/test
│   │   ├── train.csv             # 8 378 lignes
│   │   ├── validation.csv        # 1 796 lignes
│   │   └── test.csv              # 1 796 lignes
│   └── sample.csv                # 100 lignes pour vérification
│
├── models/                       # Modèles sérialisés
│   ├── preprocessor.joblib       # Pipeline preprocessing
│   ├── tuned_model.joblib        # Random Forest tuné
│   └── final_model.joblib        # Modèle final + seuil optimal
│
├── notebooks/                    # Notebooks Jupyter numérotés
│   ├── 01_discovery.ipynb        # Exploration initiale (Phase 1)
│   ├── 02_eda.ipynb              # Analyse exploratoire (Phase 2)
│   ├── 03_preprocessing.ipynb   # Preprocessing + pipeline (Phase 2)
│   ├── 04_modeling.ipynb         # 4 modèles × 3 stratégies (Phase 3)
│   ├── 05_tuning.ipynb           # Optimisation hyperparamètres (Phase 3)
│   └── 06_evaluation.ipynb       # Évaluation finale + seuil (Phase 3)
│
├── src/
│   └── data_collection.py        # Script de collecte (Phase 1)
│
├── cadrage.md                    # Fiche de cadrage (Phase 1)
├── DATASET.md                    # Documentation dataset (Phase 1)
├── preprocessing_decisions.md    # Décisions preprocessing (Phase 2)
│
├── Dockerfile.api                # Image Docker FastAPI
├── Dockerfile.ui                 # Image Docker Streamlit
├── docker-compose.yml            # Orchestration des services
├── .dockerignore                 # Fichiers exclus de Docker
├── requirements_api.txt          # Dépendances API
├── requirements_ui.txt           # Dépendances UI
├── requirements.txt              # Dépendances collecte
└── README.md                     # Ce fichier
```

---

## 📊 Pipeline ML

```
Phase 1 — Cadrage & Dataset
    ↓
Collecte : Open Food Facts (10 000) + USDA (6 000) = 11 970 lignes
    ↓
Phase 2 — EDA & Preprocessing
    ↓
Nettoyage → Feature Engineering → Pipeline ColumnTransformer
    ↓
Split stratifié 70/15/15 (train/val/test)
    ↓
Phase 3 — Modélisation
    ↓
4 modèles × 3 stratégies = 12 configurations (CV 5 folds)
    ↓
Meilleur : Random Forest + SMOTE
    ↓
Tuning : RandomizedSearchCV (30 iter × 5 folds)
    ↓
Seuil optimal : 0.16 (minimise coût = 5000×FN + 50×FP)
    ↓
Phase 4 — Déploiement
    ↓
FastAPI (REST) + Streamlit (UI) + Docker
```

---

## ⚠️ Limites connues du modèle

- **Nova Group manquant** pour ~35% des produits USDA → imputation par le mode (4.0)
- **Variable cible construite** par règles ADA, pas par label médical direct → scores élevés attendus
- **Python 3.14** : XGBoost non compatible → remplacé par GradientBoostingClassifier
- Le modèle ne remplace **pas l'avis d'un médecin** ou d'un diététicien
- Données collectées en **mai 2026** — les valeurs nutritionnelles des produits peuvent changer

---

## 📚 Sources & Références

| Source | Description | URL |
|---|---|---|
| Open Food Facts | Base de données alimentaire collaborative | world.openfoodfacts.org |
| USDA FoodData Central | Données nutritionnelles gouvernementales US | fdc.nal.usda.gov |
| ADA | Recommandations médicales diabète type 2 | diabetes.org |
| scikit-learn | Librairie ML Python | scikit-learn.org |
| FastAPI | Framework API REST Python | fastapi.tiangolo.com |
| Streamlit | Interface ML Python | streamlit.io |

---

## 📄 Licence

Projet académique — ENSA Tétouan 2025-2026. Usage éducatif uniquement.

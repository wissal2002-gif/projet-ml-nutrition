# DiabetAlert — Audit de fuite de cible et classification d'un risque glycémique synthétique

> **Problème :** auditer la classification d'une cible glycémique synthétique, sans prétention de diagnostic médical.<br>
> **Données :** collecte reproductible Open Food Facts + USDA; 11 526 lignes dans l'audit de référence.<br>
> **Méthode :** variables de la règle exclues, split stratifié, SMOTE dans les pipelines et seuil choisi sur validation.<br>
> **Résultat :** Random Forest — F1 test 0.7459, rappel 0.8550, précision 0.6615 sur la cible synthétique.

> Projet de fin de module Machine Learning — 2e année du cycle ingénieur GI
> École Nationale des Sciences Appliquées de Tétouan — 2025-2026  
> **Auteur :** Wissal

---

> **Avertissement — prototype expérimental, pas un outil médical.** L’API sert un classifieur entraîné sur une cible synthétique construite par règle nutritionnelle. Sa classe et son score ne mesurent pas le risque diabétique réel et ne doivent pas guider un traitement ou un choix alimentaire médical.

## 📋 Description

**DiabetAlert** est un prototype académique qui étudie la classification d'une cible de risque glycémique synthétique à partir de données nutritionnelles. Le jeu actuel ne contient aucune mesure glycémique clinique indépendante.

La fuite directe a été auditée en excluant du nouvel essai toutes les variables utilisées par la règle de construction de `diabetic_risk`. L'expérience mesure si d'autres attributs disponibles permettent de retrouver cette cible synthétique; elle ne démontre pas une capacité à prédire le risque glycémique réel.

### Résultats du nouveau modèle réentraîné — cible synthétique

Le meilleur modèle comparé dans l'audit est le **Random Forest + SMOTE**. Après exclusion des variables de la règle cible, il obtient sur le test **F1 = 0.7459**, **rappel = 0.8550** et **précision = 0.6615**, avec un seuil de **0.4716** choisi sur la validation. Sa matrice de confusion est TN=1 154, FP=175, FN=58, TP=342.

Ces scores évaluent uniquement la reproduction de la cible synthétique créée par la règle; ils ne représentent pas une performance clinique. Le modèle correspondant se trouve dans `reports/reduced_feature_model.joblib` et est servi par l'API à titre expérimental.

### Audit sans variables de la règle cible

L'audit dédoublonne `data/dataset.csv` par nom normalisé au sein de chaque source **avant** tout split. Le CSV ne contient pas les identifiants stables; le dédoublonnage reste donc limité. Le jeu passe de **11 970 à 11 526 lignes** (444 doublons retirés). La charge glycémique est recalculée à partir de sa formule documentée, ce qui corrige 119 valeurs stockées incohérentes; la cible est recalculée selon `score >= 8`, ce qui corrige une étiquette.

Les variables utilisées par la règle (`sugars_g`, `carbohydrates_g`, `glycemic_load`, énergie, fibres, protéines, NOVA, Nutri-Score et leurs dérivées) sont exclues des variables d'entrée. Les six variables conservées sont `fat_g`, `saturated_fat_g`, `salt_g`, `additives_count`, `is_organic` et `category`. Le jeu est séparé de façon stratifiée en ensembles train/validation/test (70/15/15). La validation croisée stratifiée à 5 plis et SMOTE sont appliqués dans les pipelines d'entraînement. Les opérations aléatoires utilisent la seed fixe `42`. Le seuil de chaque modèle est choisi en maximisant le F1 sur la validation; le test est ensuite évalué une seule fois par modèle candidat.

| Modèle | CV train F1 | CV train rappel | CV train précision | Seuil validation | F1 test | Rappel test | Précision test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Régression logistique + SMOTE | 0.6982 | 0.8340 | 0.6007 | 0.5770 | 0.7207 | 0.8450 | 0.6283 |
| Random Forest + SMOTE | 0.7363 | 0.8292 | 0.6622 | 0.4716 | 0.7459 | 0.8550 | 0.6615 |
| Baseline naïve — toujours classe 1 | 0.3760 | 1.0000 | 0.2316 | n/a | 0.3758 | 1.0000 | 0.2313 |

**Matrices de confusion sur le test** (lignes = vraie classe, colonnes = prédiction) :

| Modèle | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Régression logistique + SMOTE | 1 129 | 200 | 62 | 338 |
| Random Forest + SMOTE | 1 154 | 175 | 58 | 342 |
| Baseline naïve — toujours classe 1 | 0 | 1 329 | 0 | 400 |

La baseline naïve prédit toujours la classe 1 (400 positifs sur 1 729 exemples de test). Le meilleur résultat du Random Forest indique un signal dans les variables restantes pour retrouver la cible synthétique, sans établir de validité clinique. **Aucun de ces scores ne valide un risque médical ni le risque d'un aliment en conditions réelles.**

Pour reproduire l'audit et ses résultats :

```powershell
python src\leakage_audit.py
python -m unittest discover -s tests -v
```

Le rapport de référence `reports/leakage_audit.json` est versionné avec la seed et les métriques obtenues sur le jeu collecté en mai 2026. Le script génère aussi `reports/leakage_audit_dataset.csv` et le modèle entraîné; ces artefacts peuvent varier après une nouvelle collecte.

### Prototype CGMacros — travaux nécessaires

Une piste d'expérimentation consiste à remplacer la cible synthétique par une mesure postprandiale issue des capteurs continus de glucose du jeu [CGMacros sur PhysioNet](https://physionet.org/content/cgmacros/1.0.0/). Ce jeu associe des repas à des mesures CGM et permettrait d'étudier une **réponse glycémique au niveau du repas**, et non de prédire le risque médical d'un produit isolé.

Cette expérimentation n'est pas encore intégrée ni entraînée dans cette version. L'archive source fait environ 657 Mo; ses conditions de réutilisation doivent être clarifiées avec PhysioNet ou les auteurs avant toute redistribution ou usage allant au-delà de l'expérimentation autorisée. Aucun résultat issu de cette piste n'est disponible pour le moment.

---

## 🚀 Installation et lancement

### Prérequis

- Python 3.11 ou supérieur
- pip

### Sécurité et fichiers à ne pas versionner

- La clé USDA doit être fournie uniquement via la variable d'environnement `USDA_API_KEY`.
- Ne commitez jamais de fichier `.env`, de clé/certificat (`*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.crt`, `*.cer`) ou de fichier de credentials.
- Les données brutes, les environnements virtuels, les checkpoints Jupyter, les logs et les artefacts générés par l'audit sont exclus par `.gitignore`.
- Une recherche locale n'a trouvé aucune clé ou token réel dans le projet. Si une clé a déjà été poussée par erreur, révoquez-la auprès du fournisseur puis nettoyez l'historique Git : l'ajout au `.gitignore` ne retire pas un fichier déjà suivi.

> **Reproductibilité :** le dataset complet et le modèle ne sont pas versionnés. Le script `download_data.py` collecte à nouveau les données, reconstruit le dataset, puis relance l'audit et l'entraînement. Le résultat peut différer selon les données disponibles à la date de collecte. `data/sample.csv` contient des lignes conformes au schéma d'entrée batch de l'API.

### Option A — Sans Docker (développement local)

**1. Cloner le dépôt**
```bash
git clone https://github.com/wissal2002-gif/projet-ml-nutrition.git
cd projet-ml-nutrition
```

**2. Installer les dépendances**
Les versions de Pandas requises par l'API/audit et l'interface diffèrent; NumPy 2 est utilisé dans les deux environnements pour rester compatible avec PyArrow. Utilisez deux environnements virtuels.

**Terminal 1 — collecte, audit et API :**
```powershell
python -m venv .venv-api
.\.venv-api\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements_api.txt
```

**Terminal 2 — interface Streamlit :**
```powershell
python -m venv .venv-ui
.\.venv-ui\Scripts\Activate.ps1
pip install -r requirements_ui.txt
```

**3. Collecter les données et entraîner le modèle**
Dans le terminal 1 (environnement `.venv-api` activé), créez une clé gratuite USDA FoodData Central, définissez-la pour le terminal courant, puis lancez la reconstruction complète :
```powershell
$env:USDA_API_KEY = Read-Host "Saisissez votre clé USDA"
python download_data.py
```
Ne placez pas votre clé dans le code ni dans Git. Le script sauvegarde les réponses brutes dans `data/raw/`, produit `data/dataset.csv` et un `data/sample.csv` valide pour l'API, puis génère le rapport, le jeu audité et le modèle dans `reports/`. Open Food Facts ne requiert pas de clé.

**4. Lancer l'API FastAPI (Terminal 1)**
```bash
cd app/api
uvicorn main:app --reload --port 8000
```

**5. Lancer l'interface Streamlit (Terminal 2)**
Dans le terminal 2, activez `.venv-ui` si ce n'est pas déjà fait.
```bash
streamlit run app/ui/streamlit_app.py
```
Cette commande est à lancer depuis la racine du dépôt. Si le terminal se trouve dans `app/api`, revenez d'abord à la racine avec `cd ../..`.

**6. Accéder à l'application**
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

Le Dockerfile copie l'artefact expérimental et ses dépendances. Lancez d'abord `python download_data.py` (avec `USDA_API_KEY` défini) pour créer `reports/reduced_feature_model.joblib`, puis construisez les images avec `docker compose up --build`.

---

## 🔌 Utilisation de l'API

### Tester avec curl

**Prédiction unitaire :**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "fat_g": 15,
    "saturated_fat_g": 5,
    "salt_g": 0.8,
    "additives_count": 8,
    "is_organic": 0,
    "category": "snacks"
  }'
```

La réponse décrit une **classe synthétique** et inclut un avertissement de cible; elle ne représente pas un diagnostic ni une probabilité clinique. Le modèle servi par l'API est `reports/reduced_feature_model.joblib`.

**Vérification santé :**
```bash
curl http://localhost:8000/health
```

**Infos modèle :**
```bash
curl http://localhost:8000/model/info
```

**Prédire les lignes de l'échantillon fourni :**
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -F "file=@data/sample.csv" \
  -o sample_predictions.csv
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
│   │   ├── train.csv             # Ancien split pré-audit — ne pas utiliser pour les nouveaux résultats
│   │   ├── validation.csv        # Ancien split pré-audit
│   │   └── test.csv              # Ancien split pré-audit
│   └── sample.csv                # Entrées valides pour l'API batch
│
├── models/                       # Artefacts historiques, non utilisés par l'API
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
│   ├── data_collection.py        # Script de collecte (Phase 1)
│   └── leakage_audit.py          # Audit reproductible et comparaison sans features de la règle
│
├── reports/
│   ├── leakage_audit.json
│   ├── leakage_audit_dataset.csv  # Généré localement par l'audit (ignoré par Git)
│   └── reduced_feature_model.joblib  # Généré localement; modèle expérimental de l'API (ignoré par Git)
│
├── tests/                         # Tests unitaires et tests smoke
│   ├── test_api_experimental_model.py
│   ├── test_data_collection.py
│   ├── test_download_data.py
│   ├── test_leakage_audit.py
│   └── test_smoke.py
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
├── download_data.py              # Reconstruction complète + audit et entraînement
├── imageInterface.png            # Capture de l'interface
├── report.pdf                    # Rapport exporté
├── DiabetAlert (...).pptx        # Présentation du projet
└── README.md                     # Ce fichier
```

---

## 📊 Pipeline ML

```
Phase 1 — Cadrage & Dataset
    ↓
Collecte brute visée : Open Food Facts (10 000) + USDA (6 000) = 16 000 enregistrements
    ↓
Après transformation et nettoyage : 11 970 lignes dans l'ancien jeu exporté
    ↓
Audit de cible synthétique — score documentaire >= 8
    ↓
Dédoublonnage par nom normalisé/source : 11 526 lignes
    ↓
Exclusion de toutes les entrées de la règle de X
    ↓
Split 70/15/15 → CV train 5-fold avec SMOTE dans Pipeline
    ↓
Seuil choisi sur validation → test évalué une fois
    ↓
Résultats = accord avec cible synthétique, pas validation clinique
```

---

## ⚠️ Limites connues du modèle

- **Nova Group manquant** pour ~35% des produits USDA → imputation par le mode (4.0)
- **Variable cible synthétique** construite par règle, sans mesures glycémiques réelles; les scores ne sont pas cliniques
- **Notebooks 03 à 06 :** version historique pré-audit, conservés pour traçabilité; ils utilisent les features et la cible de l'ancien pipeline et ne produisent pas le nouveau modèle
- Les fichiers `data/processed/train.csv`, `validation.csv` et `test.csv` (8 378 / 1 796 / 1 796 lignes) appartiennent à l'ancien split du jeu de 11 970 lignes. Ils sont conservés comme artefacts historiques et ne servent pas à générer les résultats ou le modèle de l'audit (11 526 lignes après nettoyage)
- Le dédoublonnage de l'audit utilise les noms normalisés à l'intérieur de chaque source; des doublons entre OFF et USDA, ainsi que des variantes de noms ou de produits, peuvent subsister. Les identifiants stables n'ont pas été conservés dans le CSV fusionné
- Le prétraitement du nouveau pipeline (imputation médiane/mode, mise à l'échelle, encodage one-hot de `category`) est ajusté dans chaque fold d'entraînement, avant SMOTE. Le notebook 03 ajuste également son préprocesseur uniquement sur train (`fit_transform(X_train)`, puis `transform` sur validation/test), mais conserve les variables de l'ancienne cible et ne produit donc pas le nouveau modèle
- **Python 3.14** : XGBoost non compatible → remplacé par GradientBoostingClassifier
- Le modèle ne remplace **pas l'avis d'un médecin** ou d'un diététicien
- Données collectées en **mai 2026** — les valeurs nutritionnelles des produits peuvent changer

---

## 📚 Sources & Références

| Source | Description | URL |
|---|---|---|
| Open Food Facts | Base de données alimentaire collaborative — licence ODbL; attribution requise et partage à l'identique des bases dérivées | [Site](https://world.openfoodfacts.org/) · [Conditions et licences](https://world.openfoodfacts.org/terms-of-use) |
| USDA FoodData Central | Données nutritionnelles — domaine public, CC0 1.0; attribution demandée par USDA | [Site](https://fdc.nal.usda.gov/) · [Documentation des données](https://fdc.nal.usda.gov/data-documentation/) |
| ADA | Recommandations médicales diabète type 2 | [diabetes.org](https://diabetes.org/) |
| scikit-learn | Librairie ML Python | [scikit-learn.org](https://scikit-learn.org/) |
| FastAPI | Framework API REST Python | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) |
| Streamlit | Interface ML Python | [streamlit.io](https://streamlit.io/) |

---

## 📄 Licence

Projet académique — ENSA Tétouan 2025-2026. Usage éducatif uniquement.

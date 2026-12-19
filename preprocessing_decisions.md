# Tableau de décision du preprocessing

Ce document synthétise les choix retenus dans le notebook [03_preprocessing.ipynb](notebooks/03_preprocessing.ipynb).

## 1. Nettoyage et qualité des données

| Élément | Décision | Justification |
|---|---|---|
| Valeurs manquantes sur `nova_group` | Imputation par le mode (`4.0`) | Variable manquante sur environ 34,5 % des produits USDA. La valeur la plus fréquente est retenue pour conserver un maximum d'échantillons. |
| Valeurs aberrantes | Conservation des outliers | Les extrêmes observés correspondent à de vraies valeurs nutritionnelles et ne sont pas supprimés pour éviter de déformer la distribution. |
| Données traitées | Conservation du dataset complet après nettoyage | Objectif de garder un volume maximal d'informations pour la modélisation. |

## 2. Feature engineering

| Variable | Décision | Justification |
|---|---|---|
| `sugar_category` | Création d'une variable catégorielle | Facilite l'interprétation du niveau de sucre. |
| `carb_protein_ratio` | Création d'une variable dérivée | Capture l'équilibre entre glucides et protéines. |
| `glycemic_load` | Calculée à partir des variables nutritionnelles | Ajoute un signal synthétique lié à l'impact glycémique. |
| `sugar_fiber_ratio` | Calculée à partir des variables nutritionnelles | Met en évidence le contraste entre sucres et fibres. |

## 3. Préparation pour le modèle

| Bloc | Décision | Justification |
|---|---|---|
| Variables numériques | Imputation médiane + `StandardScaler` | Stabilise les distributions et harmonise les échelles. |
| Variables ordinales | Imputation mode + `OrdinalEncoder` | Conserve l'ordre des catégories. |
| Variables nominales à faible cardinalité | Imputation mode + `OrdinalEncoder` | Solution simple et robuste pour le pipeline. |
| Séparation des données | Split stratifié 70/15/15 (`train/validation/test`) | Préserve la proportion des classes dans chaque sous-ensemble. |
| Rééquilibrage | SMOTE dans le pipeline de validation croisée | SMOTE est ajusté sur chaque fold d'entraînement, jamais avant le split ou sur le fold de validation. |
| Choix du seuil | Minimisation du coût sur la validation | Le jeu de test reste réservé à l'évaluation finale et n'influence pas le seuil déployé. |

## 4. Bilan

- Pipeline de preprocessing construit avec `ColumnTransformer`.
- `models/preprocessor.joblib` correspond au pipeline sérialisé.
- `data/processed/train.csv`, `validation.csv` et `test.csv` contiennent les données issues du split stratifié.
- Les choix ont été faits pour conserver un maximum de données tout en préparant un pipeline reproductible pour la phase de modélisation.

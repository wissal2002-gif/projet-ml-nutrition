# DATASET.md — Documentation du Dataset
## Prédiction du Risque Diabétique d'un Aliment

---

## a) Identification

| Champ | Valeur |
|---|---|
| **Nom** | Nutritional Diabetic Risk Dataset |
| **Auteur(s)** | [Ton nom] |
| **Établissement** | École Nationale des Sciences Appliquées de Tétouan |
| **Module** | Machine Learning — 2ème année Cycle Ingénieurs GI |
| **Date de collecte** | Mai 2026 |
| **Version** | 2.0 |
| **Format** | CSV (UTF-8) |
| **Fichiers** | `data/dataset.csv` (complet) · `data/sample.csv` (échantillon API à 6 colonnes) |

---

## b) Source

### APIs utilisées

#### 1. Open Food Facts (OFF)
| Champ | Valeur |
|---|---|
| **URL de base** | https://world.openfoodfacts.org/api/v2 |
| **Endpoint interrogé** | `GET /cgi/search.pl` |
| **Authentification** | Aucune (open data, licence ODbL) |
| **Paramètres clés** | `tagtype_0=categories`, `page_size=100`, `json=1` |
| **Date d'accès** | Mai 2026 |
| **Quota** | Illimité (respect rate limiting : 0.5s entre requêtes) |
| **Licence** | Open Database License (ODbL) |

**Catégories interrogées :** beverages, snacks, dairy, cereals, meats, fruits, vegetables, sauces, frozen-foods, breads, chocolates, biscuits, soups, cheeses, desserts, breakfast-cereals, sweetened-beverages, candies, cookies, ice-creams, fruit-juices, whole-grains, legumes, nuts, fish

#### 2. USDA FoodData Central
| Champ | Valeur |
|---|---|
| **URL de base** | https://api.nal.usda.gov/fdc/v1 |
| **Endpoint interrogé** | `GET /foods/search` |
| **Authentification** | Clé API gratuite (inscription sur fdc.nal.usda.gov) |
| **Paramètres clés** | `dataType=[Branded, SR Legacy, Foundation]`, `pageSize=200` |
| **Date d'accès** | Mai 2026 |
| **Quota** | 3 600 requêtes/heure (respect : 0.3s entre requêtes) |
| **Licence** | Domaine public (données gouvernementales US) |

**Requêtes utilisées :** candy, soda, cake, cookie, chocolate, ice cream, white bread, white rice, pasta, cereal, chicken breast, salmon, tuna, egg, milk, yogurt, apple, banana, broccoli, spinach, lentils, beans, oats, quinoa, almonds

---

## c) Description

### Objectif du dataset

Ce dataset a été constitué pour entraîner un modèle de **classification supervisée binaire** capable de prédire automatiquement si un aliment représente un **risque glycémique** pour une personne diabétique ou pré-diabétique, à partir de ses caractéristiques nutritionnelles.

**Problème métier :** Un consommateur diabétique doit pouvoir identifier rapidement les aliments dangereux pour sa glycémie, sans avoir à lire et interpréter manuellement les étiquettes nutritionnelles.

**Référence médicale :** Les seuils de classification sont basés sur les recommandations de l'**ADA (American Diabetes Association)**.

---

### Dimensions du dataset

| Métrique | Valeur |
|---|---|
| **Nombre de lignes** | 11 970 |
| **Nombre de colonnes** | 21 |
| **Nombre de features** | 18 |
| **Sources** | Open Food Facts (OFF) + USDA FoodData Central |

---

### Schéma détaillé des variables

#### Variables d'identification (non utilisées en entraînement)

| Nom | Type | Description | Valeurs |
|---|---|---|---|
| `source` | Catégorielle | API source de la donnée | `OFF`, `USDA` |
| `product_name` | Texte | Nom du produit alimentaire | Chaîne de caractères |
| `category` | Catégorielle | Catégorie de l'aliment | ex: beverages, snacks, dairy… |

#### Variables numériques — Macronutriments (pour 100g)

| Nom | Type | Description métier | Plage | Unité | Pertinence diabète |
|---|---|---|---|---|---|
| `energy_kcal` | Float | Apport énergétique total | 0 – 900 | kcal/100g | Densité calorique |
| `carbohydrates_g` | Float | Glucides totaux | 0 – 100 | g/100g | ⚠️ Impact direct glycémie |
| `sugars_g` | Float | Sucres simples | 0 – 100 | g/100g | 🔴 Pic glycémique immédiat |
| `fat_g` | Float | Lipides totaux | 0 – 100 | g/100g | Résistance insulinique |
| `saturated_fat_g` | Float | Graisses saturées | 0 – 100 | g/100g | Résistance insulinique |
| `proteins_g` | Float | Protéines | 0 – 100 | g/100g | ✅ Effet neutre/positif |
| `salt_g` | Float | Sel | 0 – 10 | g/100g | Hypertension associée DT2 |
| `fiber_g` | Float | Fibres alimentaires | 0 – 20 | g/100g | ✅ Protecteur — ralentit glucose |

Pour USDA, le sodium mesuré en mg/100g est converti en équivalent sel en g/100g (`sodium_mg × 2.5 / 1000`). Open Food Facts fournit directement le sel en g/100g.

#### Variables catégorielles

| Nom | Type | Description métier | Valeurs | Pertinence diabète |
|---|---|---|---|---|
| `nutriscore_grade` | Catégorielle | Score nutritionnel européen | a, b, c, d, e, unknown | Qualité nutritionnelle globale |
| `nova_group` | Ordinale | Degré de transformation (NOVA) | 1, 2, 3, 4 | Ultra-transformation → DT2 |
| `is_organic` | Binaire | Produit biologique | 0, 1 | Label qualité |
| `additives_count` | Entier | Nombre d'additifs alimentaires | 0 – 30+ | Transformation industrielle |

#### Variables dérivées — Feature engineering diabète

| Nom | Type | Formule de calcul | Pertinence diabète |
|---|---|---|---|
| `glycemic_load` | Float | `sugars_g × carbohydrates_g / 100` | 🔴 Indicateur ADA clé — charge glycémique |
| `sugar_fiber_ratio` | Float | `sugars_g / (fiber_g + 1)` | 🔴 Prédicteur fort du pic glycémique |
| `is_high_sugar` | Binaire | `1 si sugars_g > 10g/100g` | Seuil ADA sucres simples |
| `is_high_fiber` | Binaire | `1 si fiber_g > 5g/100g` | Seuil ADA fibres protectrices |
| `nutriscore_numeric` | Entier | `a=1, b=2, c=3, d=4, e=5` | Encodage ordinal nutriscore |

---

### Variable cible

| Champ | Valeur |
|---|---|
| **Nom** | `diabetic_risk` |
| **Type** | Binaire (entier) |
| **Valeurs** | `0` = non risque · `1` = à risque |
| **Origine** | Étiquette synthétique calculée par une règle heuristique du projet; aucune mesure clinique indépendante |

#### Règle de construction

La variable cible est construite par un score heuristique inspiré de seuils nutritionnels, mais ce score n'est pas un diagnostic ADA validé ni un label médical :

```
score = 0

# Facteurs aggravants
+ 3  si sugars_g        > 10 g/100g   (sucres simples élevés — seuil ADA)
+ 1  si sugars_g        >  5 g/100g   (sucres modérés)
+ 2  si carbohydrates_g > 45 g/100g   (charge glucidique élevée)
+ 3  si glycemic_load   > 20          (charge glycémique haute — seuil ADA)
+ 2  si nova_group      == 4          (ultra-transformé → DT2)
+ 1  si nova_group      == 3          (transformé)
+ 2  si nutriscore      == e          (très mauvaise qualité)
+ 1  si nutriscore      == d          (mauvaise qualité)
+ 1  si energy_kcal     > 400 kcal    (densité calorique élevée)

# Facteurs protecteurs
- 2  si fiber_g         >  5 g/100g   (fibres élevées — seuil ADA)
- 1  si fiber_g         >  3 g/100g   (fibres modérées)
- 1  si proteins_g      > 15 g/100g   (protéines protectrices)

# Classification finale
si score >= 8  →  diabetic_risk = 1  (à risque)
sinon          →  diabetic_risk = 0  (non risque)
```

---

### Distribution des classes de l'export historique

| Classe | Label | Nombre de lignes | Ratio |
|---|---|---|---|
| **0** | Non risque | 9 240 | 77.2% |
| **1** | À risque (diabétique) | 2 730 | 22.8% |
| **Total** | — | 11 970 | 100% |

Ces comptes décrivent l'export d'origine et non une distribution de diagnostics médicaux. L'audit reproductible dédoublonne par nom normalisé dans chaque source avant le split, recalcule la charge glycémique depuis sa formule et recalcule la cible à partir de la règle `score >= 8`. Il obtient **11 526 lignes** : classe 0 = 8 858, classe 1 = 2 668. L'audit retire 444 doublons, recalcule 119 valeurs `glycemic_load` incohérentes avec la formule documentée et corrige une étiquette. Les identifiants stables de produit n'étant pas conservés dans `dataset.csv`, le dédoublonnage exact par identifiant de source n'est pas possible dans cet audit.

Les proportions observées résultent notamment de la règle de labellisation et de la sélection des aliments collectés; elles ne démontrent pas la prévalence réelle du risque dans l'ensemble des aliments.

---

### Statistiques descriptives clés

| Feature | Moyenne | Médiane | Min | Max |
|---|---|---|---|---|
| `energy_kcal` | ~220 | ~190 | 0 | 900 |
| `carbohydrates_g` | ~25 | ~18 | 0 | 100 |
| `sugars_g` | ~10 | ~5 | 0 | 100 |
| `fiber_g` | ~2.5 | ~1.5 | 0 | 20 |
| `proteins_g` | ~8 | ~5 | 0 | 100 |
| `glycemic_load` | ~8 | ~4 | 0 | ~80 |
| `sugar_fiber_ratio` | ~6 | ~3 | 0 | ~100 |

---

### Qualité des données

| Aspect | Détail |
|---|---|
| **Doublons** | Supprimés sur `product_name` |
| **Valeurs aberrantes** | Filtrées (energy > 900, sugars > 100, etc.) |
| **Valeurs manquantes** | Imputées par la médiane (colonnes numériques) |
| **Valeurs manquantes catégorielles** | Remplacées par `"unknown"` ou `1` (nova_group) |
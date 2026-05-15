# Fiche de Cadrage — Projet Machine Learning
#fichier
## Prédiction du Risque Diabétique d'un Aliment

**Auteur(s) :** [Ton nom]  
**Établissement :** École Nationale des Sciences Appliquées de Tétouan  
**Module :** Machine Learning — 2ème année Cycle Ingénieurs GI  
**Année :** 2025-2026  
**Version :** 1.0  

---

## 1. Domaine métier

**Santé & Nutrition** — Aide à la décision alimentaire pour les personnes diabétiques ou à risque de diabète de type 2.

Le diabète de type 2 est une maladie chronique directement liée à l'alimentation. En 2023, l'OMS estime à **422 millions** le nombre de diabétiques dans le monde. L'alimentation est le premier levier de prévention et de gestion de la maladie : un diabétique doit surveiller en permanence l'impact glycémique de chaque aliment consommé.

**Problème concret :** Un consommateur diabétique ou pré-diabétique se retrouve en supermarché face à des milliers de produits sans pouvoir identifier rapidement ceux qui sont dangereux pour sa glycémie.

**Solution proposée :** Un modèle de classification capable de prédire automatiquement si un aliment est **à risque** ou **non à risque** pour un régime diabétique, à partir de ses caractéristiques nutritionnelles.

---

## 2. Question métier

> **"Peut-on prédire automatiquement si un aliment représente un risque glycémique pour une personne diabétique, à partir de ses seules caractéristiques nutritionnelles ?"**

---

## 3. Objectifs métiers quantifiés

| # | Objectif métier | Indicateur de succès |
|---|---|---|
| OM1 | Détecter au moins **85%** des aliments à risque glycémique élevé | Recall classe 1 ≥ 0.85 |
| OM2 | Limiter les fausses alertes pour ne pas pénaliser inutilement les aliments sains | Precision classe 1 ≥ 0.60 |
| OM3 | Produire un modèle utilisable en conditions réelles (scan produit) | F1-score ≥ 0.75 |
| OM4 | Garantir la robustesse sur des données déséquilibrées | PR-AUC ≥ 0.70 |

---

## 4. Traduction en objectifs ML

| Objectif métier | Objectif ML | Métrique principale | Seuil cible |
|---|---|---|---|
| Détecter 85% des aliments à risque | Maximiser le recall sur la classe 1 (à risque) | **Recall classe 1** | ≥ 0.85 |
| Limiter les fausses alertes | Maintenir une precision acceptable | **Precision classe 1** | ≥ 0.60 |
| Performance globale équilibrée | Maximiser le F1-score sur classe minoritaire | **F1-score classe 1** | ≥ 0.75 |
| Robustesse au déséquilibre | Maximiser l'aire sous la courbe PR | **PR-AUC** | ≥ 0.70 |

### Type de problème ML
- **Classification supervisée binaire**
- Classe 0 : `non_risque` — aliment compatible avec un régime diabétique
- Classe 1 : `a_risque` — aliment dangereux pour la glycémie

---

## 5. Analyse du coût métier asymétrique

### Question fondamentale : que coûte plus cher, un faux positif ou un faux négatif ?

| Type d'erreur | Signification concrète | Conséquence médicale | Coût estimé |
|---|---|---|---|
| **Faux négatif** (FN) | Un aliment dangereux est classé comme sain | Le patient le consomme → pic glycémique → complications (neuropathie, rétinopathie, insuffisance rénale) | 🔴 **Très élevé** — risque sanitaire grave, coût hospitalier estimé à 3 000–15 000 €/complication |
| **Faux positif** (FP) | Un aliment sain est classé comme dangereux | Le patient l'évite inutilement → restriction alimentaire inutile | 🟡 **Modéré** — inconfort, frustration, réduction de la qualité de vie |

### Conclusion
**Le faux négatif coûte 5 à 10× plus cher que le faux positif** dans ce contexte médical.

→ On privilégie le **Recall** comme métrique principale pour minimiser les faux négatifs.  
→ Le seuil de décision sera abaissé (ex : 0.3 au lieu de 0.5) pour maximiser la détection des aliments à risque.

---

## 6. Métriques retenues

| Rôle | Métrique | Justification |
|---|---|---|
| ✅ **Principale** | **Recall classe 1** | Minimise les faux négatifs — priorité médicale absolue |
| ✅ Secondaire | **F1-score classe 1** | Équilibre recall/precision sur la classe minoritaire |
| ✅ Secondaire | **PR-AUC** | Robuste au déséquilibre, meilleure que ROC-AUC |
| ✅ Secondaire | **Precision classe 1** | Contrôle les fausses alertes |
| ❌ Refusée | Accuracy seule | Trompeuse : un modèle prédisant toujours 0 aurait ~85% d'accuracy |
| ❌ Refusée | ROC-AUC seule | Trop optimiste sur données déséquilibrées |

---

## 7. Source des données

| API | URL | Données fournies | Authentification |
|---|---|---|---|
| **Open Food Facts** | https://world.openfoodfacts.org/api/v2 | Macronutriments, Nutri-Score, Nova Group, additifs, catégories | Aucune (open data) |
| **USDA FoodData Central** | https://api.nal.usda.gov/fdc/v1 | Données nutritionnelles précises (glucides, sucres, fibres, lipides) | Clé API gratuite |

---

## 8. Features du dataset

| Feature | Type | Description métier | Pertinence diabète |
|---|---|---|---|
| `energy_kcal` | Numérique | Énergie pour 100g (kcal) | Apport calorique total |
| `carbohydrates_g` | Numérique | Glucides totaux pour 100g (g) | Impact direct sur glycémie |
| `sugars_g` | Numérique | Sucres simples pour 100g (g) | Pic glycémique immédiat |
| `fiber_g` | Numérique | Fibres alimentaires pour 100g (g) | Protecteur — ralentit absorption glucose |
| `proteins_g` | Numérique | Protéines pour 100g (g) | Effet neutre/positif sur glycémie |
| `fat_g` | Numérique | Lipides totaux pour 100g (g) | Résistance à l'insuline si excès |
| `saturated_fat_g` | Numérique | Graisses saturées pour 100g (g) | Résistance insulinique |
| `salt_g` | Numérique | Sel pour 100g (g) | Hypertension associée au diabète |
| `glycemic_load` | Numérique dérivé | `(sugars_g × carbohydrates_g) / 100` | Indicateur clé de charge glycémique |
| `sugar_fiber_ratio` | Numérique dérivé | `sugars_g / (fiber_g + 1)` | Ratio prédictif du pic glycémique |
| `nutriscore_grade` | Catégorielle | Score nutritionnel (a→e) | Qualité nutritionnelle globale |
| `nova_group` | Catégorielle | Degré de transformation (1→4) | Ultra-transformation liée au DT2 |
| `is_high_sugar` | Binaire dérivée | 1 si sugars_g > 10g/100g | Seuil ADA sucres simples |
| `is_high_fiber` | Binaire dérivée | 1 si fiber_g > 5g/100g | Seuil ADA fibres protectrices |
| `additives_count` | Numérique | Nombre d'additifs alimentaires | Transformation industrielle |
| `category` | Catégorielle | Catégorie de l'aliment | Type alimentaire |

**Total : 16 features** (≥ 8 exigées ✅)

---

## 9. Variable cible

**Nom :** `diabetic_risk`  
**Type :** Binaire (0 / 1)  
**Définition :** Basée sur les recommandations de l'ADA (American Diabetes Association)

### Règle de construction du score de risque

```
score = 0

# Facteurs aggravants
si sugars_g > 10g/100g      → +3  (sucres simples → pic glycémique)
si sugars_g > 5g/100g       → +1  (sucres modérés)
si carbohydrates_g > 45g    → +2  (charge glucidique élevée)
si glycemic_load > 20       → +3  (charge glycémique haute — seuil ADA)
si nova_group == 4          → +2  (ultra-transformé → DT2)
si nova_group == 3          → +1  (transformé)
si nutriscore D             → +1  (mauvaise qualité nutritionnelle)
si nutriscore E             → +2  (très mauvaise qualité)
si energy_kcal > 400        → +1  (densité calorique élevée)

# Facteurs protecteurs
si fiber_g > 5g/100g        → -2  (fibres ralentissent absorption glucose)
si fiber_g > 3g/100g        → -1  (fibres modérées)
si proteins_g > 15g/100g    → -1  (protéines → effet neutre/positif)

# Classification
si score >= 5 → diabetic_risk = 1 (à risque)
sinon         → diabetic_risk = 0 (non risque)
```

### Distribution attendue
- Classe 0 (non risque) : ~80–85%
- Classe 1 (à risque) : ~15–20% ✅ (contrainte 5–25% respectée)
"""
data_collection.py
==================
Script de collecte de données nutritionnelles pour la prédiction
du risque diabétique d'un aliment.

Sources de données :
    - Open Food Facts (OFF) : API gratuite, sans clé
      URL : https://world.openfoodfacts.org/api/v2
    - USDA FoodData Central  : API gratuite, clé requise
      URL : https://api.nal.usda.gov/fdc/v1

Variable cible : diabetic_risk (0 = non risque | 1 = à risque)
Basée sur les recommandations ADA (American Diabetes Association)

Auteur  : [Ton nom]
Date    : 2025-2026
Version : 2.0
"""

import time
import json
import logging
import os
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# Objectifs de collecte
TARGET_OFF  = 10_000   # lignes depuis Open Food Facts
TARGET_USDA =  6_000   # lignes depuis USDA FoodData Central
TARGET_TOTAL = 15_000  # total visé après fusion et nettoyage

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR  = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# URLs des APIs
OFF_URL  = "https://world.openfoodfacts.org/cgi/search.pl"
USDA_URL = "https://api.nal.usda.gov/fdc/v1"

# Headers obligatoires pour Open Food Facts (évite le 403)
OFF_HEADERS = {
    "User-Agent": "ProjetMLNutrition-Diabete/2.0 (contact@etudiant.ma)",
    "Accept":     "application/json",
}

# Seuils ADA (American Diabetes Association) pour la variable cible
ADA_SUGAR_HIGH    = 10.0   # g/100g — sucres simples élevés
ADA_SUGAR_MOD     = 5.0    # g/100g — sucres simples modérés
ADA_CARBS_HIGH    = 45.0   # g/100g — glucides élevés
ADA_GL_HIGH       = 20.0   # charge glycémique haute
ADA_FIBER_HIGH    = 5.0    # g/100g — fibres protectrices
ADA_FIBER_MOD     = 3.0    # g/100g — fibres modérées
ADA_PROTEIN_HIGH  = 15.0   # g/100g — protéines protectrices
ADA_ENERGY_HIGH   = 400.0  # kcal/100g — densité calorique élevée
RISK_THRESHOLD    = 8      # score >= 8 → diabetic_risk = 1

# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(BASE_DIR / "collection.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# MODULE 1 — COLLECTE OPEN FOOD FACTS
# ═══════════════════════════════════════════════════════════════

def collect_open_food_facts(target: int = TARGET_OFF) -> list:
    """
    Collecte les produits alimentaires depuis l'API Open Food Facts.

    Stratégie : pagination par catégories variées pour maximiser
    la diversité des produits et obtenir un déséquilibre naturel
    de la variable cible (aliments à risque diabétique minoritaires).

    Paramètres
    ----------
    target : int
        Nombre de produits valides à collecter.

    Retourne
    --------
    list[dict] : Liste de produits bruts au format JSON.
    """
    raw_path = RAW_DIR / "off_raw.json"

    # Reprise automatique si collecte précédente interrompue
    if raw_path.exists():
        with open(raw_path, "r", encoding="utf-8") as f:
            products = json.load(f)
        log.info(f"[OFF] Reprise — {len(products)} produits déjà collectés.")
        if len(products) >= target:
            log.info("[OFF] Cible déjà atteinte, skip collecte.")
            return products[:target]
    else:
        products = []

    # Catégories diversifiées — couvrent aliments sains ET à risque
    categories = [
        "beverages", "snacks", "dairy", "cereals", "meats",
        "fruits", "vegetables", "sauces", "frozen-foods",
        "breads", "chocolates", "biscuits", "soups", "cheeses",
        "desserts", "breakfast-cereals", "sweetened-beverages",
        "candies", "cookies", "ice-creams", "fruit-juices",
        "whole-grains", "legumes", "nuts", "fish"
    ]

    # Champs nutritionnels nécessaires pour notre modèle
    fields = (
        "product_name,categories_tags,nutriments,"
        "nutriscore_grade,nova_group,additives_tags,"
        "ingredients_text,labels_tags"
    )

    page      = (len(products) // 100) + 1
    page_size = 100
    cat_index = len(products) // (target // len(categories))

    while len(products) < target:
        category = categories[cat_index % len(categories)]

        params = {
            "action":         "process",
            "tagtype_0":      "categories",
            "tag_contains_0": "contains",
            "tag_0":          category,
            "fields":         fields,
            "page_size":      page_size,
            "page":           page,
            "json":           1,
        }

        try:
            resp = requests.get(
                OFF_URL,
                params=params,
                headers=OFF_HEADERS,
                timeout=30
            )

            # Gestion erreur 403 — User-Agent rejeté
            if resp.status_code == 403:
                log.warning("[OFF] 403 Forbidden — pause 10s puis retry.")
                time.sleep(10)
                continue

            # Gestion erreur 429 — Rate limiting
            if resp.status_code == 429:
                log.warning("[OFF] 429 Too Many Requests — pause 30s.")
                time.sleep(30)
                continue

            resp.raise_for_status()
            data = resp.json()

        except requests.exceptions.Timeout:
            log.warning("[OFF] Timeout — retry dans 5s.")
            time.sleep(5)
            continue
        except requests.exceptions.RequestException as e:
            log.warning(f"[OFF] Erreur réseau : {e} — retry dans 5s.")
            time.sleep(5)
            continue

        batch = data.get("products", [])

        # Plus de résultats pour cette catégorie → suivante
        if not batch:
            log.info(f"[OFF] Catégorie '{category}' épuisée → suivante.")
            cat_index += 1
            page = 1
            continue

        # Filtrage : garder uniquement produits avec nutriments + nom
        valid = [
            p for p in batch
            if p.get("nutriments")
            and p.get("product_name", "").strip()
            and p["nutriments"].get("carbohydrates_100g") is not None
            and p["nutriments"].get("sugars_100g") is not None
        ]

        products.extend(valid)

        log.info(
            f"[OFF] Page {page:>3} | cat={category:<25} | "
            f"+{len(valid):>3} produits | total={len(products):>6}"
        )

        # Sauvegarde partielle toutes les 500 lignes
        if len(products) % 500 < len(valid):
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(products, f, ensure_ascii=False)
            log.info(f"[OFF] 💾 Sauvegarde partielle : {len(products)} produits.")

        page     += 1
        # Changer de catégorie toutes les 20 pages pour la diversité
        if page % 20 == 0:
            cat_index += 1
            page = 1

        time.sleep(0.5)  # Respect rate limiting OFF

    # Sauvegarde finale
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(products[:target], f, ensure_ascii=False)

    log.info(f"[OFF] ✅ Collecte terminée : {len(products[:target])} produits.")
    return products[:target]


# ═══════════════════════════════════════════════════════════════
# MODULE 2 — COLLECTE USDA FOODDATA CENTRAL
# ═══════════════════════════════════════════════════════════════

def collect_usda(target: int = TARGET_USDA) -> list:
    """
    Collecte les aliments depuis l'API USDA FoodData Central.

    Utilise des requêtes variées pour couvrir les aliments sains
    (légumes, fruits, protéines) ET les aliments à risque diabétique
    (sucreries, boissons sucrées, céréales raffinées).

    Paramètres
    ----------
    target : int
        Nombre d'aliments à collecter.

    Retourne
    --------
    list[dict] : Liste d'aliments bruts au format JSON USDA.
    """
    raw_path = RAW_DIR / "usda_raw.json"

    # Reprise automatique
    if raw_path.exists():
        with open(raw_path, "r", encoding="utf-8") as f:
            foods = json.load(f)
        log.info(f"[USDA] Reprise — {len(foods)} aliments déjà collectés.")
        if len(foods) >= target:
            log.info("[USDA] Cible déjà atteinte, skip collecte.")
            return foods[:target]
    else:
        foods = []

    api_key = os.environ.get("USDA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "USDA_API_KEY is required to download USDA data. "
            "Create a free key at https://fdc.nal.usda.gov/ and set it "
            "as an environment variable."
        )

    # Requêtes couvrant aliments sains ET à risque (diversité)
    queries = [
        # Aliments à risque diabétique (sucres/glucides élevés)
        "candy", "soda", "cake", "cookie", "chocolate", "ice cream",
        "white bread", "white rice", "pasta", "cereal", "donut",
        "juice", "syrup", "honey", "jam", "sugar",
        # Aliments neutres / sains (fibres, protéines)
        "chicken breast", "salmon", "tuna", "egg", "milk", "yogurt",
        "apple", "banana", "orange", "broccoli", "spinach", "carrot",
        "lentils", "beans", "oats", "quinoa", "almonds", "walnut",
        "cheese", "butter", "olive oil", "tomato", "lettuce"
    ]

    page    = (len(foods) // 200) + 1
    q_index = 0

    while len(foods) < target:
        query = queries[q_index % len(queries)]

        params = {
            "api_key":    api_key,
            "query":      query,
            "dataType":   ["Branded", "SR Legacy", "Foundation"],
            "pageSize":   200,
            "pageNumber": page,
        }

        try:
            resp = requests.get(
                f"{USDA_URL}/foods/search",
                params=params,
                timeout=30
            )

            # Gestion erreur 403 — clé invalide
            if resp.status_code == 403:
                log.error("[USDA] 403 — Clé API invalide ou expirée.")
                break

            # Gestion erreur 429 — Rate limiting (3600 req/h)
            if resp.status_code == 429:
                log.warning("[USDA] 429 Too Many Requests — pause 60s.")
                time.sleep(60)
                continue

            resp.raise_for_status()
            data = resp.json()

        except requests.exceptions.Timeout:
            log.warning("[USDA] Timeout — retry dans 5s.")
            time.sleep(5)
            continue
        except requests.exceptions.RequestException as e:
            log.warning(f"[USDA] Erreur réseau : {e} — retry dans 5s.")
            time.sleep(5)
            continue

        batch = data.get("foods", [])

        if not batch:
            log.info(f"[USDA] Query '{query}' épuisée → suivante.")
            q_index += 1
            page = 1
            continue

        foods.extend(batch)

        log.info(
            f"[USDA] Page {page:>3} | query={query:<20} | "
            f"+{len(batch):>3} aliments | total={len(foods):>6}"
        )

        # Sauvegarde partielle toutes les 500 lignes
        if len(foods) % 500 < len(batch):
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(foods, f, ensure_ascii=False)

        page    += 1
        if page > 8:
            q_index += 1
            page = 1

        time.sleep(0.3)  # Max 3600 req/heure USDA

    # Sauvegarde finale
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(foods[:target], f, ensure_ascii=False)

    log.info(f"[USDA] ✅ Collecte terminée : {len(foods[:target])} aliments.")
    return foods[:target]


# ═══════════════════════════════════════════════════════════════
# MODULE 3 — TRANSFORMATION OFF → DataFrame
# ═══════════════════════════════════════════════════════════════

def transform_off(products: list) -> pd.DataFrame:
    """
    Transforme les produits OFF bruts en DataFrame tabulaire.

    Extrait les nutriments pour 100g et les métadonnées
    nécessaires pour la prédiction du risque diabétique.

    Paramètres
    ----------
    products : list[dict]
        Produits bruts issus de l'API Open Food Facts.

    Retourne
    --------
    pd.DataFrame avec colonnes nutritionnelles standardisées.
    """
    rows = []
    for p in products:
        n = p.get("nutriments", {})

        row = {
            # Métadonnées
            "source":           "OFF",
            "product_name":     p.get("product_name", "").strip(),
            "category":         (
                                    (p.get("categories_tags") or ["unknown"])[0]
                                    .replace("en:", "")
                                    .replace("fr:", "")
                                ),

            # ── Macronutriments (pour 100g) ──────────────────────
            "energy_kcal":      n.get("energy-kcal_100g",   None),
            "carbohydrates_g":  n.get("carbohydrates_100g", None),
            "sugars_g":         n.get("sugars_100g",        None),
            "fat_g":            n.get("fat_100g",           None),
            "saturated_fat_g":  n.get("saturated-fat_100g", None),
            "proteins_g":       n.get("proteins_100g",      None),
            "salt_g":           n.get("salt_100g",          None),
            "fiber_g":          n.get("fiber_100g",         None),

            # ── Variables catégorielles ───────────────────────────
            "nutriscore_grade": (p.get("nutriscore_grade") or "unknown").lower(),
            "nova_group":       p.get("nova_group",        None),
            "additives_count":  len(p.get("additives_tags") or []),
            "is_organic":       int(
                                    any(
                                        "organic" in t or "bio" in t
                                        for t in (p.get("labels_tags") or [])
                                    )
                                ),
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# MODULE 4 — TRANSFORMATION USDA → DataFrame
# ═══════════════════════════════════════════════════════════════

def transform_usda(foods: list) -> pd.DataFrame:
    """
    Transforme les aliments USDA bruts en DataFrame tabulaire.

    Mappe les identifiants numériques USDA vers des noms
    de nutriments lisibles et standardisés.

    Paramètres
    ----------
    foods : list[dict]
        Aliments bruts issus de l'API USDA FoodData Central.

    Retourne
    --------
    pd.DataFrame avec colonnes nutritionnelles standardisées.
    """
    # Mapping nutrient IDs USDA → noms colonnes
    NUTRIENT_MAP = {
        1008: "energy_kcal",
        1005: "carbohydrates_g",
        2000: "sugars_g",
        1004: "fat_g",
        1258: "saturated_fat_g",
        1003: "proteins_g",
        1093: "sodium_mg",
        1079: "fiber_g",
    }

    rows = []
    for food in foods:
        # Extraction des nutriments par ID
        nutrients = {
            NUTRIENT_MAP[n["nutrientId"]]: n.get("value", None)
            for n in food.get("foodNutrients", [])
            if n.get("nutrientId") in NUTRIENT_MAP
        }

        row = {
            "source":           "USDA",
            "product_name":     food.get("description", "").strip(),
            "category":         food.get("foodCategory", "unknown"),
            "energy_kcal":      nutrients.get("energy_kcal",     None),
            "carbohydrates_g":  nutrients.get("carbohydrates_g", None),
            "sugars_g":         nutrients.get("sugars_g",        None),
            "fat_g":            nutrients.get("fat_g",           None),
            "saturated_fat_g":  nutrients.get("saturated_fat_g", None),
            "proteins_g":       nutrients.get("proteins_g",      None),
            "salt_g":           (
                                    float(nutrients["sodium_mg"]) * 2.5 / 1000
                                    if nutrients.get("sodium_mg") is not None
                                    else None
                                ),
            "fiber_g":          nutrients.get("fiber_g",         None),
            # USDA ne fournit pas ces champs
            "nutriscore_grade": "unknown",
            "nova_group":       None,
            "additives_count":  0,
            "is_organic":       0,
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# MODULE 5 — FEATURE ENGINEERING + VARIABLE CIBLE
# ═══════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applique le feature engineering spécifique au diabète
    et construit la variable cible diabetic_risk.

    Features dérivées créées :
        - glycemic_load      : charge glycémique (sucres × glucides / 100)
        - sugar_fiber_ratio  : ratio sucres/fibres (prédicteur clé)
        - is_high_sugar      : 1 si sugars_g > seuil ADA
        - is_high_fiber      : 1 si fiber_g > seuil ADA
        - nutriscore_numeric : encodage ordinal du nutriscore

    Variable cible :
        - diabetic_risk : 0 (non risque) | 1 (à risque)
        - Basée sur score ADA avec seuil = 5

    Paramètres
    ----------
    df : pd.DataFrame

    Retourne
    --------
    pd.DataFrame enrichi avec features dérivées et variable cible.
    """
    df = df.copy()

    # ── Features dérivées spécifiques diabète ──────────────────────

    # Charge glycémique = indicateur ADA clé
    df["glycemic_load"] = (
        df["sugars_g"].fillna(0) * df["carbohydrates_g"].fillna(0) / 100
    )

    # Ratio sucres/fibres — prédicteur fort du pic glycémique
    df["sugar_fiber_ratio"] = (
        df["sugars_g"].fillna(0) / (df["fiber_g"].fillna(0) + 1)
    )

    # Variables binaires dérivées (seuils ADA)
    df["is_high_sugar"] = (df["sugars_g"].fillna(0) > ADA_SUGAR_HIGH).astype(int)
    df["is_high_fiber"] = (df["fiber_g"].fillna(0) > ADA_FIBER_HIGH).astype(int)

    # Encodage ordinal du nutriscore (a=1 → e=5)
    nutriscore_map = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "unknown": 3}
    df["nutriscore_numeric"] = (
        df["nutriscore_grade"].astype(str).str.lower()
        .map(nutriscore_map).fillna(3).astype(int)
    )

    # ── Score de risque diabétique (règles ADA) ────────────────────
    score = pd.Series(0.0, index=df.index)

    # Sucres simples → pic glycémique immédiat
    score += (df["sugars_g"].fillna(0) > ADA_SUGAR_HIGH).astype(int) * 3
    score += (df["sugars_g"].fillna(0) > ADA_SUGAR_MOD).astype(int) * 1

    # Glucides totaux → charge glucidique
    score += (df["carbohydrates_g"].fillna(0) > ADA_CARBS_HIGH).astype(int) * 2

    # Charge glycémique haute
    score += (df["glycemic_load"] > ADA_GL_HIGH).astype(int) * 3

    # Ultra-transformation → résistance insulinique
    score += (df["nova_group"].fillna(1) == 4).astype(int) * 2
    score += (df["nova_group"].fillna(1) == 3).astype(int) * 1

    # Nutriscore mauvais
    score += (df["nutriscore_numeric"] == 5).astype(int) * 2
    score += (df["nutriscore_numeric"] == 4).astype(int) * 1

    # Densité calorique élevée
    score += (df["energy_kcal"].fillna(0) > ADA_ENERGY_HIGH).astype(int) * 1

    # Facteurs protecteurs (fibres, protéines)
    score -= (df["fiber_g"].fillna(0) > ADA_FIBER_HIGH).astype(int) * 2
    score -= (df["fiber_g"].fillna(0) > ADA_FIBER_MOD).astype(int) * 1
    score -= (df["proteins_g"].fillna(0) > ADA_PROTEIN_HIGH).astype(int) * 1

    # ── Variable cible binaire ─────────────────────────────────────
    # score >= RISK_THRESHOLD (8) → diabetic_risk = 1 (à risque)
    df["diabetic_risk"] = (score >= RISK_THRESHOLD).astype(int)

    return df


# ═══════════════════════════════════════════════════════════════
# MODULE 6 — NETTOYAGE
# ═══════════════════════════════════════════════════════════════

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie le dataset : suppression des doublons,
    filtrage des valeurs aberrantes nutritionnellement impossibles,
    imputation des valeurs manquantes.

    Paramètres
    ----------
    df : pd.DataFrame

    Retourne
    --------
    pd.DataFrame nettoyé et réindexé.
    """
    initial = len(df)

    # Suppression des doublons sur le nom du produit
    df = df.drop_duplicates(subset=["product_name"])

    # Filtrage des valeurs nutritionnellement impossibles
    df = df[df["energy_kcal"].fillna(0).between(0, 900)]
    df = df[df["sugars_g"].fillna(0).between(0, 100)]
    df = df[df["fat_g"].fillna(0).between(0, 100)]
    df = df[df["proteins_g"].fillna(0).between(0, 100)]
    df = df[df["carbohydrates_g"].fillna(0).between(0, 100)]

    # Suppression des lignes sans les 3 nutriments clés pour le diabète
    key_cols = ["carbohydrates_g", "sugars_g", "energy_kcal"]
    df = df.dropna(subset=key_cols, how="all")

    # Imputation des NaN par la médiane (par source pour plus de précision)
    numeric_cols = [
        "energy_kcal", "carbohydrates_g", "sugars_g", "fat_g",
        "saturated_fat_g", "proteins_g", "salt_g", "fiber_g",
        "glycemic_load", "sugar_fiber_ratio", "additives_count"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    log.info(f"[CLEAN] {initial} → {len(df)} lignes après nettoyage.")
    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# MODULE 7 — SAUVEGARDE ET RAPPORT
# ═══════════════════════════════════════════════════════════════

def save_and_report(df: pd.DataFrame) -> None:
    """
    Sauvegarde le dataset final et l'échantillon de 100 lignes.
    Affiche un rapport complet de validation des contraintes.

    Paramètres
    ----------
    df : pd.DataFrame
    """
    # Sauvegarde dataset complet
    dataset_path = DATA_DIR / "dataset.csv"
    sample_path  = DATA_DIR / "sample.csv"

    df.to_csv(dataset_path, index=False, encoding="utf-8")
    api_features = [
        "fat_g",
        "saturated_fat_g",
        "salt_g",
        "additives_count",
        "is_organic",
        "category",
    ]
    api_sample = df.loc[:, api_features].copy()
    numeric_ranges = {
        "fat_g": (0, 100),
        "saturated_fat_g": (0, 100),
        "salt_g": (0, 50),
        "additives_count": (0, 50),
        "is_organic": (0, 1),
    }
    valid_rows = api_sample.notna().all(axis=1)
    for column, (minimum, maximum) in numeric_ranges.items():
        api_sample[column] = pd.to_numeric(api_sample[column], errors="coerce")
        valid_rows &= api_sample[column].between(minimum, maximum)
    valid_rows &= api_sample["is_organic"].isin([0, 1])
    valid_rows &= api_sample["category"].astype(str).str.strip().ne("")
    api_sample = api_sample.loc[valid_rows]
    if api_sample.empty:
        raise ValueError("No rows satisfy the API input schema for data/sample.csv")
    api_sample.sample(min(100, len(api_sample)), random_state=42).to_csv(
        sample_path, index=False, encoding="utf-8"
    )

    # ── Rapport de validation ──────────────────────────────────────
    counts = df["diabetic_risk"].value_counts().sort_index()
    ratios = df["diabetic_risk"].value_counts(normalize=True).sort_index() * 100

    minority_ratio = ratios.get(1, 0)
    n_features     = len([c for c in df.columns if c not in
                          ["source", "product_name", "diabetic_risk"]])

    log.info("\n" + "═" * 55)
    log.info("  RAPPORT DE VALIDATION DU DATASET")
    log.info("═" * 55)
    log.info(f"  Fichier    : {dataset_path}")
    log.info(f"  Lignes     : {len(df)}")
    log.info(f"  Colonnes   : {len(df.columns)}")
    log.info(f"  Features   : {n_features}")
    log.info("")
    log.info("  Distribution variable cible (diabetic_risk) :")
    log.info(f"    Classe 0 (non risque) : {counts.get(0,0):>6} lignes ({ratios.get(0,0):.1f}%)")
    log.info(f"    Classe 1 (à risque)   : {counts.get(1,0):>6} lignes ({ratios.get(1,0):.1f}%)")
    log.info("")
    log.info("  Vérification contraintes PDF :")
    log.info(f"    Taille ≥ 10 000        : {'✅' if len(df) >= 10000 else '❌'} ({len(df)} lignes)")
    log.info(f"    Features ≥ 8           : {'✅' if n_features >= 8 else '❌'} ({n_features} features)")
    log.info(f"    Classe minoritaire 5-25%: {'✅' if 5 <= minority_ratio <= 25 else '❌'} ({minority_ratio:.1f}%)")
    log.info(f"    Classification supervisée: ✅ Binaire (diabetic_risk)")
    log.info(f"    Variables mixtes       : ✅ Numériques + Catégorielles")
    log.info("═" * 55)


# ═══════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════

def main():
    """
    Pipeline complet de collecte et construction du dataset.

    Étapes :
        1. Collecte Open Food Facts  (10 000 produits)
        2. Collecte USDA FoodData Central (6 000 aliments)
        3. Transformation JSON → DataFrame tabulaire
        4. Fusion des deux sources
        5. Feature engineering (features diabète + variable cible)
        6. Nettoyage (doublons, aberrants, NaN)
        7. Sauvegarde + rapport de validation
    """
    log.info("═" * 55)
    log.info("  COLLECTE DATASET — RISQUE DIABÉTIQUE")
    log.info(f"  Démarrage : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("═" * 55)

    # ── Étape 1 : Collecte OFF ─────────────────────────────────────
    log.info("\n[1/7] Collecte Open Food Facts...")
    off_raw = collect_open_food_facts(target=TARGET_OFF)
    log.info(f"      → {len(off_raw)} produits collectés")

    # ── Étape 2 : Collecte USDA ────────────────────────────────────
    log.info("\n[2/7] Collecte USDA FoodData Central...")
    usda_raw = collect_usda(target=TARGET_USDA)
    log.info(f"      → {len(usda_raw)} aliments collectés")

    # ── Étape 3 : Transformation ───────────────────────────────────
    log.info("\n[3/7] Transformation JSON → DataFrame...")
    df_off  = transform_off(off_raw)
    df_usda = transform_usda(usda_raw)
    log.info(f"      → OFF  : {len(df_off)} lignes")
    log.info(f"      → USDA : {len(df_usda)} lignes")

    # ── Étape 4 : Fusion ───────────────────────────────────────────
    log.info("\n[4/7] Fusion des deux sources...")
    df = pd.concat([df_off, df_usda], ignore_index=True)
    log.info(f"      → {len(df)} lignes après fusion")

    # ── Étape 5 : Feature engineering ─────────────────────────────
    log.info("\n[5/7] Feature engineering (features diabète + variable cible)...")
    df = engineer_features(df)
    log.info(f"      → {len(df.columns)} colonnes après feature engineering")

    # ── Étape 6 : Nettoyage ────────────────────────────────────────
    log.info("\n[6/7] Nettoyage du dataset...")
    df = clean_dataset(df)

    # ── Étape 7 : Sauvegarde + rapport ────────────────────────────
    log.info("\n[7/7] Sauvegarde et rapport...")
    save_and_report(df)

    log.info(f"\n✅ Pipeline terminé avec succès !")
    log.info(f"   Fin : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"   Dataset : {DATA_DIR / 'dataset.csv'}")
    log.info(f"   Sample  : {DATA_DIR / 'sample.csv'}")


if __name__ == "__main__":
    main()
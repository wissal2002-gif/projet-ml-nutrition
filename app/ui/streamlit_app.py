"""
streamlit_app.py
================
Interface utilisateur Streamlit pour la prédiction du risque diabétique.
Communique avec l'API FastAPI via HTTP.

Auteur  : Wissal & Imane
Date    : 2025-2026
"""

import streamlit as st
import requests
import pandas as pd
import json
import io

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
# Remplace :
API_URL = "http://api:8000"  # Docker network

# Par :
API_URL = "http://localhost:8000"  # Local dev

st.set_page_config(
    page_title="🍎 Risque Diabétique Alimentaire",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS CUSTOM
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #065A82, #028090);
        padding: 20px; border-radius: 10px; margin-bottom: 20px;
        color: white; text-align: center;
    }
    .risk-high {
        background: #FEF2F2; border: 2px solid #DC2626;
        border-radius: 10px; padding: 20px; text-align: center;
    }
    .risk-low {
        background: #F0FDF4; border: 2px solid #059669;
        border-radius: 10px; padding: 20px; text-align: center;
    }
    .metric-card {
        background: #F8FAFC; border-radius: 8px;
        padding: 15px; border-left: 4px solid #028090;
    }
    .stButton > button {
        background: linear-gradient(135deg, #028090, #02C39A);
        color: white; border: none; border-radius: 8px;
        padding: 10px 30px; font-size: 16px; font-weight: bold;
        width: 100%; cursor: pointer;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — NAVIGATION
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/200x80/065A82/FFFFFF?text=DiabetAlert", width=200)
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔍 Prédiction unitaire", "📁 Prédiction par lot", "ℹ️ À propos du modèle"],
        index=0
    )
    st.markdown("---")

    # Health check
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        if resp.status_code == 200 and resp.json().get("model_loaded"):
            st.success("🟢 API opérationnelle")
        else:
            st.warning("🟡 API dégradée")
    except Exception:
        st.error("🔴 API non disponible")

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🍎 DiabetAlert — Prédiction du Risque Diabétique</h1>
    <p>Identifiez rapidement si un aliment est à risque glycémique pour les personnes diabétiques</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — PRÉDICTION UNITAIRE
# ═══════════════════════════════════════════════════════════════
if page == "🔍 Prédiction unitaire":

    st.subheader("Saisissez les informations nutritionnelles de l'aliment")
    st.caption("Toutes les valeurs sont pour 100g de produit")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🍬 Glucides & Sucres**")
        carbohydrates_g = st.number_input(
            "Glucides (g/100g)", min_value=0.0, max_value=100.0, value=30.0, step=0.1)
        sugars_g = st.number_input(
            "Sucres simples (g/100g)", min_value=0.0, max_value=100.0, value=15.0, step=0.1)
        fiber_g = st.number_input(
            "Fibres (g/100g)", min_value=0.0, max_value=50.0, value=2.0, step=0.1)
        energy_kcal = st.number_input(
            "Énergie (kcal/100g)", min_value=0.0, max_value=900.0, value=250.0, step=1.0)

    with col2:
        st.markdown("**🧈 Lipides & Protéines**")
        fat_g = st.number_input(
            "Lipides (g/100g)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
        saturated_fat_g = st.number_input(
            "Graisses saturées (g/100g)", min_value=0.0, max_value=100.0, value=3.0, step=0.1)
        proteins_g = st.number_input(
            "Protéines (g/100g)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)
        salt_g = st.number_input(
            "Sel (g/100g)", min_value=0.0, max_value=50.0, value=0.5, step=0.1)

    with col3:
        st.markdown("**🏷️ Qualité nutritionnelle**")
        nova_group = st.selectbox(
            "Nova Group (transformation)",
            options=[1.0, 2.0, 3.0, 4.0],
            format_func=lambda x: {
                1.0: "1 — Non transformé (fruits, légumes...)",
                2.0: "2 — Ingrédients culinaires",
                3.0: "3 — Transformé (conserves, fromage...)",
                4.0: "4 — Ultra-transformé (chips, sodas...)"
            }[x],
            index=2
        )
        nutriscore_numeric = st.selectbox(
            "Nutri-Score",
            options=[1, 2, 3, 4, 5],
            format_func=lambda x: {
                1: "A — Excellent", 2: "B — Bon",
                3: "C — Moyen", 4: "D — Mauvais", 5: "E — Très mauvais"
            }[x],
            index=2
        )
        additives_count = st.number_input(
            "Nombre d'additifs", min_value=0, max_value=50, value=2, step=1)

    st.markdown("---")
    predict_btn = st.button("🔍 Analyser le risque diabétique", use_container_width=True)

    if predict_btn:
        payload = {
            "energy_kcal":       energy_kcal,
            "carbohydrates_g":   carbohydrates_g,
            "sugars_g":          sugars_g,
            "fat_g":             fat_g,
            "saturated_fat_g":   saturated_fat_g,
            "proteins_g":        proteins_g,
            "salt_g":            salt_g,
            "fiber_g":           fiber_g,
            "nova_group":        nova_group,
            "nutriscore_numeric": nutriscore_numeric,
            "additives_count":   additives_count
        }

        with st.spinner("Analyse en cours..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if resp.status_code == 200:
                    result = resp.json()
                    pred   = result["prediction"]
                    proba  = result["probability"]
                    label  = result["prediction_label"]
                    conf   = result["confidence"]
                    risk   = result["risk_level"]
                    thresh = result["threshold"]

                    st.markdown("---")
                    st.subheader("📊 Résultat de l'analyse")

                    if pred == 1:
                        st.markdown(f"""
                        <div class="risk-high">
                            <h2>🔴 {label}</h2>
                            <h3>Probabilité de risque : {proba*100:.1f}%</h3>
                            <p>Niveau de risque : <strong>{risk}</strong></p>
                            <p>Confiance : <strong>{conf.upper()}</strong> | Seuil utilisé : {thresh}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.warning("⚠️ Cet aliment présente un risque glycémique élevé pour les personnes diabétiques.")
                    else:
                        st.markdown(f"""
                        <div class="risk-low">
                            <h2>✅ {label}</h2>
                            <h3>Probabilité de risque : {proba*100:.1f}%</h3>
                            <p>Niveau de risque : <strong>{risk}</strong></p>
                            <p>Confiance : <strong>{conf.upper()}</strong> | Seuil utilisé : {thresh}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.success("✅ Cet aliment est compatible avec un régime diabétique.")

                    # Détails
                    with st.expander("📋 Détails nutritionnels saisis"):
                        df_input = pd.DataFrame([payload]).T
                        df_input.columns = ["Valeur"]
                        st.dataframe(df_input, use_container_width=True)

                else:
                    st.error(f"Erreur API : {resp.status_code} — {resp.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Impossible de contacter l'API. Vérifiez qu'elle est démarrée.")
            except Exception as e:
                st.error(f"❌ Erreur : {str(e)}")

# ═══════════════════════════════════════════════════════════════
# PAGE 2 — PRÉDICTION PAR LOT
# ═══════════════════════════════════════════════════════════════
elif page == "📁 Prédiction par lot":

    st.subheader("📁 Prédiction par lot — Upload CSV")
    st.info("Uploadez un fichier CSV contenant les colonnes nutritionnelles. Le fichier sera enrichi des prédictions.")

    # Template CSV
    template_data = {
        "energy_kcal": [450.0, 85.0],
        "carbohydrates_g": [65.0, 12.0],
        "sugars_g": [35.0, 2.0],
        "fat_g": [15.0, 3.0],
        "saturated_fat_g": [5.0, 0.5],
        "proteins_g": [6.0, 8.0],
        "salt_g": [0.8, 0.2],
        "fiber_g": [1.5, 3.0],
        "nova_group": [4.0, 1.0],
        "nutriscore_numeric": [4, 2],
        "additives_count": [8, 0]
    }
    template_df = pd.DataFrame(template_data)

    col1, col2 = st.columns(2)
    with col1:
        csv_template = template_df.to_csv(index=False)
        st.download_button(
            "📥 Télécharger le template CSV",
            data=csv_template,
            file_name="template_aliments.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader(
        "Choisissez votre fichier CSV",
        type=["csv"],
        help="Le CSV doit contenir les colonnes nutritionnelles"
    )

    if uploaded_file:
        df_preview = pd.read_csv(uploaded_file)
        st.write(f"Fichier chargé : **{len(df_preview)} aliments**")
        st.dataframe(df_preview.head(), use_container_width=True)

        if st.button("🚀 Lancer les prédictions", use_container_width=True):
            with st.spinner(f"Analyse de {len(df_preview)} aliments..."):
                try:
                    uploaded_file.seek(0)
                    resp = requests.post(
                        f"{API_URL}/predict/batch",
                        files={"file": ("data.csv", uploaded_file, "text/csv")},
                        timeout=60
                    )
                    if resp.status_code == 200:
                        result_df = pd.read_csv(io.StringIO(resp.content.decode("utf-8")))
                        at_risk = (result_df["diabetic_risk"] == 1).sum()

                        st.success(f"✅ Analyse terminée ! {at_risk}/{len(result_df)} aliments à risque ({at_risk/len(result_df)*100:.1f}%)")

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total analysés", len(result_df))
                        col2.metric("À risque 🔴", at_risk)
                        col3.metric("Non risque ✅", len(result_df) - at_risk)

                        st.dataframe(result_df[["diabetic_risk","risk_probability","risk_label"]].head(20),
                                    use_container_width=True)

                        st.download_button(
                            "📥 Télécharger les résultats",
                            data=resp.content,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                    else:
                        st.error(f"Erreur API : {resp.status_code}")

                except requests.exceptions.ConnectionError:
                    st.error("❌ API non disponible.")
                except Exception as e:
                    st.error(f"❌ Erreur : {str(e)}")

# ═══════════════════════════════════════════════════════════════
# PAGE 3 — À PROPOS DU MODÈLE
# ═══════════════════════════════════════════════════════════════
elif page == "ℹ️ À propos du modèle":

    st.subheader("ℹ️ Informations sur le modèle")

    try:
        resp = requests.get(f"{API_URL}/model/info", timeout=5)
        if resp.status_code == 200:
            info = resp.json()

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**📊 Performance sur le jeu de test**")
                metrics = {
                    "F1-score": info["f1_test"],
                    "Recall": info["recall_test"],
                    "Precision": info["precision_test"],
                    "PR-AUC": info["pr_auc_test"]
                }
                for name, val in metrics.items():
                    st.metric(name, f"{val:.4f}")

            with col2:
                st.markdown("**⚙️ Configuration du modèle**")
                st.write(f"**Type :** {info['model_type']}")
                st.write(f"**Version :** {info['version']}")
                st.write(f"**Seuil optimal :** {info['threshold']}")
                st.write(f"**Nb features :** {info['n_features']}")

            st.markdown("---")
            st.markdown("**📋 Features utilisées**")
            st.write(info["features"])

    except Exception:
        st.error("❌ Impossible de récupérer les infos du modèle.")

    st.markdown("---")
    st.markdown("""
    ### ⚠️ Limites du modèle

    - Ce modèle est basé sur des données nutritionnelles publiques (Open Food Facts + USDA).
    - Il ne remplace pas l'avis d'un médecin ou d'un diététicien.
    - Les prédictions sont optimisées pour minimiser les faux négatifs (seuil = 0.16).
    - Nova Group manquant pour ~35% des produits → imputation par le mode.

    ### 📚 Sources

    - **Open Food Facts** : world.openfoodfacts.org
    - **USDA FoodData Central** : fdc.nal.usda.gov
    - **Référence médicale** : ADA (American Diabetes Association)
    """)

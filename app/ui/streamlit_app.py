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
import os

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="DiabetAlert — risque synthétique",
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
    <h1>DiabetAlert — Classification d'un risque glycémique synthétique</h1>
    <p>Prototype pédagogique : le modèle apprend à reproduire une étiquette créée par une règle.</p>
</div>
""", unsafe_allow_html=True)
st.warning(
    "Le résultat indique l'étiquette (0 ou 1) que le modèle associe aux caractéristiques "
    "saisies. Ce n'est ni une mesure de glycémie ni une estimation du risque de diabète."
)

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — PRÉDICTION UNITAIRE
# ═══════════════════════════════════════════════════════════════
if page == "🔍 Prédiction unitaire":

    st.subheader("Saisissez les variables utilisées par le modèle expérimental")
    st.caption("Les variables ayant servi à créer la cible sont exclues du modèle.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Valeurs nutritionnelles pour 100 g**")
        fat_g = st.number_input(
            "Lipides (g/100g)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
        saturated_fat_g = st.number_input(
            "Graisses saturées (g/100g)", min_value=0.0, max_value=100.0, value=3.0, step=0.1)
        salt_g = st.number_input(
            "Sel (g/100g)", min_value=0.0, max_value=50.0, value=0.5, step=0.1)
        additives_count = st.number_input(
            "Nombre d'additifs", min_value=0, max_value=50, value=2, step=1)

    with col2:
        st.markdown("**Métadonnées produit**")
        is_organic = st.checkbox("Produit biologique", value=False)
        category = st.text_input(
            "Catégorie du produit",
            value="snacks",
            help="Exemples : snacks, beverages, dairies, Candy.",
        )

    st.markdown("---")
    predict_btn = st.button("Classer (expérimental)", use_container_width=True)

    if predict_btn:
        payload = {
            "fat_g":             fat_g,
            "saturated_fat_g":   saturated_fat_g,
            "salt_g":            salt_g,
            "additives_count":   additives_count,
            "is_organic":        int(is_organic),
            "category":          category,
        }

        with st.spinner("Analyse en cours..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if resp.status_code == 200:
                    result = resp.json()
                    pred   = result["prediction"]
                    proba  = result["probability"]
                    label  = result["prediction_label"]
                    thresh = result["threshold"]

                    st.markdown("---")
                    st.subheader("Résultat de classification synthétique")

                    if pred == 1:
                        st.markdown(f"""
                        <div class="risk-high">
                            <h2>🔴 {label}</h2>
                            <h3>Score de classe 1 : {proba*100:.1f}%</h3>
                            <p>Seuil de décision : {thresh}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="risk-low">
                            <h2>✅ {label}</h2>
                            <h3>Score de classe 1 : {proba*100:.1f}%</h3>
                            <p>Seuil de décision : {thresh}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    st.info(result["target_note"])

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

    st.subheader("📁 Classification par lot — Upload CSV")
    st.info(
        "Le CSV doit contenir fat_g, saturated_fat_g, salt_g, additives_count, "
        "is_organic et category. Le modèle renvoie une classe synthétique, pas un diagnostic."
    )

    # Template CSV
    template_data = {
        "fat_g": [15.0, 3.0],
        "saturated_fat_g": [5.0, 0.5],
        "salt_g": [0.8, 0.2],
        "additives_count": [8, 0],
        "is_organic": [0, 1],
        "category": ["snacks", "beverages"],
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
        help="Le CSV doit contenir les six colonnes du nouveau modèle expérimental."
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
                        at_risk = (result_df["synthetic_class"] == 1).sum()

                        st.success(
                            f"Classification terminée : classe synthétique 1 pour "
                            f"{at_risk}/{len(result_df)} aliments "
                            f"({at_risk/len(result_df)*100:.1f}%)."
                        )

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total analysés", len(result_df))
                        col2.metric("Classe synthétique 1", at_risk)
                        col3.metric("Classe synthétique 0", len(result_df) - at_risk)

                        st.dataframe(result_df[["synthetic_class","class1_probability","synthetic_class_label"]].head(20),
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
                st.markdown("**📊 Évaluation sur la cible synthétique (test)**")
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
            st.info(info["target_note"])

    except Exception:
        st.error("❌ Impossible de récupérer les infos du modèle.")

    st.markdown("---")
    st.markdown("""
    ### ⚠️ Limites du modèle

    - La cible d'entraînement est une règle synthétique et non une mesure glycémique clinique.
    - Les scores et classes ne constituent pas un avis médical et ne doivent pas guider un traitement.
    - Le modèle utilise seulement les lipides, les graisses saturées, le sel, le nombre d'additifs, le statut biologique et la catégorie.
    - Une catégorie absente de l'entraînement est traitée comme inconnue par l'encodeur.

    ### 📚 Sources

    - **Open Food Facts** : world.openfoodfacts.org
    - **USDA FoodData Central** : fdc.nal.usda.gov
    """)

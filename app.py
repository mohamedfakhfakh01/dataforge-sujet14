# app.py · DataForge · Sujet 14 : qualité d'une question Stack Overflow
# Lancer en local : streamlit run app.py
import re

import joblib
import pandas as pd
import streamlit as st

from preparation import ajouter_variables  # la même préparation que dans le notebook

st.set_page_config(page_title="Ma question sera-t-elle bien reçue ?", page_icon="💬")


# 1. Charger le Pipeline (TF-IDF + variables simples + modèle) une seule fois
@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")


modele = charger_modele()

NOMS = {"HQ": "Bonne question", "LQ_EDIT": "Faible : sera modifiée", "LQ_CLOSE": "Faible : risque d'être fermée"}
CONSEILS = {
    "HQ": "La question semble claire et complète : vous pouvez la publier.",
    "LQ_EDIT": "Reformulez avant de publier : un titre plus précis, le code bien formaté, le problème décrit.",
    "LQ_CLOSE": "Risque de fermeture : ajoutez un exemple de code minimal, l'erreur exacte et ce que vous avez déjà essayé.",
}

# 2. Titre et explication
st.title("💬 Ma question Stack Overflow sera-t-elle bien reçue ?")
st.write("Collez votre question **avant de la publier**. Le modèle (régression logistique sur TF-IDF) estime "
         "si elle sera bien reçue (HQ), modifiée par la communauté (LQ_EDIT) ou fermée (LQ_CLOSE).")

# 3. Le formulaire : les trois informations que le modèle utilise
titre = st.text_input("Titre de la question", max_chars=300)
corps = st.text_area("Corps de la question (texte et code)", height=220)
tags = st.text_input("Tags, séparés par des espaces (exemple : python pandas)")

# 4. Vérifier la saisie (refuser les saisies absurdes), puis prédire
if st.button("Analyser ma question"):
    liste_tags = tags.lower().split()
    erreurs = []
    if len(titre.strip()) < 10:
        erreurs.append("Le titre doit contenir au moins 10 caractères.")
    if len(corps.strip()) < 30:
        erreurs.append("Le corps doit contenir au moins 30 caractères.")
    if not 1 <= len(liste_tags) <= 5:
        erreurs.append("Indiquez entre 1 et 5 tags.")
    elif any(not re.fullmatch(r"[a-z0-9.+#-]{1,35}", t) for t in liste_tags):
        erreurs.append("Un tag ne contient que des lettres, des chiffres et . + # - (exemples : c#, c++, node.js).")

    if erreurs:
        for e in erreurs:
            st.error(e)
    else:
        question = pd.DataFrame([{"Title": titre.strip(), "Body": corps,
                                  "Tags": "".join(f"<{t}>" for t in liste_tags)}])
        probas = modele.predict_proba(ajouter_variables(question))[0]
        classe = modele.classes_[probas.argmax()]
        st.subheader(f"Prédiction : {NOMS[classe]} ({classe})")
        colonnes = st.columns(len(modele.classes_))
        for col, c, p in zip(colonnes, modele.classes_, probas):
            col.metric(c, f"{p:.0%}")
        if classe == "HQ":
            st.success(CONSEILS[classe])
        else:
            st.warning(CONSEILS[classe])

# 5. Les limites, toujours visibles
st.caption("Limites : modèle appris sur 48 000 questions Stack Overflow de 2016 à 2020, en anglais ; "
           "F1 macro de 0,71 sur 12 000 questions de test ; il confond souvent LQ_EDIT et LQ_CLOSE "
           "et juge en partie la technologie (tags). Outil d'aide à la rédaction, jamais de décision automatique.")

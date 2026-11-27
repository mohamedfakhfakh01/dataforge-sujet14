"""preparation.py · La même préparation pour le notebook (partie 3) et pour l'application Streamlit.

Une seule source de vérité : le notebook entraîne le modèle avec ces fonctions, et app.py les réutilise
pour préparer la question tapée par l'utilisateur exactement de la même façon.
"""
import html
import re

import pandas as pd

COLONNES_NUM = ["title_len", "body_len", "n_words", "n_tags", "has_code", "title_has_qmark"]
COLONNES_TEXTE = ["Title", "body_text", "Tags"]


def is_html(s):
    # le format HTML se reconnaît au fait que le texte commence par une balise
    return str(s).lstrip().startswith("<")


def normalize(body):
    """Copie fidèle de la fonction normalize de la partie 1 : (texte sans code, contient du code)."""
    s = str(body)
    if is_html(s):
        has_code = int(bool(re.search(r"<code>|<pre", s)))
        s = re.sub(r"<pre.*?>.*?</pre>", " ", s, flags=re.S)
        s = re.sub(r"<code>.*?</code>", " ", s, flags=re.S)
        s = re.sub(r"<[^>]+>", " ", s)
    else:  # texte brut / Markdown
        has_code = int(bool(re.search(r"(?m)^(?: {4}|\t)\S", s) or "`" in s))
        s = re.sub(r"```.*?```", " ", s, flags=re.S)
        s = re.sub(r"(?m)^(?: {4}|\t).*$", " ", s)
        s = re.sub(r"`[^`]*`", " ", s)
    s = re.sub(r"\s+", " ", html.unescape(s)).strip()
    return s, has_code


def retirer_restes(texte):
    """Correction du J3 : retire les restes de format qui trahissaient la classe LQ_EDIT.

    - les images Markdown en entier (![enter image description here][1]) et la phrase automatique
      « enter image description here » : en HTML, ce texte est caché dans la balise <img> ;
    - les adresses web (liens d'images imgur, liens http) ;
    - les définitions et appels de liens Markdown ([1]: ..., [texte][1]) ;
    - les balises restées dans le texte brut (<br>, <img ...>).
    """
    s = re.sub(r"!\[[^\]]*\](?:\[[^\]]*\]|\([^)]*\))?", " ", str(texte))  # images Markdown
    s = re.sub(r"enter image description here", " ", s, flags=re.I)        # texte automatique de Stack Overflow
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\[[^\]]*\]:\s*\S*", " ", s)            # [1]: (adresse déjà retirée)
    s = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", s)     # [texte][1] -> texte
    s = re.sub(r"\[([^\]]*)\]\(\s*\)", r"\1", s)        # [texte]() -> texte
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ajouter_variables(df, corriger=True):
    """Calcule les colonnes utilisées par le modèle à partir de Title, Body et Tags."""
    res = df["Body"].apply(normalize)
    out = pd.DataFrame(index=df.index)
    out["Title"] = df["Title"].fillna("").astype(str)
    out["Tags"] = df["Tags"].fillna("").astype(str)
    out["body_text"] = res.str[0]
    if corriger:
        out["body_text"] = out["body_text"].apply(retirer_restes)
    out["has_code"] = res.str[1]
    out["body_len"] = out["body_text"].str.len()
    out["n_words"] = out["body_text"].str.split().str.len()
    out["title_len"] = out["Title"].str.len()
    out["n_tags"] = out["Tags"].str.count("<")
    out["title_has_qmark"] = out["Title"].str.contains(r"\?").astype(int)
    return out[COLONNES_NUM + COLONNES_TEXTE]

# validation_utils.py
import re
import numpy as np
import pandas as pd

# ---------- Helpers ----------
def has_special_chars(s: str) -> int:
    return int(bool(re.search(r"[^\w\s\-@\.]", str(s))))

def is_valid_cin(cin: str) -> int:
    """
    1–2 lettres majuscules, puis un chiffre non nul [1-9],
    puis 5–6 chiffres => total chiffres = 6–7.
    Ex: AB123456 (OK), AB012345 (KO).
    """
    return int(bool(re.fullmatch(r"^[A-Z]{1,2}[1-9][0-9]{5,6}$", str(cin).strip())))

def is_valid_email(email: str) -> int:
    return int(bool(re.fullmatch(r"[^@]+@[^@]+\.[^@]+", str(email))))

def clean_phone(phone: str) -> str:
    return re.sub(r"\D", "", str(phone))

# ---------- Feature engineering (retourne un DF complet, pas seulement X) ----------
def build_features(sample_data: pd.DataFrame) -> pd.DataFrame:
    df = sample_data.copy()

    # Types sûrs
    df["first_name"] = df.get("first_name", "").astype(str)
    df["last_name"]  = df.get("last_name", "").astype(str)
    df["email"]      = df.get("email", "").astype(str)
    df["phone"]      = df.get("phone", "").astype(str)
    df["cin"]        = df.get("cin", "").astype(str).str.upper()

    # --- Noms
    df["first_name_len"] = df["first_name"].str.len()
    df["last_name_len"]  = df["last_name"].str.len()
    df["first_name_too_short"] = (df["first_name_len"] < 2).astype(int)
    df["last_name_too_short"]  = (df["last_name_len"] < 2).astype(int)
    df["first_name_has_digit"] = df["first_name"].str.contains(r"\d", na=False).astype(int)
    df["last_name_has_digit"]  = df["last_name"].str.contains(r"\d", na=False).astype(int)
    df["first_name_has_special"] = df["first_name"].apply(has_special_chars).astype(int)
    df["last_name_has_special"]  = df["last_name"].apply(has_special_chars).astype(int)
    df["first_name_starts_upper"] = df["first_name"].str[:1].str.isupper().fillna(False).astype(int)
    df["last_name_starts_upper"]  = df["last_name"].str[:1].str.isupper().fillna(False).astype(int)

    # --- Email
    df["email_len"]  = df["email"].str.len()
    df["email_valid_format"] = df["email"].apply(is_valid_email).astype(int)
    df["email_digit_count"] = df["email"].apply(lambda x: sum(c.isdigit() for c in x))
    df["email_has_forbidden_chars"] = df["email"].str.contains(r"[^\w\.\@\-\+]", na=False).astype(int)
    df["email_domain"] = df["email"].apply(lambda x: x.split("@")[-1] if "@" in x else "unknown")
    known_domains = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"]
    df["email_known_domain"] = df["email_domain"].apply(lambda d: 1 if d in known_domains else 0)

    # --- Téléphone
    df["phone_clean"]  = df["phone"].apply(clean_phone)
    df["phone_length"] = df["phone_clean"].str.len()
    df["phone_starts_06_07"] = df["phone_clean"].str.startswith(("06", "07")).astype(int)
    df["phone_has_letter"] = df["phone"].str.contains(r"[a-zA-Z]", na=False).astype(int)
    df["phone_has_special"] = df["phone"].apply(has_special_chars).astype(int)
    df["phone_too_short"] = (df["phone_length"] < 9).astype(int)
    df["phone_too_long"]  = (df["phone_length"] > 15).astype(int)
    df["phone_is_numeric"] = df["phone_clean"].str.match(r"^\d+$", na=False).astype(int)

    # --- CIN
    df["cin_length"] = df["cin"].str.len()
    df["cin_too_short"] = (df["cin_length"] < 7).astype(int)
    df["cin_too_long"]  = (df["cin_length"] > 9).astype(int)
    df["cin_has_forbidden_chars"] = df["cin"].str.contains(r"[^A-Z0-9]", na=False).astype(int)
    df["cin_regex_match"] = df["cin"].apply(is_valid_cin).astype(int)
    # 3e caractère (index 2) ne doit pas être '0' si présent
    df["cin_leading_zero_after_letters"] = (
        df["cin"].str.len().ge(3) & df["cin"].str[2].eq("0")
    ).astype(int)

    # --- Global
    df["fullname_special_count"] = (df["first_name"] + df["last_name"]).apply(
        lambda x: len(re.findall(r"[^\w\s\-]", x))
    )

    # Erreurs "comptées"
    error_cols = [
        "first_name_has_digit", "last_name_has_digit",
        "first_name_has_special", "last_name_has_special",
        "first_name_too_short", "last_name_too_short",
        "email_has_forbidden_chars", "email_digit_count",
        "phone_has_letter", "phone_has_special",
        "phone_too_short", "phone_too_long",
        "cin_has_forbidden_chars", "cin_too_short", "cin_too_long",
        "cin_leading_zero_after_letters"
    ]
    df["error_count"] = df[error_cols].sum(axis=1)
    return df

# ---------- Mise en forme X (pour modèle) ----------
def to_model_matrix(df_full: pd.DataFrame, features: list) -> pd.DataFrame:
    # Crée toute feature manquante à 0, garde l'ordre exact
    X = pd.DataFrame(index=df_full.index)
    for col in features:
        X[col] = df_full[col] if col in df_full.columns else 0
    return X.astype(float)

# ---------- Prédiction + confiance (robuste à l'ordre des classes) ----------
def predict_with_confidence(model, X_data: pd.DataFrame, threshold: float = 0.5, label_encoder=None):
    proba = model.predict_proba(X_data)

    # index de la proba pour la classe "valide"
    pos_index = 1
    try:
        if label_encoder is not None and "valide" in label_encoder.classes_:
            code_valide = int(np.where(label_encoder.classes_ == "valide")[0][0])  # 0 ou 1
            pos_index = int(np.where(model.classes_ == code_valide)[0][0])
    except Exception:
        pos_index = 1  # fallback

    preds = (proba[:, pos_index] >= threshold).astype(int)
    confidence = proba.max(axis=1)
    return preds, confidence

# ---------- Détection champs invalides pour l'UI ----------
def detect_invalid_fields(row: pd.Series) -> list:
    invalid = []

    # Prénom
    if row.get("first_name_too_short", 0) or row.get("first_name_has_special", 0) or row.get("first_name_has_digit", 0):
        invalid.append("First name")

    # Nom
    if row.get("last_name_too_short", 0) or row.get("last_name_has_special", 0) or row.get("last_name_has_digit", 0):
        invalid.append("Last name")

    # Email
    if (row.get("email_valid_format", 1) == 0 or
        row.get("email_has_forbidden_chars", 0) or
        row.get("email_known_domain", 1) == 0):
        invalid.append("Email")

    # Téléphone
    if (row.get("phone_is_numeric", 1) == 0 or
        row.get("phone_has_letter", 0) or
        row.get("phone_too_short", 0) or
        row.get("phone_too_long", 0)):
        invalid.append("Phone")

    # CIN (inclut la règle du zéro)
    if (row.get("cin_regex_match", 1) == 0 or
        row.get("cin_has_forbidden_chars", 0) or
        row.get("cin_too_short", 0) or
        row.get("cin_too_long", 0) or
        row.get("cin_leading_zero_after_letters", 0)):
        invalid.append("CIN")

    return invalid

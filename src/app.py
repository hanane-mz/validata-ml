# app.py
from flask import Flask, render_template, request, jsonify
import os
import joblib
import pandas as pd

from validation_utils import (
    build_features,
    to_model_matrix,
    predict_with_confidence,
    detect_invalid_fields,
)

app = Flask(__name__)

# ---------- Chargement modèle / artefacts ----------
try:
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    threshold = float(joblib.load(os.path.join(MODEL_DIR, "threshold.joblib")))
    features = joblib.load(os.path.join(MODEL_DIR, "features.joblib"))  # list[str]
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
except Exception as e:
    print(f"[BOOT] Error loading artefacts: {e}")
    raise

# ---------- Routes ----------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1) Récupération du formulaire
        data = {
            "first_name": [request.form.get("first_name", "")],
            "last_name":  [request.form.get("last_name", "")],
            "email":      [request.form.get("email", "")],
            "phone":      [request.form.get("phone", "")],
            "cin":        [request.form.get("cin", "")],
        }
        raw_df = pd.DataFrame(data)

        # 2) Features complètes (diagnostic) + matrice modèle
        full_df = build_features(raw_df)
        X = to_model_matrix(full_df, features)

        # 3) Prédiction + statut du modèle
        preds, conf = predict_with_confidence(model, X, threshold, label_encoder)
        model_status = label_encoder.inverse_transform([preds[0]])[0]

        # 4) Règles → champs invalides
        invalid_fields = detect_invalid_fields(full_df.iloc[0])

        # 5) Politique décisionnelle: règles > modèle
        final_status = "invalide" if len(invalid_fields) > 0 else model_status

        result = {
            "status": final_status,
            "confidence": float(conf[0]),
            "invalid_fields": invalid_fields,
            # (option de debug utile côté front si tu veux l'afficher)
            # "model_status": model_status
        }
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Flask dev server
    app.run(debug=True)


#https://datarade.ai/data-products/b2b-email-data-global-coverage-170-million-emails-perso-forager-ai
#https://github.com/Mithileysh/Email-Datasets/tree/master/Enron%20Datasets/SQL%20Queries
#https://www.kaggle.com/datasets/mazenalattar/personal-information-dataset
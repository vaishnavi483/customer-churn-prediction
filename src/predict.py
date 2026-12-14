from pathlib import Path
from typing import Any
import pandas as pd
from joblib import load

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_pipeline.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python src/train.py` first."
        )
    return load(MODEL_PATH)


def predict_customer(customer_data: dict[str, Any], model=None) -> dict[str, Any]:
    """Predict churn label and probability for a single customer dictionary."""
    pipeline = model if model is not None else load_model()
    df = pd.DataFrame([customer_data])
    churn_prob = float(pipeline.predict_proba(df)[0, 1])
    churn_pred = int(churn_prob >= 0.5)
    return {
        "churn_prediction": churn_pred,
        "churn_label": "Likely to Churn" if churn_pred == 1 else "Likely to Stay",
        "churn_probability": churn_prob,
    }
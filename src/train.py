from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "churn.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "support_tickets_3m"]
CATEGORICAL_COLS = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]
TARGET_COL = "Churn"


def create_synthetic_data(n_rows: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Fallback dataset so the pipeline runs immediately without an external CSV."""
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n_rows)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )
    internet = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_rows,
        p=[0.30, 0.50, 0.20],
    )
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_rows,
        p=[0.35, 0.20, 0.22, 0.23],
    )
    paperless = rng.choice(["Yes", "No"], size=n_rows, p=[0.60, 0.40])
    tickets = rng.poisson(lam=1.2, size=n_rows)

    base_charge = np.where(internet == "Fiber optic", 75.0, np.where(internet == "DSL", 48.0, 22.0))
    monthly_charges = np.round(base_charge + rng.normal(0, 8, size=n_rows), 2).clip(18.0, 120.0)
    total_charges = np.round(tenure * monthly_charges + rng.normal(0, 40, size=n_rows), 2).clip(18.0, None)

    # Higher churn probability for short tenure, month-to-month contracts, and more tickets
    logit = (
        -1.1
        - 0.04 * tenure
        + np.where(contract == "Month-to-month", 1.15, np.where(contract == "One year", 0.1, -0.7))
        + 0.35 * tickets
        + 0.01 * (monthly_charges - 50.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(size=n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "support_tickets_3m": tickets,
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment,
            "PaperlessBilling": paperless,
            TARGET_COL: churn,
        }
    )

    # Introduce a few missing values to verify imputation works cleanly
    missing_idx = rng.choice(n_rows, size=15, replace=False)
    df.loc[missing_idx[:8], "TotalCharges"] = np.nan
    df.loc[missing_idx[8:], "Contract"] = np.nan
    return df


def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        # Support Telco-style "Yes"/"No" target if present
        if df[TARGET_COL].dtype == object:
            df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "support_tickets_3m" not in df.columns:
            df["support_tickets_3m"] = 0
        if "PaperlessBilling" not in df.columns:
            df["PaperlessBilling"] = "No"
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        return df

    print(f"No CSV found at {DATA_PATH}. Generating synthetic dataset for training...")
    return create_synthetic_data()


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )


def main() -> None:
    df = load_dataset().dropna(subset=[TARGET_COL])
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
    }

    best_name = ""
    best_auc = -1.0
    best_pipeline = None

    for name, clf in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, digits=3))
        print(f"ROC-AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipe

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(best_pipeline, MODEL_PATH)
    print(f"\nSaved best model ({best_name}, ROC-AUC={best_auc:.4f}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
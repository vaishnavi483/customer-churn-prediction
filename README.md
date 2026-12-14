A modular, production-oriented Customer Churn Prediction system built around a scikit-learn pipeline, model benchmarking in Jupyter, a training script, and an interactive Streamlit web application.

Project Structure
data/churn.csv: Target dataset location (falls back to a synthetic dataset if not present)

notebooks/eda.ipynb: Exploratory data analysis and cross-validation model benchmarking

src/train.py: Data loading, preprocessing pipeline, cross-validation/training, and model artifact saving

src/predict.py: Prediction service loading the saved model artifact for inference

app.py: Streamlit web UI for interactive churn predictions

models/: Saved trained model/pipeline artifacts (e.g., via joblib)

Tech Stack
Python (3.12+)

Pandas for data manipulation and exploration

Scikit-learn (Pipeline, StratifiedKFold, LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, and evaluation metrics)

Joblib for model serialization

Streamlit for the interactive frontend

Setup
Navigate to the project root (E:\downloads\customer-churn-prediction or /e/downloads/customer-churn-prediction in Git Bash).

Ensure your environment and dependencies (pandas, scikit-learn, joblib, streamlit, ipykernel) are installed.

Place your churn dataset CSV at data/churn.csv (for example, extracted from the Telco Customer Churn dataset archive).

Workflow
Explore & Benchmark (notebooks/eda.ipynb): Run the notebook cells to inspect dataset shape, class balance, and missing values, and benchmark candidate models (LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier) using stratified cross-validation.

Train & Save Model (src/train.py): Run the training script from the project root:

Bash
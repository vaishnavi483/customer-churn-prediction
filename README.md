# Customer Churn Prediction

Predict which telecom customers are likely to leave, so a business can step in before they go.

This project covers the full machine learning workflow: exploring the data, comparing several models, training a final pipeline, and serving predictions through an interactive **Streamlit** web app.

**Live demo:** [Try the app here](https://customer-churn-prediction-159.streamlit.app/)

---

## Problem

Losing customers (churn) costs far more than keeping them. If a company knows *in advance* which customers are at risk, it can offer them discounts, better plans or support before they cancel.

This project builds a model that looks at a customer's account details (contract type, monthly charges, tenure, services used and so on) and predicts whether they are likely to churn.

## Dataset

- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes / No)
- **Class balance:** about 73% stayed and 27% churned, so the data is imbalanced
- **Missing values:** 11 rows in `TotalCharges`, filled in during preprocessing

A small sample (`data/sample_churn.csv`, 200 rows) is included so you can try the project right away. For the full dataset, download it from Kaggle and save it as `data/churn.csv`.

## Approach

1. **Exploratory data analysis**: churn rates by contract, internet service and payment method; distributions of tenure and charges for churned vs retained customers; correlations between the numeric features.
2. **Preprocessing pipeline**: numeric features are imputed and scaled, and categorical features are one-hot encoded, all inside a scikit-learn `Pipeline` so the same steps are applied in training and in the app.
3. **Model benchmarking**: three models compared using 5-fold stratified cross-validation.
4. **Handling imbalance**: `class_weight='balanced'` makes the model pay more attention to the smaller "churned" group.
5. **Deployment**: the best pipeline is saved with `joblib` and loaded by a Streamlit app.

## Results

**Benchmark (5-fold stratified cross-validation):**

| Model                  | Accuracy | Precision | Recall | F1     | ROC-AUC |
|------------------------|----------|-----------|--------|--------|---------|
| **Logistic Regression**| **0.796**| **0.643** | **0.522** | **0.576** | **0.839** |
| HistGradientBoosting   | 0.793    | 0.633     | 0.521  | 0.571  | 0.831   |
| Random Forest          | 0.774    | 0.587     | 0.502  | 0.541  | 0.809   |

Logistic Regression performed best on every metric and was chosen as the final model.

**Effect of class balancing (hold-out test set, 1,409 customers):**

With `class_weight='balanced'`, **recall on churned customers rose from about 0.52 to 0.75**. The model now catches 3 out of 4 customers who are about to leave, at the cost of lower precision (0.52). For churn, this trade-off is usually worth it: contacting a customer who wasn't going to leave costs little, but missing one who was costs a lot.

## Project structure

```
customer-churn-prediction/
├── app.py                  # Streamlit web app
├── data/
│   └── sample_churn.csv    # Small sample of the dataset
├── models/
│   └── churn_pipeline.joblib   # Trained pipeline (created by train.py)
├── notebooks/
│   └── eda.ipynb           # EDA, benchmarking and prototyping
├── src/
│   ├── __init__.py
│   ├── train.py            # Data loading, preprocessing and training
│   └── predict.py          # Prediction helpers
├── requirements.txt
└── README.md
```

## How to run locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/vaishnavi483/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv venv
   source venv/Scripts/activate      # Windows (Git Bash)
   # source venv/bin/activate        # macOS / Linux
   pip install -r requirements.txt
   ```

3. **Add the data**: download the dataset from Kaggle and save it as `data/churn.csv`.

4. **Train the model**
   ```bash
   python src/train.py
   ```

5. **Start the app**
   ```bash
   streamlit run app.py
   ```
   Then open `http://localhost:8501` in your browser.

## Tech stack

- **Python 3.12**
- **pandas** for data handling
- **scikit-learn** for preprocessing, models and evaluation
- **matplotlib** for visualisation
- **joblib** for saving the model
- **Streamlit** for the web app

## Future improvements

- Tune the decision threshold to balance precision and recall for a specific business cost
- Try hyperparameter tuning and models such as XGBoost or LightGBM
- Add model explanations (e.g. SHAP) to show *why* a customer is predicted to churn
- Add automated tests and a CI workflow

## Author

**Vaishnavi**: [GitHub](https://github.com/vaishnavi483)

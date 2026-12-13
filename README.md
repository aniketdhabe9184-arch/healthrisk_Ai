# HealthRisk AI — Streamlit app

A local Streamlit demo with Diabetes and Hypertension prediction tabs.

## Important model audit

The two uploaded pickle files (`Diabetes_model.pkl` and `hypertension_model.pkl`)
were byte-for-byte identical. The supplied notebook's hypertension section also
has two issues: it does not change the target variable to `hypertension`, and it
saves `xgb_model` rather than the hypertension classifier variable.

To avoid presenting a diabetes model as a hypertension model, this project:
- keeps the supplied diabetes XGBoost model;
- reconstructs the diabetes StandardScaler and 8-component PCA from your CSV,
  following the notebook's preprocessing steps;
- trains a corrected hypertension XGBoost classifier with `hypertension` as
  the target and without using hypertension as an input feature.

Corrected hypertension model holdout accuracy: 0.9204 (92.04%).
This is a dataset-specific evaluation metric, not a clinical validation result.

## Files

- `app.py` — Streamlit user interface
- `diabetes_model.pkl` — your supplied diabetes model
- `diabetes_scaler.pkl`, `diabetes_pca.pkl` — reconstructed diabetes preprocessing
- `hypertension_model.pkl` — corrected hypertension model trained from your CSV
- `requirements.txt` — Python dependencies

## Run on Windows (VS Code)

1. Extract this ZIP folder.
2. Open the extracted `HealthRisk_AI_Streamlit` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

5. Install packages:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Start the app:

   ```powershell
   streamlit run app.py
   ```

7. Streamlit will show a local URL, usually `http://localhost:8501`.
   Open it in your browser.

## Medical-use limitation

This is an educational ML demonstration only. It is not a medical device,
does not diagnose disease, and should not be used to make treatment decisions.

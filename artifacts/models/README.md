These two files are the models trained in the Kaggle notebook (`latency_predictor.joblib`, `forecaster.joblib`).
They are scikit-learn gradient-boosting objects and **only load with the scikit-learn version used on Kaggle**; another version raises an import error.
The Streamlit app does not need them (it uses the saved traces and the live twin). Re-train them by running the notebook.

# Churn Prediction 

1. Data
- The dataset is `customer_churn_data.csv` containing customer features and a `Churn` target column.

2. Preprocessing
- Fill or drop missing values, convert categorical fields to numeric (e.g., `Gender`, `ContractType`).
- Select features and the target (`X` and `y`).
- Split into train/test sets with `train_test_split`.

3. Scaling
- Fit a `StandardScaler` on training features and transform both train and test sets.
- The scaler is saved as `scaler.plk` for consistent inference.

4. Training & Model Selection
- Fit one or more classifiers (LogisticRegression, KNN, SVC, RandomForest, etc.).
- Optionally use `GridSearchCV` to tune hyperparameters and choose the best estimator.
- Save the chosen model to `model.plk`.

5. Evaluation
- Evaluate on the test set using accuracy, precision/recall, and other metrics.
- The notebook includes a `modelperformance()` helper for quick scoring.

6. Inference / Demo
- `app.py` demonstrates loading `scaler.plk` and `model.plk`, applying the scaler to new input, and returning predictions.

7. Reproducibility
- Keep `model.plk` and `scaler.plk` with versioning or retrain from `notebook.ipynb` when data changes.

8. Quick run
#bash
# (Windows)

stremlit run app.py
```


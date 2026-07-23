"""
Banking Fraud Detection System
Tech: Python, SQL-style feature prep with Pandas, scikit-learn (Logistic Regression, Decision Tree)

Pipeline:
1. Generate synthetic transaction data with an imbalanced fraud label (realistic: ~2% fraud)
2. Preprocessing + feature engineering (amount z-score, txn velocity, time-of-day, etc.)
3. Train Logistic Regression and Decision Tree classifiers
4. Evaluate with Accuracy, Precision, Recall, F1, and confusion matrix
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


# ---------------------------------------------------------------------------
# 1. Generate synthetic transaction data
# ---------------------------------------------------------------------------
def generate_transactions(n=50000, fraud_rate=0.02, seed=21):
    rng = np.random.default_rng(seed)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def make_batch(count, is_fraud):
        amount = rng.gamma(shape=2.0, scale=60 if not is_fraud else 400, size=count)
        hour = rng.integers(0, 24, count) if not is_fraud else rng.choice(
            list(range(0, 5)) + list(range(22, 24)), count
        )
        txn_count_last_hour = rng.poisson(1.2 if not is_fraud else 4.5, count)
        merchant_risk_score = rng.uniform(0, 1, count) if not is_fraud else rng.uniform(0.5, 1, count)
        distance_from_home_km = rng.exponential(5 if not is_fraud else 80, count)
        is_foreign_txn = rng.binomial(1, 0.03 if not is_fraud else 0.35, count)

        return pd.DataFrame({
            "amount": amount.round(2),
            "hour": hour,
            "txn_count_last_hour": txn_count_last_hour,
            "merchant_risk_score": merchant_risk_score.round(3),
            "distance_from_home_km": distance_from_home_km.round(1),
            "is_foreign_txn": is_foreign_txn,
            "is_fraud": 1 if is_fraud else 0,
        })

    df = pd.concat([make_batch(n_legit, False), make_batch(n_fraud, True)], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Preprocessing + feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df):
    df = df.copy()

    # Anomaly-style feature: z-score of amount (flags unusually large transactions)
    df["amount_zscore"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()

    # Time-of-day risk flag: late night / early morning transactions
    df["is_odd_hour"] = df["hour"].apply(lambda h: 1 if (h < 5 or h >= 22) else 0)

    # Velocity flag: unusually high transaction frequency
    df["high_velocity"] = (df["txn_count_last_hour"] >= 3).astype(int)

    # Composite risk feature combining distance + foreign txn
    df["location_risk"] = df["distance_from_home_km"] * (1 + df["is_foreign_txn"])

    feature_cols = [
        "amount", "amount_zscore", "hour", "is_odd_hour",
        "txn_count_last_hour", "high_velocity",
        "merchant_risk_score", "distance_from_home_km",
        "is_foreign_txn", "location_risk",
    ]
    return df, feature_cols


# ---------------------------------------------------------------------------
# 3. Train models
# ---------------------------------------------------------------------------
def train_models(df, feature_cols, target_col="is_fraud", test_size=0.25, seed=21):
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_reg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    log_reg.fit(X_train_scaled, y_train)

    dtree = DecisionTreeClassifier(
        max_depth=6, class_weight="balanced", random_state=seed
    )
    dtree.fit(X_train, y_train)  # trees don't need scaling

    return {
        "log_reg": log_reg,
        "dtree": dtree,
        "X_test": X_test,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    print(f"\n--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_true, y_pred):.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, digits=3))


if __name__ == "__main__":
    raw = generate_transactions()
    featured, feature_cols = engineer_features(raw)

    print(f"Total transactions: {len(featured)}, Fraud rate: {featured['is_fraud'].mean():.4f}")

    models = train_models(featured, feature_cols)

    log_reg_preds = models["log_reg"].predict(models["X_test_scaled"])
    dtree_preds = models["dtree"].predict(models["X_test"])

    evaluate("Logistic Regression", models["y_test"], log_reg_preds)
    evaluate("Decision Tree", models["y_test"], dtree_preds)

    # Feature importance from the decision tree (useful talking point in interviews)
    importances = pd.Series(
        models["dtree"].feature_importances_, index=feature_cols
    ).sort_values(ascending=False)
    print("\nDecision Tree Feature Importances:")
    print(importances.to_string())

    importances.to_csv("/mnt/user-data/outputs/fraud_feature_importances.csv")

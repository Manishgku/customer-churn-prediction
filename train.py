import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def generate_synthetic_data(n_samples=3000, random_state=42):
    """Generates a realistic Telecom Customer Churn dataset."""
    np.random.seed(random_state)

    tenure = np.random.randint(1, 73, size=n_samples)
    monthly_charges = np.round(np.random.uniform(20, 120, size=n_samples), 2)
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = np.random.choice(
        ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.45, 0.35, 0.20]
    )
    tech_support = np.random.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.20, 0.25, 0.20],
    )
    support_calls = np.random.poisson(lam=1.8, size=n_samples)
    total_charges = np.round(
        tenure * monthly_charges * np.random.uniform(0.95, 1.05, size=n_samples), 2
    )

    logit = (
        -1.2
        + 1.3 * (contract == "Month-to-month")
        - 1.0 * (contract == "Two year")
        + 0.7 * (internet_service == "Fiber optic")
        + 0.6 * (tech_support == "No")
        + 0.5 * (payment_method == "Electronic check")
        + 0.45 * support_calls
        + 0.015 * (monthly_charges - 60)
        - 0.04 * tenure
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract,
        "internet_service": internet_service,
        "tech_support": tech_support,
        "payment_method": payment_method,
        "support_calls": support_calls,
        "churn": churn,
    })
    return df


def main():
    os.makedirs("model", exist_ok=True)

    df = generate_synthetic_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}\n")

    X = df.drop("churn", axis=1)
    y = df["churn"]

    num_features = ["tenure", "monthly_charges", "total_charges", "support_calls"]
    cat_features = ["contract", "internet_service", "tech_support", "payment_method"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, random_state=42
        ),
    }

    results = []
    best_model = None
    best_name = ""
    best_auc = 0.0

    print("--- Model Comparison ---")
    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        auc = round(float(roc_auc_score(y_test, y_prob)), 4)
        f1 = round(float(f1_score(y_test, y_pred)), 4)

        results.append({
            "Model": name,
            "Accuracy": acc,
            "ROC_AUC": auc,
            "F1_Score": f1,
        })
        print(f"{name:22s} | Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f} | F1: {f1:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = pipe

    print(f"\nBest Model: {best_name} (ROC-AUC: {best_auc:.4f})\n")
    best_pred = best_model.predict(X_test)
    print("--- Classification Report (Best Model) ---")
    print(classification_report(y_test, best_pred, target_names=["Stay", "Churn"]))

    # Save best model
    joblib.dump(best_model, "model/churn_model.pkl")

    # Save metrics.json for app.py dashboard
    metrics_data = {
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "churn_rate": round(float(df["churn"].mean()), 4),
        "comparison": results,
    }
    with open("model/metrics.json", "w") as f:
        json.dump(metrics_data, f, indent=2)

    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Churn"],
        yticklabels=["Stay", "Churn"],
    )
    plt.title(f"Confusion Matrix ({best_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("model/confusion_matrix.png")
    plt.close()

    # Extract and save Key Factors (Feature Importance / Coefficients)
    ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"]
    feature_names = num_features + list(ohe.get_feature_names_out(cat_features))
    classifier = best_model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    else:
        importances = np.abs(classifier.coef_[0])

    feat_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .head(10)
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(x="Importance", y="Feature", data=feat_df, palette="viridis")
    plt.title(f"Top 10 Key Factors Driving Churn ({best_name})")
    plt.tight_layout()
    plt.savefig("model/feature_importance.png")
    plt.close()

    print("Saved model, metrics.json, and charts to 'model/' folder.")


if __name__ == "__main__":
    main()
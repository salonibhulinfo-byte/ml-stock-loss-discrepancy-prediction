"""ML stock loss / delivery discrepancy risk prediction.

Synthetic data only. No employer, customer or confidential data is used.
Generates synthetic retail delivery records, trains Logistic Regression and
Random Forest classifiers, compares them on a held out test set, and saves
metrics, feature importance and charts.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
RNG = np.random.default_rng(42)

def generate(n=3000):
    suppliers = RNG.choice([f"SUP-{i:02d}" for i in range(1, 16)], n)
    categories = RNG.choice(["Beauty", "Fashion", "Food and Drink", "Home", "Electronics"], n,
                            p=[0.28, 0.22, 0.2, 0.18, 0.12])
    locations = RNG.choice([f"LOC-{i:02d}" for i in range(1, 21)], n)
    order_qty = RNG.integers(20, 600, n)
    unit_cost = np.round(RNG.lognormal(2.6, 0.7, n), 2)
    asn_error_rate = np.clip(RNG.beta(2, 18, n), 0, 0.6)
    supplier_late_days = RNG.poisson(1.2, n)
    audit_exceptions_90d = RNG.poisson(1.5, n)
    damage_rate_90d = np.clip(RNG.beta(1.5, 30, n), 0, 0.4)
    days_since_stocktake = RNG.integers(1, 180, n)
    staff_turnover_rate = np.clip(RNG.normal(0.18, 0.08, n), 0, 0.6)
    promotion_flag = RNG.binomial(1, 0.25, n)
    weekend_delivery = RNG.binomial(1, 0.3, n)
    # Latent risk built from operational drivers, then sampled.
    logit = (-4.4 + 5.5 * asn_error_rate + 0.35 * supplier_late_days
             + 0.45 * audit_exceptions_90d + 4.0 * damage_rate_90d
             + 0.008 * days_since_stocktake + 1.8 * staff_turnover_rate
             + 0.4 * promotion_flag + 0.3 * weekend_delivery
             + 0.0012 * order_qty)
    prob = 1 / (1 + np.exp(-logit))
    high_risk = RNG.binomial(1, prob)
    discrepancy_qty = np.where(high_risk, RNG.poisson(np.maximum(order_qty * 0.04, 1)),
                               RNG.poisson(np.maximum(order_qty * 0.005, 0.2)))
    df = pd.DataFrame({
        "delivery_id": [f"DEL-{i:05d}" for i in range(1, n + 1)],
        "supplier": suppliers, "category": categories, "location": locations,
        "order_qty": order_qty, "unit_cost_gbp": unit_cost,
        "order_value_gbp": np.round(order_qty * unit_cost, 2),
        "asn_error_rate": np.round(asn_error_rate, 4),
        "supplier_late_days": supplier_late_days,
        "audit_exceptions_90d": audit_exceptions_90d,
        "damage_rate_90d": np.round(damage_rate_90d, 4),
        "days_since_stocktake": days_since_stocktake,
        "staff_turnover_rate": np.round(staff_turnover_rate, 4),
        "promotion_flag": promotion_flag, "weekend_delivery": weekend_delivery,
        "discrepancy_qty": discrepancy_qty,
        "high_risk_discrepancy": high_risk,
    })
    return df

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }

def main():
    df = generate()
    (BASE / "data").mkdir(exist_ok=True)
    df.to_csv(BASE / "data" / "synthetic_deliveries.csv", index=False)
    features = ["order_qty", "unit_cost_gbp", "order_value_gbp", "asn_error_rate",
                "supplier_late_days", "audit_exceptions_90d", "damage_rate_90d",
                "days_since_stocktake", "staff_turnover_rate", "promotion_flag",
                "weekend_delivery"]
    X = pd.get_dummies(df[features + ["category"]], columns=["category"], drop_first=True)
    y = df["high_risk_discrepancy"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    models = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42,
                                                class_weight="balanced", n_jobs=-1),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, model, X_test, y_test))
    rf = models["Random Forest"]
    importance = (pd.DataFrame({"feature": X.columns, "importance": rf.feature_importances_})
                  .sort_values("importance", ascending=False))
    (BASE / "results").mkdir(exist_ok=True)
    (BASE / "charts").mkdir(exist_ok=True)
    importance.to_csv(BASE / "results" / "feature_importance.csv", index=False)
    summary = {"rows": int(len(df)), "positive_rate": round(float(y.mean()), 4),
               "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
               "results": results,
               "top_features": importance.head(8).round(4).to_dict("records")}
    (BASE / "results" / "metrics.json").write_text(json.dumps(summary, indent=2))
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top["feature"], top["importance"], color="#1f4e79")
    plt.xlabel("Random Forest feature importance")
    plt.title("What drives predicted discrepancy risk (synthetic data)")
    plt.tight_layout(); plt.savefig(BASE / "charts" / "feature_importance.png", dpi=160); plt.close()
    cm = np.array(results[1]["confusion_matrix"])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues"); plt.colorbar()
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13)
    plt.xticks([0, 1], ["Predicted low", "Predicted high"])
    plt.yticks([0, 1], ["Actual low", "Actual high"])
    plt.title("Random Forest confusion matrix (test set)")
    plt.tight_layout(); plt.savefig(BASE / "charts" / "confusion_matrix.png", dpi=160); plt.close()
    lines = ["# Results summary (synthetic data)", "",
             f"Rows: {len(df)} synthetic deliveries. High risk rate: {y.mean():.1%}.",
             f"Train {len(X_train)} rows, test {len(X_test)} rows, stratified split.", ""]
    for r in results:
        lines.append(f"- {r['model']}: accuracy {r['accuracy']}, precision {r['precision']}, "
                     f"recall {r['recall']}, F1 {r['f1']}, ROC AUC {r['roc_auc']}")
    lines += ["", "Top drivers: " + ", ".join(importance.head(5)["feature"]) + ".",
              "", "Use: score deliveries before arrival and prioritise checks where ASN errors,",
              "audit exceptions and damage history are high. Synthetic data only, so metrics",
              "show method, not real world performance."]
    (BASE / "results" / "results_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

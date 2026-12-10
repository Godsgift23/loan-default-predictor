"""Train and compare loan default models. Run: python train.py"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import add_features

# 1. Load and clean
df = pd.read_csv("Loan_default.csv").drop_duplicates()
print("Shape:", df.shape, "| Missing values:", df.isna().sum().sum())

# 2. Exploratory analysis
def save(name):
    plt.tight_layout(); plt.savefig(f"reports/{name}.png", dpi=120); plt.close()

sns.countplot(data=df, x="Default"); plt.title("Class balance (1 = defaulted)"); save("class_balance")
for col in ["Age", "Income", "InterestRate", "CreditScore"]:
    sns.boxplot(data=df, x="Default", y=col); save(f"{col}_vs_default")
sns.heatmap(df.select_dtypes("number").corr(), cmap="coolwarm", center=0); save("correlation")

# 3. Features and split (60% train, 20% validation, 20% test)
X = add_features(df.drop(columns=["LoanID", "Default"]))
y = df["Default"]
X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat),
])

# 4. Train and compare (class_weight handles the imbalance)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=100,
                                            class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=50,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
}

def score(model, X_, y_):
    pred, proba = model.predict(X_), model.predict_proba(X_)[:, 1]
    return {"Accuracy": accuracy_score(y_, pred), "Precision": precision_score(y_, pred),
            "Recall": recall_score(y_, pred), "F1": f1_score(y_, pred),
            "ROC AUC": roc_auc_score(y_, proba)}

fitted, val, test = {}, {}, {}
for name, clf in models.items():
    m = make_pipeline(prep, clf)
    fitted[name] = m.fit(X_train, y_train)
    val[name], test[name] = score(m, X_val, y_val), score(m, X_test, y_test)
    sns.heatmap(confusion_matrix(y_test, m.predict(X_test)), annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(name)
    save("confusion_" + name.lower().replace(" ", "_"))

# 5. Pick the winner on validation data, save it
best = max(val, key=lambda n: val[n]["ROC AUC"])
pd.DataFrame(test).T.round(3).to_csv("reports/test_results.csv")
print(pd.DataFrame(test).T.round(3), "\nBest:", best)
joblib.dump(fitted[best], "model.joblib", compress=3)

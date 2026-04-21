"""
Train all models from the Colab notebook and save as pickle files.
Run this ONCE to generate the .pkl files needed for Streamlit deployment.
"""

import pandas as pd
import numpy as np
import pickle
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = SCRIPT_DIR

# ── Load Data (exactly like Colab) ──────────────────
df_original = pd.read_csv(os.path.join(SCRIPT_DIR, "cars.csv"))

# Replicate Colab: inject one NaN then fill with mode
df = df_original.copy()
df.loc[0, "buying"] = np.nan
for col in df.columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ── LabelEncode each column (exactly like Colab) ────
label_encoders = {}
df_encoded = df.copy()
for col in df.columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ── Train/Test Split (exactly like Colab) ────────────
X = df_encoded.drop("class", axis=1)
y = df_encoded["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train All Classifiers (exactly like Colab) ───────
classifiers = {
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

model_results = {}
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True,
                                   target_names=list(label_encoders["class"].classes_),
                                   zero_division=0)
    model_results[name] = {
        "accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "report": report,
    }
    print(f"  {name}: {acc*100:.2f}%")

# Cross-validation for Random Forest
rf_model = classifiers["Random Forest"]
cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring="accuracy")
model_results["Random Forest"]["cv_scores"] = [round(s, 4) for s in cv_scores]
model_results["Random Forest"]["cv_mean"] = round(cv_scores.mean(), 4)
model_results["Random Forest"]["cv_std"] = round(cv_scores.std(), 4)

# Feature importance
feature_importance = {
    col: round(float(imp), 4)
    for col, imp in zip(X.columns, rf_model.feature_importances_)
}

# ── Save Pickle Files ────────────────────────────────
# 1. All classifiers
pickle.dump(classifiers, open(os.path.join(OUTPUT_DIR, "classifiers.pkl"), "wb"))
print("Saved: classifiers.pkl")

# 2. Label encoders (one per column)
pickle.dump(label_encoders, open(os.path.join(OUTPUT_DIR, "label_encoders.pkl"), "wb"))
print("Saved: label_encoders.pkl")

# 3. Model results (metrics, confusion matrices, reports)
pickle.dump(model_results, open(os.path.join(OUTPUT_DIR, "model_results.pkl"), "wb"))
print("Saved: model_results.pkl")

# 4. Feature importance
pickle.dump(feature_importance, open(os.path.join(OUTPUT_DIR, "feature_importance.pkl"), "wb"))
print("Saved: feature_importance.pkl")

# 5. Feature metadata
feature_meta = {
    "feature_names": [c for c in df_original.columns if c != "class"],
    "feature_options": {
        col: sorted(df_original[col].dropna().unique().tolist())
        for col in [c for c in df_original.columns if c != "class"]
    },
    "encoded_class_names": list(label_encoders["class"].classes_),
    "class_distribution": df_original["class"].value_counts().to_dict(),
    "total_samples": len(df_original),
}
pickle.dump(feature_meta, open(os.path.join(OUTPUT_DIR, "feature_meta.pkl"), "wb"))
print("Saved: feature_meta.pkl")

print("\nAll pickle files generated successfully!")
print(f"Output directory: {OUTPUT_DIR}")


import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------
# 1. Load Dataset
# ---------------------------------------

df = pd.read_csv(
    "data.csv"
)

print("=" * 50)
print("HEAVY METAL WATER SAFETY PREDICTION")
print("=" * 50)

print("\nDataset Shape:", df.shape)
print("\nDataset Preview:")
print(df.head())

# ---------------------------------------
# 2. Select Features and Target
# ---------------------------------------

features = [
    "Lead (µg/L)",
    "Mercury (µg/L)",
    "Chromium (µg/L)",
    "Iron (µg/L)"
]

target = "Result"

X = df[features]
Y = df[target].str.strip().str.capitalize()

# Check missing values
if X.isnull().any().any() or Y.isnull().any():
    raise ValueError("Dataset contains missing values.")

if not set(Y.unique()).issubset({"Safe", "Unsafe"}):
    raise ValueError("Unexpected target labels found.")

# ---------------------------------------
# 3. Split Dataset
# ---------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42,
    stratify=Y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ---------------------------------------
# 4. Create Random Forest Model
# ---------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=4,
    random_state=42,
    class_weight="balanced"
)

# ---------------------------------------
# 5. Train Model
# ---------------------------------------

model.fit(X_train, Y_train)

print("\nModel Training Completed!")

# ---------------------------------------
# 6. Prediction
# ---------------------------------------

Y_pred = model.predict(X_test)

# ---------------------------------------
# 7. Model Evaluation
# ---------------------------------------

accuracy = accuracy_score(Y_test, Y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(
    Y_test,
    Y_pred,
    labels=["Safe", "Unsafe"]
))

print("\nClassification Report:")
print(classification_report(Y_test, Y_pred))

# ---------------------------------------
# 8. Feature Importance
# ---------------------------------------

importance = pd.DataFrame({
    "Heavy Metal": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# ---------------------------------------
# 9. Save Model
# ---------------------------------------

joblib.dump(model, "Heavy_Metal.pkl")

print("\nModel saved successfully!")
print("File: Heavy_Metal.pkl")

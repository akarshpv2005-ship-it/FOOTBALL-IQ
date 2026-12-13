
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("data/scraped_dataset.csv")

# 2. Select pre-match features
features = [
    "league_division",
    "season",
    "home_team",
    "away_team",
    "home_team_rating",
    "away_team_rating"
]

target = "result"

data = df[features + [target]].copy()
data = data.dropna(subset=[target])

# 3. Handle missing values
categorical_columns = [
    "league_division",
    "season",
    "home_team",
    "away_team"
]

numerical_columns = [
    "home_team_rating",
    "away_team_rating"
]

for col in categorical_columns:
    data[col] = data[col].fillna("Unknown")

for col in numerical_columns:
    data[col] = data[col].fillna(data[col].median())

# 4. Encode categorical columns
X = pd.get_dummies(data[features], columns=categorical_columns)
y = data[target]

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 6. Create Decision Tree model

# Final Decision Tree Model

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\nFinal Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "models/decision_tree_model.pkl")
joblib.dump(X.columns.tolist(), "models/model_columns.pkl")

print("\nFinal model saved successfully!")

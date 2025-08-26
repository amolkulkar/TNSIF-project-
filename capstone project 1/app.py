import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv("manufacturing_dataset_1000_samples.csv")

# Drop Timestamp column
df = df.drop(columns=["Timestamp"])

# Separate features and target
X = df.drop(columns=["Machine_Type"])
y = df["Machine_Type"]

# Convert categorical features to numeric (dummy encoding)
X = pd.get_dummies(X)

# Handle missing values (fill numeric with mean, categorical with most frequent)
imputer = SimpleImputer(strategy="mean")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Save model to Pickle
with open("lr_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Logistic Regression model trained and saved as lr_model.pkl")

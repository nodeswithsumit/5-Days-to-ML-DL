import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib
import os

# Create models directory
os.makedirs('models', exist_ok=True)

# 1. Load Data
data = load_breast_cancer()
# We will use the first 4 features for simplicity in the web form
X = data.data[:, :4] 
y = data.target
feature_names = data.feature_names[:4]

# 2. Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Define and Train Models
models = {
    "logistic_regression": LogisticRegression(),
    "knn": KNeighborsClassifier(),
    "naive_bayes": GaussianNB(),
    "decision_tree": DecisionTreeClassifier(max_depth=3),
    "random_forest": RandomForestClassifier(n_estimators=100),
    "svm": SVC(kernel='linear', probability=True)
}

print("Training and saving models...")
for name, model in models.items():
    if name in ["logistic_regression", "knn", "svm"]:
        model.fit(X_scaled, y)
    else:
        model.fit(X, y)
    
    joblib.dump(model, f'models/{name}.pkl')
    print(f"Saved: {name}.pkl")

# Save the scaler and feature names
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(feature_names, 'models/features.pkl')

print("All models exported successfully!")

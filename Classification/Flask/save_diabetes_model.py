import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# 1. Load Data (Pima Indians Diabetes)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigree', 'Age', 'Outcome']
try:
    data = pd.read_csv(url, names=column_names)
except Exception as e:
    print(f"Error loading remote data: {e}. Generating dummy data for training.")
    from sklearn.datasets import make_classification
    import numpy as np
    X_dummy, y_dummy = make_classification(n_samples=768, n_features=8, n_informative=5, random_state=42)
    data = pd.DataFrame(X_dummy, columns=column_names[:-1])
    data['Outcome'] = y_dummy

X = data.drop('Outcome', axis=1)
y = data['Outcome']
features = X.columns.tolist()

# 2. Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Train Model
model = LogisticRegression()
model.fit(X_scaled, y)

# 4. Save Model and Scaler
joblib.dump(model, 'models/diabetes_model.pkl')
joblib.dump(scaler, 'models/diabetes_scaler.pkl')
joblib.dump(features, 'models/diabetes_features.pkl')

print("Diabetes Logistic Regression model and scaler saved successfully!")

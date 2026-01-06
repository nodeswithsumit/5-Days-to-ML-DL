from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# --- Load Breast Cancer Models (Original Lab) ---
bc_models = {
    "logistic_regression": joblib.load('models/logistic_regression.pkl'),
    "knn": joblib.load('models/knn.pkl'),
    "naive_bayes": joblib.load('models/naive_bayes.pkl'),
    "decision_tree": joblib.load('models/decision_tree.pkl'),
    "random_forest": joblib.load('models/random_forest.pkl'),
    "svm": joblib.load('models/svm.pkl')
}
bc_scaler = joblib.load('models/scaler.pkl')
bc_features = joblib.load('models/features.pkl')

# --- Load Diabetes Logistic Regression Model (Dedicated Page) ---
diabetes_model = joblib.load('models/diabetes_model.pkl')
diabetes_scaler = joblib.load('models/diabetes_scaler.pkl')
diabetes_features = joblib.load('models/diabetes_features.pkl')

@app.route('/')
def index():
    return render_template('index.html', features=bc_features)

@app.route('/logistic_regression')
def log_reg_page():
    """Dedicated page for Logistic Regression using Diabetes dataset."""
    return render_template('logistic_regression.html', features=diabetes_features)

@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    """Handle prediction for the Diabetes Logistic Regression page."""
    try:
        input_data = [float(request.form[f]) for f in diabetes_features]
        final_features = diabetes_scaler.transform([np.array(input_data)])
        
        prediction = diabetes_model.predict(final_features)
        output = "Diabetic" if prediction[0] == 1 else "Non-Diabetic"
        
        return render_template('result.html', 
                             model_display_name="Logistic Regression (Diabetes)",
                             prediction_text=f'The patient is predicted to be {output}',
                             input_values=zip(diabetes_features, input_data))
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/predict_all', methods=['POST'])
def predict_all():
    """Predict using all models simultaneously for the Breast Cancer dataset."""
    try:
        input_data = [float(request.form[f]) for f in bc_features]
        raw_features = [np.array(input_data)]
        scaled_features = bc_scaler.transform(raw_features)
        
        results = {}
        for name, model in bc_models.items():
            # Apply scaling only to distance-based models
            features_to_use = scaled_features if name in ["logistic_regression", "knn", "svm"] else raw_features
            prediction = model.predict(features_to_use)
            results[name] = "Malignant" if prediction[0] == 0 else "Benign"
            
        return render_template('comparison_result.html', 
                             results=results,
                             input_values=zip(bc_features, input_data))
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/predict/<model_name>', methods=['POST'])
def predict_bc(model_name):
    """Original prediction route for Breast Cancer models."""
    if model_name not in bc_models:
        return "Model not found", 404
    
    try:
        input_data = [float(request.form[f]) for f in bc_features]
        final_features = [np.array(input_data)]
        
        if model_name in ["logistic_regression", "knn", "svm"]:
            final_features = bc_scaler.transform(final_features)
            
        prediction = bc_models[model_name].predict(final_features)
        output = "Malignant" if prediction[0] == 0 else "Benign"
        
        return render_template('result.html', 
                             model_display_name=model_name.replace('_', ' ').title(),
                             prediction_text=f'The diagnosis is {output}',
                             input_values=zip(bc_features, input_data))
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True, port=5001)

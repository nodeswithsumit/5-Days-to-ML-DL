# Machine Learning Classification & Flask Integration

A comprehensive curriculum for mastering Classification Algorithms in Python, from fundamental concepts to deploying models using Flask.

## Project Overview

This repository provides a step-by-step guide to understanding, implementing, and deploying Machine Learning Classification models. It covers data preprocessing, various classification algorithms, model evaluation metrics, and real-time inference via a web interface.

---

## Project Structure

### 1. Interactive Notebooks (Curriculum)

Located in the `Classification/` directory, these notebooks cover the core theoretical and practical aspects:

- **01 Metrics and Loss**: Understanding Confusion Matrix, ROC-AUC, Precision, Recall, and F1-Score.
- **02 Preprocessing and Scaling**: Importance of feature scaling (`StandardScaler`, `MinMaxScaler`) for different algorithms.
- **03 Logistic Regression**: Deep dive into the sigmoid function, implementation, and case studies.
- **04 KNN & Naive Bayes**: Distance-based vs. Probability-based classification.
- **05 Decision Trees & Random Forests**: Tree-based logic and the power of Bagging.
- **06 SVM**: Support Vector Machines and kernel tricks.
- **07 Ensemble & Boosting**: Advanced techniques like XGBoost and AdaBoost.
- **08 Model Comparison**: Evaluating multiple models on the same dataset.

### 2. Flask Web Application

Located in `Classification/Flask/`, this application demonstrates how to serve trained models:

- **`app.py`**: The Flask server handling routing and inference.
- **`save_models.py`**: Script to train and persist models as `.pkl` files.
- **`models/`**: Storage for serialized models and scalers.
- **`templates/`**: Responsive UI for user input and results.

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Installation

1. Clone the repository:

   ```bash
   git clone <repo-url>
   cd MLFlask
   ```

2. Install dependencies:
   ```bash
   pip install flask pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

### Running the Web App

1. Navigate to the Flask directory:
   ```bash
   cd Classification/Flask
   ```
2. Generate the trained models (if `models/*.pkl` are missing):
   ```bash
   python3 save_models.py
   ```
3. Start the Flask server:
   ```bash
   python3 app.py
   ```
4. Open your browser and visit: `http://127.0.0.1:5001`

---

## Key Learnings

- **Model Persistence**: Learn to use `pickle` (Joblib) to save models and avoid re-training in production.
- **Scaling Consistency**: Understand why the `scaler.pkl` used in training must also be used for real-time inference.
- **Form Handling**: Linking HTML forms to backend Python functions for prediction.

## Dataset

Most examples in this repository utilize the **Pima Indians Diabetes Dataset** to predict the onset of diabetes based on diagnostic measurements.

---

## License

This project is for educational purposes.

## Contributing

Feel free to open issues or submit pull requests to improve the curriculum!

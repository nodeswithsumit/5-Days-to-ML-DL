# Flask Machine Learning Lab

This directory contains a complete Flask application for teaching how to integrate Machine Learning models into a web interface.

## Teaching Flow

### 1. The Structure

Explain the basic Flask file structure:

- `app.py`: The "brain" of the web server.
- `templates/`: Where the HTML lives.
- `models/`: Stored trained models (Pickle files).

### 2. Model Persistence (The .pkl files)

Show students `save_models.py`. Explain how we train a model **once** in Python and "save" it to a file so the website can use it instantly without retraining.

### 3. Scaling Requirement

Explain why we saved `scaler.pkl`. Models like **KNN** and **SVM** are distance-based and will give wrong results if the web inputs aren't scaled the same way the training data was!

### 4. Form Handling

Show how `request.form` in `app.py` matches the `name` attribute in the HTML `<input>` tags.

## How to Run

1. Open your terminal.
2. `cd Flask`
3. `python3 app.py`
4. Open your browser to `http://127.0.0.1:5001`

from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and scaler
MODEL_PATH = 'diabetes_model.pkl'

def load_artifacts():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    return None

artifacts = load_artifacts()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not artifacts:
        return render_template('index.html', error="Model not found. Please train the model first.")
        
    try:
        model = artifacts['model']
        scaler = artifacts['scaler']

        # Extract features from form
        age = float(request.form['age'])
        chol = float(request.form['chol'])
        glucose = float(request.form['glucose'])
        weight = float(request.form['weight'])
        waist = float(request.form['waist'])

        # Features array corresponding to ['age', 'chol', 'stab.glu', 'weight', 'waist']
        features = np.array([[age, chol, glucose, weight, waist]])

        # Scale the features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Determine result
        if prediction == 1:
            result_text = "High Risk of Diabetes"
            result_class = "danger"
        else:
            result_text = "Low Risk of Diabetes"
            result_class = "success"

        return render_template('index.html', result=result_text, result_class=result_class)
        
    except Exception as e:
        return render_template('index.html', error=f"Error making prediction: {str(e)}")

if __name__ == '__main__':
    app.run(host="0.0.0.0",port=5000)

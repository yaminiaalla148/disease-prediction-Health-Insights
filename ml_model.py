import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# Disease list
DISEASES = [
    "Flu", "COVID19", "Dengue", "Malaria", "Typhoid", "Pneumonia",
    "CommonCold", "Allergy", "Migraine", "Gastroenteritis", "Chickenpox", "Hypertension"
]

SYMPTOM_LIST = [
    "fever", "cough", "headache", "fatigue", "body_pain",
    "sore_throat", "runny_nose", "nausea", "vomiting", "diarrhea",
    "rash", "chills", "muscle_pain", "joint_pain", "shortness_breath",
    "chest_pain", "dizziness", "loss_appetite", "swollen_lymph", "itchy_eyes",
    "sneezing", "abdominal_pain", "weakness", "sore_muscles", "night_sweats"
]

MODEL_PATH = 'model/disease_model.pkl'
DATA_PATH = 'data/symptoms.csv'

def generate_synthetic_data(num_samples=2000):
    """
    Generate synthetic training data.
    """
    data = []
    np.random.seed(42)

    # Define symptom patterns for each disease (probabilities)
    disease_patterns = {
        "Flu": [0.8, 0.7, 0.6, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1, 0.6, 0.7, 0.5, 0.4, 0.3, 0.2, 0.4, 0.3, 0.2, 0.3, 0.2, 0.6, 0.7, 0.4],
        "COVID19": [0.9, 0.8, 0.5, 0.9, 0.8, 0.4, 0.3, 0.4, 0.3, 0.2, 0.1, 0.7, 0.8, 0.6, 0.8, 0.5, 0.3, 0.5, 0.4, 0.2, 0.2, 0.3, 0.7, 0.8, 0.5],
        "Dengue": [0.9, 0.2, 0.8, 0.7, 0.9, 0.3, 0.2, 0.5, 0.4, 0.1, 0.8, 0.6, 0.8, 0.9, 0.3, 0.2, 0.4, 0.3, 0.6, 0.1, 0.1, 0.4, 0.7, 0.8, 0.3],
        "Malaria": [0.8, 0.1, 0.6, 0.8, 0.7, 0.2, 0.1, 0.6, 0.5, 0.2, 0.1, 0.9, 0.7, 0.6, 0.2, 0.1, 0.5, 0.4, 0.2, 0.1, 0.1, 0.3, 0.8, 0.7, 0.6],
        "Typhoid": [0.7, 0.2, 0.5, 0.6, 0.8, 0.3, 0.2, 0.7, 0.6, 0.4, 0.3, 0.5, 0.6, 0.7, 0.1, 0.1, 0.3, 0.5, 0.4, 0.1, 0.1, 0.8, 0.6, 0.5, 0.4],
        "Pneumonia": [0.8, 0.9, 0.4, 0.7, 0.6, 0.5, 0.3, 0.4, 0.3, 0.2, 0.1, 0.6, 0.5, 0.4, 0.9, 0.8, 0.3, 0.4, 0.2, 0.1, 0.2, 0.3, 0.7, 0.6, 0.3],
        "CommonCold": [0.3, 0.6, 0.4, 0.5, 0.3, 0.8, 0.9, 0.2, 0.1, 0.1, 0.1, 0.4, 0.3, 0.2, 0.2, 0.1, 0.2, 0.3, 0.1, 0.5, 0.8, 0.2, 0.4, 0.3, 0.1],
        "Allergy": [0.2, 0.3, 0.3, 0.4, 0.2, 0.4, 0.8, 0.1, 0.1, 0.1, 0.5, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.9, 0.7, 0.1, 0.3, 0.2, 0.1],
        "Migraine": [0.1, 0.1, 0.9, 0.5, 0.1, 0.1, 0.2, 0.6, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.3, 0.1, 0.1, 0.1, 0.1, 0.4, 0.1, 0.1],
        "Gastroenteritis": [0.4, 0.1, 0.2, 0.5, 0.3, 0.2, 0.1, 0.8, 0.9, 0.9, 0.1, 0.3, 0.2, 0.1, 0.1, 0.1, 0.4, 0.6, 0.1, 0.1, 0.1, 0.8, 0.5, 0.3, 0.2],
        "Chickenpox": [0.6, 0.2, 0.3, 0.4, 0.5, 0.3, 0.2, 0.3, 0.2, 0.1, 0.9, 0.5, 0.4, 0.3, 0.1, 0.1, 0.2, 0.3, 0.7, 0.4, 0.1, 0.2, 0.4, 0.3, 0.2],
        "Hypertension": [0.3, 0.1, 0.6, 0.4, 0.2, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.3, 0.1, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.5, 0.1, 0.1]
    }

    samples_per_disease = num_samples // len(DISEASES)

    for disease, pattern in disease_patterns.items():
        for _ in range(samples_per_disease):
            symptoms = [1 if np.random.random() < p else 0 for p in pattern]
            data.append(symptoms + [disease])

    # Save to CSV
    columns = SYMPTOM_LIST + ['disease']
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(DATA_PATH, index=False)
    return df

def train_model():
    """
    Train the RandomForest model.
    """
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_synthetic_data()

    X = df[SYMPTOM_LIST]
    y = df['disease']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)

    # Test accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained with accuracy: {accuracy:.2f}")

    return model

def load_model():
    """
    Load the trained model.
    """
    if not os.path.exists(MODEL_PATH):
        return train_model()
    return joblib.load(MODEL_PATH)

def predict_top3(symptom_vector):
    """
    Predict top 3 diseases with probabilities.
    symptom_vector: list of 25 binary values
    Returns: list of dicts [{'name': str, 'probability': float}, ...]
    """
    model = load_model()
    vector = np.array(symptom_vector).reshape(1, -1)
    probabilities = model.predict_proba(vector)[0]

    # Get top 3
    top_indices = np.argsort(probabilities)[-3:][::-1]
    top3 = []
    for idx in top_indices:
        top3.append({
            'name': model.classes_[idx],
            'probability': float(probabilities[idx])
        })

    return top3

# Train model if not exists
if __name__ == "__main__":
    train_model()
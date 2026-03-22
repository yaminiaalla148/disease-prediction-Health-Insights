from flask import Flask, render_template, request, jsonify, redirect, url_for
import sqlite3
import json
from datetime import datetime
import os
from ml_model import predict_top3
from nlp_processor import extract_symptoms, symptoms_to_vector, SYMPTOM_LIST

app = Flask(__name__)

# Database setup
DATABASE = 'predictions.db'

def init_db():
    with sqlite3.connect(DATABASE) as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symptoms TEXT,
                top_diseases TEXT,
                confidence REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()

# Disease details
DISEASE_DETAILS = {
    "Flu": {
        "description": "Viral respiratory infection causing fever, cough, and body aches",
        "severity": "Medium",
        "precautions": ["Rest", "Stay hydrated", "Take antipyretics"],
        "diet": ["Soups", "Fruits", "Herbal teas"]
    },
    "COVID19": {
        "description": "Respiratory illness caused by SARS-CoV-2 virus",
        "severity": "High",
        "precautions": ["Isolate", "Wear mask", "Seek medical attention"],
        "diet": ["Vitamin C rich foods", "Protein-rich diet", "Stay hydrated"]
    },
    "Dengue": {
        "description": "Mosquito-borne viral infection causing high fever and joint pain",
        "severity": "High",
        "precautions": ["Rest", "Pain relievers", "Monitor platelet count"],
        "diet": ["Fluids", "Papaya leaf juice", "Light meals"]
    },
    "Malaria": {
        "description": "Parasitic infection transmitted by mosquitoes",
        "severity": "High",
        "precautions": ["Antimalarial medication", "Rest", "Prevent mosquito bites"],
        "diet": ["High protein", "Iron-rich foods", "Vitamin supplements"]
    },
    "Typhoid": {
        "description": "Bacterial infection causing prolonged fever and abdominal pain",
        "severity": "High",
        "precautions": ["Antibiotics", "Hygiene", "Vaccination"],
        "diet": ["Soft foods", "Probiotics", "Electrolyte solutions"]
    },
    "Pneumonia": {
        "description": "Infection causing inflammation of the air sacs in the lungs",
        "severity": "High",
        "precautions": ["Antibiotics", "Rest", "Oxygen therapy if needed"],
        "diet": ["Nutritious meals", "Vitamin-rich foods", "Stay hydrated"]
    },
    "CommonCold": {
        "description": "Viral infection of the upper respiratory tract",
        "severity": "Low",
        "precautions": ["Rest", "Over-the-counter medications", "Hygiene"],
        "diet": ["Vitamin C foods", "Warm fluids", "Light meals"]
    },
    "Allergy": {
        "description": "Hypersensitive response of the immune system",
        "severity": "Low to Medium",
        "precautions": ["Avoid allergens", "Antihistamines", "Allergy testing"],
        "diet": ["Anti-inflammatory foods", "Local honey", "Probiotics"]
    },
    "Migraine": {
        "description": "Neurological condition causing severe headaches",
        "severity": "Medium",
        "precautions": ["Pain medication", "Avoid triggers", "Stress management"],
        "diet": ["Magnesium-rich foods", "Hydration", "Regular meals"]
    },
    "Gastroenteritis": {
        "description": "Inflammation of the stomach and intestines",
        "severity": "Medium",
        "precautions": ["Rehydration", "Rest", "Antiemetics if needed"],
        "diet": ["BRAT diet", "Electrolytes", "Small frequent meals"]
    },
    "Chickenpox": {
        "description": "Highly contagious viral infection causing itchy rash",
        "severity": "Medium",
        "precautions": ["Isolate", "Antiviral medication", "Calamine lotion"],
        "diet": ["Soft foods", "Cool foods", "Vitamin-rich diet"]
    },
    "Hypertension": {
        "description": "High blood pressure condition",
        "severity": "Medium to High",
        "precautions": ["Medication", "Lifestyle changes", "Regular monitoring"],
        "diet": ["Low sodium", "DASH diet", "Potassium-rich foods"]
    }
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict():
    return render_template('predict.html', symptoms=SYMPTOM_LIST)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    symptoms_text = data.get('symptoms', '')
    selected_symptoms = data.get('selected_symptoms', [])

    # Extract symptoms from text
    extracted = extract_symptoms(symptoms_text)
    all_symptoms = list(set(extracted + selected_symptoms))

    # Convert to vector
    symptom_vector = symptoms_to_vector(all_symptoms)

    # Predict
    top3 = predict_top3(symptom_vector)
    confidence = max(d['probability'] for d in top3) if top3 else 0

    return jsonify({
        'success': True,
        'top3': top3,
        'confidence': confidence,
        'symptom_vector': symptom_vector,
        'selected_symptoms': all_symptoms
    })

@app.route('/results')
def results():
    top3 = json.loads(request.args.get('top3', '[]'))
    confidence = float(request.args.get('confidence', 0))
    selected_symptoms = json.loads(request.args.get('selected_symptoms', '[]'))
    return render_template('results.html', top3=top3, confidence=confidence, selected_symptoms=selected_symptoms)

@app.route('/history')
def history():
    return render_template('history.html')

@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
def api_history():
    if request.method == 'GET':
        with sqlite3.connect(DATABASE) as conn:
            cursor = conn.execute('SELECT * FROM predictions ORDER BY timestamp DESC')
            rows = cursor.fetchall()
            data = []
            for row in rows:
                data.append({
                    'id': row[0],
                    'symptoms': row[1],
                    'top_diseases': row[2],
                    'confidence': row[3],
                    'timestamp': row[4]
                })
            return jsonify(data)

    elif request.method == 'POST':
        data = request.get_json()
        with sqlite3.connect(DATABASE) as conn:
            conn.execute('''
                INSERT INTO predictions (symptoms, top_diseases, confidence)
                VALUES (?, ?, ?)
            ''', (data['symptoms'], data['top_diseases'], data['confidence']))
            conn.commit()
        return jsonify({'success': True})

    elif request.method == 'DELETE':
        with sqlite3.connect(DATABASE) as conn:
            conn.execute('DELETE FROM predictions')
            conn.commit()
        return jsonify({'success': True})

@app.route('/api/diseases')
def api_diseases():
    return jsonify(DISEASE_DETAILS)

if __name__ == '__main__':
    init_db()
    # Train model if not exists
    from ml_model import load_model
    load_model()
    app.run(debug=True, host='127.0.0.1', port=5000)

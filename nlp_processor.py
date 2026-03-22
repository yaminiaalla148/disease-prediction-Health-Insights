import re

# Symptom dictionary with variations
SYMPTOM_DICT = {
    "fever": ["fever", "high fever", "low grade fever", "temperature"],
    "cough": ["cough", "coughing", "dry cough", "wet cough"],
    "headache": ["headache", "headaches", "pain in head", "head pain"],
    "fatigue": ["fatigue", "tiredness", "exhaustion", "weakness"],
    "body_pain": ["body pain", "body ache", "general pain"],
    "sore_throat": ["sore throat", "throat pain", "throat ache"],
    "runny_nose": ["runny nose", "nasal discharge", "stuffy nose"],
    "nausea": ["nausea", "feeling sick", "queasy"],
    "vomiting": ["vomiting", "throwing up", "emesis"],
    "diarrhea": ["diarrhea", "loose stools", "watery stools"],
    "rash": ["rash", "skin rash", "red spots"],
    "chills": ["chills", "shivering", "cold sensation"],
    "muscle_pain": ["muscle pain", "muscle ache", "myalgia"],
    "joint_pain": ["joint pain", "joint ache", "arthralgia"],
    "shortness_breath": ["shortness of breath", "difficulty breathing", "breathlessness"],
    "chest_pain": ["chest pain", "chest discomfort"],
    "dizziness": ["dizziness", "lightheadedness", "vertigo"],
    "loss_appetite": ["loss of appetite", "no appetite", "anorexia"],
    "swollen_lymph": ["swollen lymph nodes", "enlarged lymph nodes"],
    "itchy_eyes": ["itchy eyes", "eye irritation"],
    "sneezing": ["sneezing", "sneezes"],
    "abdominal_pain": ["abdominal pain", "stomach pain", "belly pain"],
    "weakness": ["weakness", "general weakness"],
    "sore_muscles": ["sore muscles", "muscle soreness"],
    "night_sweats": ["night sweats", "sweating at night"]
}

SYMPTOM_LIST = [
    "fever", "cough", "headache", "fatigue", "body_pain",
    "sore_throat", "runny_nose", "nausea", "vomiting", "diarrhea",
    "rash", "chills", "muscle_pain", "joint_pain", "shortness_breath",
    "chest_pain", "dizziness", "loss_appetite", "swollen_lymph", "itchy_eyes",
    "sneezing", "abdominal_pain", "weakness", "sore_muscles", "night_sweats"
]

def extract_symptoms(text):
    """
    Extract symptoms from text input.
    Returns list of matched symptom keys.
    """
    text = text.lower()
    matched_symptoms = set()

    for symptom, variations in SYMPTOM_DICT.items():
        for variation in variations:
            if re.search(r'\b' + re.escape(variation) + r'\b', text):
                matched_symptoms.add(symptom)
                break

    return list(matched_symptoms)

def symptoms_to_vector(symptoms):
    """
    Convert list of symptoms to binary vector.
    """
    vector = [1 if s in symptoms else 0 for s in SYMPTOM_LIST]
    return vector
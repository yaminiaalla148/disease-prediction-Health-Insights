# 🩺 Disease Prediction System

A comprehensive AI-powered disease prediction web application that analyzes symptoms and provides disease predictions with confidence scores using machine learning.

## 📋 Table of Contents
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Machine Learning Model](#machine-learning-model)
- [Database](#database)
- [Contributing](#contributing)
- [License](#license)

## ✨ Features

### 🔬 AI-Powered Analysis
- **25 Symptom Analysis**: Comprehensive symptom checklist covering major health indicators
- **Natural Language Processing**: Extract symptoms from free-text descriptions
- **Machine Learning**: RandomForest classifier trained on 2000+ synthetic medical cases
- **Top 3 Predictions**: Get the most likely diseases with probability scores

### 🎨 Modern UI/UX
- **Glassmorphism Design**: Beautiful frosted glass effects and modern aesthetics
- **Responsive Design**: Works perfectly on desktop, tablet, and mobile devices
- **Interactive Charts**: Chart.js visualizations for prediction results
- **Loading Animations**: Smooth transitions and progress indicators

### 📊 Data Management
- **Prediction History**: Save and review past predictions
- **CSV Export**: Export prediction history to CSV files
- **SQLite Database**: Lightweight, file-based database for data persistence

### 🏥 Medical Information
- **12 Disease Database**: Comprehensive information for major diseases
- **Severity Levels**: Color-coded severity indicators
- **Treatment Guidelines**: Precautions, diet recommendations, and care instructions
- **Medical Disclaimer**: Responsible healthcare information presentation

## 🛠️ Tech Stack

### Backend
- **Flask**: Lightweight Python web framework
- **Scikit-learn**: Machine learning library for RandomForest classifier
- **SQLite**: Database for storing prediction history
- **Joblib**: Model serialization and loading

### Frontend
- **HTML5**: Semantic markup with modern structure
- **CSS3**: Glassmorphism design with responsive layouts
- **JavaScript**: Interactive features and API communication
- **Chart.js**: Data visualization for prediction results

### Machine Learning
- **RandomForestClassifier**: Ensemble learning algorithm
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Natural Language Processing**: Custom symptom extraction

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or Download the Project**
   ```bash
   cd your-desired-directory
   # Copy the disease-prediction folder to your location
   ```

2. **Install Dependencies**
   ```bash
   cd disease-prediction
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   python app.py
   ```

4. **Access the Application**
   - Open your browser and go to: `http://localhost:5000`
   - The application will automatically:
     - Create the database
     - Train/load the ML model
     - Start the web server

## 📖 Usage

### 🏠 Home Page
- Welcome page with feature overview
- Quick access to prediction tools

### 🔍 Symptom Prediction
1. **Navigate to Predict**: Click "Start Prediction" or go to `/predict`
2. **Enter Symptoms**:
   - **Text Input**: Describe symptoms in natural language (e.g., "I have fever, headache, and cough")
   - **Checkbox Selection**: Select specific symptoms from the 25-symptom list
3. **Get Results**: Click "Predict Disease" to see analysis

### 📈 Results Page
- **Top 3 Diseases**: Most likely diseases with probability percentages
- **Confidence Score**: Overall prediction confidence
- **Visual Charts**: Bar chart showing prediction probabilities
- **Selected Symptoms**: Summary of input symptoms
- **Save Option**: Store prediction in history

### 📚 Prediction History
- **View History**: Access past predictions at `/history`
- **Detailed Records**: Date, symptoms, predictions, confidence scores
- **Export Data**: Download history as CSV file
- **Clear History**: Remove all stored predictions

## 🔗 API Endpoints

### Core Endpoints
- `GET /` - Home page
- `GET /predict` - Symptom input page
- `POST /api/predict` - JSON prediction API
- `GET /results` - Results display page
- `GET /history` - History page
- `GET /api/history` - Get prediction history (JSON)
- `POST /api/history` - Save prediction to history
- `DELETE /api/history` - Clear all history
- `GET /api/diseases` - Get disease details (JSON)

### Prediction API Example
```javascript
// POST /api/predict
{
  "symptoms": "fever headache cough",
  "selected_symptoms": ["fever", "headache", "cough"]
}

// Response
{
  "success": true,
  "top3": [
    {"name": "Flu", "probability": 0.82},
    {"name": "COVID19", "probability": 0.65},
    {"name": "CommonCold", "probability": 0.45}
  ],
  "confidence": 0.87,
  "symptom_vector": [1,0,1,0,...],
  "selected_symptoms": ["fever", "headache", "cough"]
}
```

## 📁 Project Structure

```
disease-prediction/
├── app.py                 # Main Flask application
├── ml_model.py           # Machine learning model and training
├── nlp_processor.py      # Natural language processing for symptoms
├── requirements.txt      # Python dependencies
├── predictions.db        # SQLite database (auto-created)
├── data/
│   └── symptoms.csv      # Training dataset (auto-generated)
├── model/
│   └── disease_model.pkl # Trained ML model (auto-generated)
├── static/
│   ├── style.css         # CSS stylesheets
│   └── main.js           # JavaScript functionality
└── templates/
    ├── base.html         # Base template
    ├── index.html        # Home page
    ├── predict.html      # Symptom input page
    ├── results.html      # Results display page
    └── history.html      # History page
```

## 🧠 Machine Learning Model

### Model Details
- **Algorithm**: RandomForestClassifier (n_estimators=100)
- **Input**: 25-dimensional binary symptom vector
- **Output**: Probability distribution across 12 diseases
- **Training Data**: 2000 synthetic medical cases
- **Accuracy**: ~66% on test set

### Supported Diseases
1. **Flu** - Viral respiratory infection
2. **COVID19** - SARS-CoV-2 respiratory illness
3. **Dengue** - Mosquito-borne viral infection
4. **Malaria** - Parasitic mosquito-borne disease
5. **Typhoid** - Bacterial infection
6. **Pneumonia** - Lung infection
7. **Common Cold** - Upper respiratory viral infection
8. **Allergy** - Immune system hypersensitivity
9. **Migraine** - Neurological headache disorder
10. **Gastroenteritis** - Stomach and intestinal inflammation
11. **Chickenpox** - Viral infection with rash
12. **Hypertension** - High blood pressure

### Symptom Categories (25 total)
- **Constitutional**: fever, fatigue, weakness, night_sweats
- **Respiratory**: cough, sore_throat, runny_nose, shortness_breath
- **Neurological**: headache, dizziness
- **Gastrointestinal**: nausea, vomiting, diarrhea, abdominal_pain, loss_appetite
- **Dermatological**: rash, itchy_eyes
- **Musculoskeletal**: body_pain, muscle_pain, joint_pain, chills
- **Cardiovascular**: chest_pain
- **Other**: sneezing, swollen_lymph

## 💾 Database

### Schema
```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symptoms TEXT,
    top_diseases TEXT,
    confidence REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### Features
- **Auto-creation**: Database created automatically on first run
- **Data Persistence**: All predictions stored locally
- **Export Capability**: CSV export functionality
- **Data Management**: Clear history option available

## ⚠️ Medical Disclaimer

**IMPORTANT**: This application is for educational and informational purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with any questions you may have regarding medical conditions. Never disregard professional medical advice or delay in seeking it because of information you have read in this application.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run in development mode
python app.py

# Access at http://localhost:5000
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with Flask web framework
- Machine learning powered by scikit-learn
- UI design inspired by modern glassmorphism trends
- Medical information sourced from general health guidelines

---

**Built with ❤️ for educational purposes**

*Remember: This is not medical software. Consult healthcare professionals for actual medical advice.*
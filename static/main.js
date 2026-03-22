// Main JavaScript for Disease Prediction System

document.addEventListener('DOMContentLoaded', function() {
    // Symptom form handling
    const symptomForm = document.getElementById('symptom-form');
    if (symptomForm) {
        symptomForm.addEventListener('submit', handlePrediction);
    }
});

async function handlePrediction(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    const symptoms = formData.get('symptoms') || '';
    const selectedSymptoms = formData.getAll('selected_symptoms');

    // Show loading
    const btn = document.getElementById('predict-btn');
    const spinner = document.getElementById('loading-spinner');
    const btnText = document.querySelector('.btn-text');

    btn.disabled = true;
    spinner.style.display = 'inline-block';
    btnText.textContent = 'Predicting...';

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                symptoms: symptoms,
                selected_symptoms: selectedSymptoms
            })
        });

        const data = await response.json();

        if (data.success) {
            // Redirect to results page with data
            const params = new URLSearchParams({
                top3: JSON.stringify(data.top3),
                confidence: data.confidence,
                selected_symptoms: JSON.stringify(data.selected_symptoms),
                symptom_vector: JSON.stringify(data.symptom_vector)
            });
            window.location.href = `/results?${params}`;
        } else {
            alert('Prediction failed. Please try again.');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred. Please try again.');
    } finally {
        // Hide loading
        btn.disabled = false;
        spinner.style.display = 'none';
        btnText.textContent = 'Predict Disease';
    }
}

// Utility functions
function showLoading(element) {
    element.style.display = 'flex';
}

function hideLoading(element) {
    element.style.display = 'none';
}

function formatDate(dateString) {
    return new Date(dateString).toLocaleString();
}

function createChart(canvasId, data) {
    const ctx = document.getElementById(canvasId).getContext('2d');
    return new Chart(ctx, {
        type: 'bar',
        data: data,
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true
                }
            }
        }
    });
}
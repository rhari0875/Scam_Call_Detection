import joblib
from utils import extract_mfcc_features

# Load model & scaler
model = joblib.load('models/scam_model.pkl')
scaler = joblib.load('models/scaler.pkl')

def predict_audio(file_path):
    mfcc = extract_mfcc_features(file_path)
    if mfcc is None:
        return "Error extracting features"

    mfcc_scaled = scaler.transform([mfcc])
    prediction = model.predict(mfcc_scaled)[0]
    return prediction

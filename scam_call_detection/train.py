import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

from utils import extract_mfcc_features

# Paths
legit_path = 'audio_samples/legit_calls'
scam_path = 'audio_samples/scam_calls'
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)

features = []
labels = []

# Load legit calls
for file in os.listdir(legit_path):
    if file.endswith(('.mp3', '.wav')):
        f = os.path.join(legit_path, file)
        mfcc = extract_mfcc_features(f)
        if mfcc is not None:
            features.append(mfcc)
            labels.append(0)  # legit

# Load scam calls
for file in os.listdir(scam_path):
    if file.endswith(('.mp3', '.wav')):
        f = os.path.join(scam_path, file)
        mfcc = extract_mfcc_features(f)
        if mfcc is not None:
            features.append(mfcc)
            labels.append(1)  # scam

# Convert to NumPy
features = np.array(features)
labels = np.array(labels)

if len(features) == 0:
    print("No features found. Please check your dataset paths.")
    exit()

# Normalize
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(features_scaled, labels, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model and scaler
joblib.dump(model, os.path.join(model_dir, 'scam_model.pkl'))
joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))

print("✅ Model and scaler saved to /models/")

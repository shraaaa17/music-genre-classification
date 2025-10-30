import librosa
import numpy as np
from tensorflow.keras.models import load_model
import os

# --- Load trained model ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/cnn_model.h5')
model = load_model(MODEL_PATH)

# --- Define genre names (same order as your training) ---
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
           'jazz', 'metal', 'pop', 'reggae', 'rock']

# --- Extract MFCC features from a .wav file ---
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=22050, duration=30)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        return mfcc_mean
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None

# --- Predict genre ---
def predict_genre(file_path):
    features = extract_features(file_path)
    if features is None:
        return
    features = np.expand_dims(features, axis=0)
    prediction = model.predict(features)
    predicted_index = np.argmax(prediction)
    predicted_genre = GENRES[predicted_index]
    print("\n🎵 Predicted Genre:", predicted_genre)
    print("🔢 Prediction Confidence (per genre):", np.round(prediction[0], 3))

# --- Main execution ---
if __name__ == "__main__":
    print("🎶 Music Genre Classification")
    file_path = input("Enter or drag a .wav file path here: ").strip().strip('"')
    if not os.path.exists(file_path):
        print("⚠️ File not found! Please check the path.")
    else:
        predict_genre(file_path)

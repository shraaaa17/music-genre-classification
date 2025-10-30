# src/preprocess.py
import librosa
import os
import numpy as np
import pickle
from tqdm import tqdm

DATASET_PATH = "../data/GTZAN"
OUTPUT_PATH = "../data/features_mfcc.npy"
LABELS_PATH = "../data/labels.npy"
SAMPLE_RATE = 22050
DURATION = 30
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512

def extract_features():
    X, y = [], []
    genres = os.listdir(DATASET_PATH)

    for genre in genres:
        genre_path = os.path.join(DATASET_PATH, genre)
        for file in tqdm(os.listdir(genre_path), desc=f"Processing {genre}"):
            file_path = os.path.join(genre_path, file)
            signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
            if len(signal) >= SAMPLES_PER_TRACK:
                signal = signal[:SAMPLES_PER_TRACK]
                mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
                mfcc = np.mean(mfcc.T, axis=0)

                X.append(mfcc)
                y.append(genre)

    np.save(OUTPUT_PATH, np.array(X))
    np.save(LABELS_PATH, np.array(y))
    print("✅ Features extracted and saved!")

if __name__ == "__main__":
    extract_features()

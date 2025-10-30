import tkinter as tk
from tkinter import filedialog, messagebox
import os
import librosa
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained model
MODEL_PATH = "../models/cnn_model.h5"
model = load_model(MODEL_PATH)

# Genre labels (update as per your model training order)
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

# Function to predict genre
def predict_genre(file_path):
    try:
        signal, sr = librosa.load(file_path, sr=22050)
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
        mfcc = np.mean(mfcc.T, axis=0)
        prediction = model.predict(np.expand_dims(mfcc, axis=0))
        predicted_index = np.argmax(prediction)
        genre = GENRES[predicted_index]
        confidence = prediction[0][predicted_index] * 100
        return genre, confidence
    except Exception as e:
        messagebox.showerror("Error", f"Prediction failed: {e}")
        return None, None

# Create GUI window
root = tk.Tk()
root.title("🎧 Music Genre Classifier")
root.geometry("500x350")
root.config(bg="#f9f7f7")

# Title Label
title_label = tk.Label(
    root,
    text="🎼 Music Genre Classification",
    font=("Segoe UI", 18, "bold"),
    bg="#f9f7f7",
    fg="#222831"
)
title_label.pack(pady=20)

# Song name label
song_label = tk.Label(
    root,
    text="No song selected",
    font=("Segoe UI", 12),
    bg="#fefefe",
    fg="#555555"
)
song_label.pack(pady=5)

# Function to choose and predict
def choose_file():
    file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
    if file_path:
        file_name = os.path.basename(file_path)
        song_label.config(text=f"🎵 Selected: {file_name}", fg="#3b3b3b")
        genre, confidence = predict_genre(file_path)
        if genre:
            result_label.config(text=f"🎶 Predicted Genre: {genre.capitalize()}")
            confidence_label.config(text=f"📊 Confidence: {confidence:.2f}%")

# Button style
choose_btn = tk.Button(
    root,
    text="🎵 Choose a .wav File",
    command=choose_file,
    bg="#b7e4c7",
    fg="#000",
    font=("Segoe UI", 12, "bold"),
    relief="flat",
    activebackground="#95d5b2",
    cursor="hand2"
)
choose_btn.pack(pady=20, ipadx=10, ipady=5)

# Result labels
result_label = tk.Label(root, text="", font=("Segoe UI", 14, "bold"), bg="#f9f7f7", fg="#1b263b")
result_label.pack(pady=10)

confidence_label = tk.Label(root, text="", font=("Segoe UI", 12), bg="#f9f7f7", fg="#495057")
confidence_label.pack(pady=5)

root.mainloop()

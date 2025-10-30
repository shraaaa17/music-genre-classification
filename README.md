# 🎵 Music Genre Classification using Deep Learning

This project classifies music into genres using **Convolutional Neural Networks (CNN)** and **MFCC audio features**.
A user-friendly **Tkinter GUI** allows anyone to upload a `.wav` file and instantly get the predicted music genre with confidence levels.

---

## 📌 **Project Overview**

Manual music genre tagging is slow and subjective.
This project uses **Deep Learning + Audio Signal Processing** to automatically classify songs into:

> 🎶 *Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock*

The model is trained using the **GTZAN Dataset** — a popular benchmark for music genre classification. 

---

## 🚀 Features

| Feature                     | Description                                  |
| --------------------------- | -------------------------------------------- |
| 🎧 Audio Feature Extraction | MFCC extraction using Librosa                |
| 🧠 Deep Learning            | CNN model trained on GTZAN dataset           |
| 📈 Accuracy                 | ~85–90% validation accuracy                  |
| 🖥 GUI App                  | Tkinter interface to upload & classify audio |
| ⚡ Real-Time Prediction      | Returns genre + confidence score             |

---

## 🧠 **Tech Stack**

| Category         | Tools Used                     |
| ---------------- | ------------------------------ |
| Language         | Python                         |
| Deep Learning    | TensorFlow / Keras             |
| Audio Processing | Librosa                        |
| Interface        | Tkinter GUI                    |
| Dataset          | GTZAN - 1000 songs, 10 genres  |

## 🧾 Methodology

### ✅ Step 1: Data Preprocessing

* Load `.wav` files
* Extract **MFCC features**
* Save as NumPy arrays for fast training 

### ✅ Step 2: Model Training

* CNN architecture using TensorFlow/Keras
* 80:20 Train/Test split
* Loss: `categorical_crossentropy`
* Optimizer: `Adam`
* Activation: `Softmax`
* Achieved **85–90% accuracy** 

### ✅ Step 3: Prediction

* Load trained `cnn_model.h5`
* Extract MFCC of new audio
* Model outputs genre + confidence 

### ✅ Step 4: GUI Interface

* Tkinter upload button
* Display selected file & result
* Clean, simple UI design 

---

## 📊 Results

Model successfully classifies audio into 10 genres with high accuracy and performs real-time prediction through GUI. 

---

## 🎯 Conclusion

This project demonstrates how deep learning can be applied in **Music Information Retrieval (MIR)** for automatic music classification.
It solves the problem of manual music tagging and lays foundation for music recommendation systems. 

---

## 🔮 Future Enhancements

* Add real-time streaming classifier
* Use Transformer-based models for audio
* Add voice emotion + mood detection
* Web-based interface instead of Tkinter

---

## 📚 References

* GTZAN Dataset 
* Librosa Audio Library 
* TensorFlow / Keras Documentation 
* Tkinter Python Docs 
* Tzanetakis & Cook, IEEE Paper on music genre classification 



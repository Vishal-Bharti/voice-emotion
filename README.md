# 🎤 Voice Emotion Recognition (Python, Librosa, Scikit-Learn)

A simple and beginner-friendly **Voice Emotion Recognition (SER)** project using:

- **Python 3.11**
- **Librosa** for audio feature extraction (MFCC)
- **Scikit-Learn** (RandomForestClassifier)
- **SoundDevice** for microphone input
- **Joblib** for model saving & loading

This project can:
✔ Train a model on labeled `.wav` files  
✔ Predict emotion from an audio file  
✔ **Record your voice from microphone and detect emotion in real-time**

---

## 📂 Project Structure

voice_emotion/
│
├── data/ # Training audio files (e.g., happy01.wav)
├── models/
│ └── ser_rf.joblib # Saved trained model
├── recordings/
│ └── mic_xxx.wav # Auto-generated microphone recordings
│
├── train_ser.py # Train the emotion model
├── predict_ser.py # Predict emotion from a WAV file
├── record_and_predict.py # Record voice → predict emotion
│
└── requirements.txt



---

## 🔧 Installation & Setup

### 1) Clone the repo
```bash
git clone https://github.com/Vishal-Bharti/voice-emotion.git
cd voice-emotion





python -m venv venv



venv\Scripts\Activate.ps1




pip install --upgrade pip
pip install -r requirements.txt



pip install sounddevice soundfile


🗂 Preparing the Dataset
Place your .wav files inside the data/ folder.
File names should contain the emotion name, for example:

happy01.wav
happy02.wav
sad01.wav
angry01.wav



Minimum: at least 2 files per emotion for stable training.



🧠 Training the Model
Run:

python train_ser.py
This will:

Load audio files from data/

Extract MFCC features

Train a Random Forest model

Print accuracy & classification report

Save the model to models/ser_rf.joblib


🔍 Predict Emotion From an Audio File
python predict_ser.py path/to/file.wav



Example:

python predict_ser.py data/happy01.wav



The output looks like:

Predicted emotion: happy
happy: 0.83
sad: 0.10
angry: 0.07



🎤 Real-Time Prediction From Microphone
You can record a short audio clip (default 3 seconds) and instantly classify it:

python record_and_predict.py
Steps:

Script asks you to speak

Saves recording into recordings/

Loads the trained model

Prints predicted emotion + probabilities



##
📦 Requirements
Python 3.10 or 3.11

librosa

numpy

scikit-learn

soundfile

sounddevice (for mic)

joblib

```

✨ Features
Works with custom datasets

Easy to extend with new classes

MFCC-based feature extraction

Real-time emotion prediction from voice

Beginner-friendly code structure

No deep learning required




🙌 Credits
Built by Vishal Bharti
combining simplicity with machine learning fundamentals.

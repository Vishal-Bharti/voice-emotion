# record_and_predict.py
import os
import time
import joblib
import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa

MODEL_OUT = "models/ser_rf.joblib"
SR = 22050          # must match model's SR used during training
CHANNELS = 1

def record_wav(out_path, duration=3, sr=SR):
    """
    Record `duration` seconds from default microphone and save to out_path.
    """
    print(f"Recording {duration}s from microphone (sr={sr}) — speak now...")
    recording = sd.rec(int(duration * sr), samplerate=sr, channels=CHANNELS, dtype='float32')
    sd.wait()
    # recording shape: (samples, channels)
    sf.write(out_path, recording, sr)
    print("Saved recording to", out_path)

def extract_features_from_wav(path, sr=SR, n_mfcc=13):
    y, sr = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])

def predict_file(path):
    if not os.path.exists(MODEL_OUT):
        raise FileNotFoundError(f"Model not found at {MODEL_OUT}. Train first or update MODEL_OUT.")
    data = joblib.load(MODEL_OUT)
    clf = data["model"]
    sr_model = data.get("sr", SR)
    n_mfcc = data.get("n_mfcc", 13)

    feat = extract_features_from_wav(path, sr=sr_model, n_mfcc=n_mfcc).reshape(1, -1)
    pred = clf.predict(feat)[0]
    proba = clf.predict_proba(feat)[0]
    labels = clf.classes_
    print("\nPredicted emotion:", pred)
    idxs = np.argsort(proba)[::-1][:3]
    for i in idxs:
        print(f"  {labels[i]}: {proba[i]:.2f}")

if __name__ == "__main__":
    # change as you want
    out_dir = "recordings"
    os.makedirs(out_dir, exist_ok=True)
    timestamp = int(time.time())
    out_path = os.path.join(out_dir, f"mic_{timestamp}.wav")

    # record - set seconds as needed (2-5s is good)
    record_wav(out_path, duration=5)

    # predict
    try:
        predict_file(out_path)
    except Exception as e:
        print("Prediction failed:", e)
        print("Make sure models/ser_rf.joblib exists and the model was trained with the same sample rate.")

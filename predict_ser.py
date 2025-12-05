import sys, librosa, joblib, numpy as np

MODEL_OUT = "models/ser_rf.joblib"

def extract_features_from_wav(path, sr=22050, n_mfcc=13):
    y, sr = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_ser.py path/to/file.wav"); sys.exit(1)
    wav = sys.argv[1]
    data = joblib.load(MODEL_OUT)
    clf = data["model"]; sr = data.get("sr", 22050); n_mfcc = data.get("n_mfcc", 13)
    feat = extract_features_from_wav(wav, sr=sr, n_mfcc=n_mfcc).reshape(1, -1)
    pred = clf.predict(feat)[0]
    proba = clf.predict_proba(feat)[0]
    labels = clf.classes_
    print("Predicted emotion:", pred)
    idxs = np.argsort(proba)[::-1][:3]
    for i in idxs:
        print(f"  {labels[i]}: {proba[i]:.2f}")

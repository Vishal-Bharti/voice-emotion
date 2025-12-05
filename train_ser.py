import os, numpy as np, librosa, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

DATA_DIR = "data"
MODEL_OUT = "models/ser_rf.joblib"
SR = 22050
N_MFCC = 13

def get_label_from_fname(fname):
    return fname.split("_")[0].lower()

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])

def main():
    X, y = [], []
    if not os.path.isdir(DATA_DIR):
        print("Create a folder named 'data' and put WAV files inside (see instructions).")
        return
    for fname in os.listdir(DATA_DIR):
        if not fname.lower().endswith(".wav"):
            continue
        label = get_label_from_fname(fname)
        path = os.path.join(DATA_DIR, fname)
        try:
            feat = extract_features(path)
            X.append(feat); y.append(label)
            print("Loaded:", fname, "->", label)
        except Exception as e:
            print("Error", fname, e)
    X = np.array(X); y = np.array(y)
    if len(X) == 0:
        print("No audio files found in", DATA_DIR); return
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": clf, "sr": SR, "n_mfcc": N_MFCC}, MODEL_OUT)
    print("Saved model to", MODEL_OUT)

if __name__ == "__main__":
    main()

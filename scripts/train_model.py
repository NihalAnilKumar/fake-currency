import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from preprocess import preprocess_image
from features import extract_features_classical, extract_features_cnn

def train_and_save_model(dataset_dir, model_path='models/classifier.pkl', batch_size=10, test_size=0.3, random_state=42):
    # ---------------- Ensure the folder exists ----------------
    model_dir = os.path.dirname(model_path)
    os.makedirs(model_dir, exist_ok=True)

    X, y = [], []
    classes = ['genuine', 'fake']

    # Collect all image paths and labels
    image_paths = []
    labels = []
    for label, cls in enumerate(classes):
        folder = os.path.join(dataset_dir, cls)
        files = os.listdir(folder)
        for f in files:
            image_paths.append(os.path.join(folder, f))
            labels.append(label)

    total_images = len(image_paths)
    print(f"Total images collected: {total_images}")

    # ---------------- Feature Extraction ----------------
    for start_idx in range(0, total_images, batch_size):
        end_idx = min(start_idx + batch_size, total_images)
        batch_paths = image_paths[start_idx:end_idx]
        batch_labels = labels[start_idx:end_idx]

        for i, path in enumerate(batch_paths):
            try:
                roi, edges = preprocess_image(path)
                classical_feats = extract_features_classical(roi, edges)
                cnn_feats = extract_features_cnn(roi)
                features = np.hstack([classical_feats, cnn_feats])
                X.append(features)
                y.append(batch_labels[i])
            except Exception as e:
                print(f"Skipping {path} due to error: {e}")

        print(f"Processed images {start_idx + 1} to {end_idx}/{total_images}")

    X = np.array(X)
    y = np.array(y)

    # ---------------- Train-Test Split ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Training on {len(X_train)} images, Testing on {len(X_test)} images")

    # ---------------- Train Classifier ----------------
    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf.fit(X_train, y_train)

    # ---------------- Evaluate on Test Set ----------------
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc*100:.2f}%")

    # ---------------- Save Model ----------------
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")

    return clf, X_test, y_test  # Optional return for further evaluation

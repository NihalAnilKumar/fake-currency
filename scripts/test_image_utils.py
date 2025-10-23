import os
import pickle
import numpy as np
from preprocess import preprocess_image
from features import extract_features_classical, extract_features_cnn

def test_image(model_path, image_path):
    """
    Test a single image against the trained model.
    
    Args:
        model_path (str): Path to the saved model file
        image_path (str): Path to the image to test
    
    Returns:
        tuple: (prediction, confidence, class_name)
    """
    try:
        # Load the trained model
        with open(model_path, 'rb') as f:
            clf = pickle.load(f)
        
        # Preprocess the image
        roi, edges = preprocess_image(image_path)
        
        # Extract features
        classical_feats = extract_features_classical(roi, edges)
        cnn_feats = extract_features_cnn(roi)
        features = np.hstack([classical_feats, cnn_feats])
        
        # Make prediction
        prediction = clf.predict([features])[0]
        confidence = clf.predict_proba([features])[0]
        
        # Get class name
        class_names = ['genuine', 'fake']
        class_name = class_names[prediction]
        confidence_score = max(confidence)
        
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Prediction: {class_name}")
        print(f"Confidence: {confidence_score:.3f}")
        print(f"Probabilities: Genuine={confidence[0]:.3f}, Fake={confidence[1]:.3f}")
        print("-" * 50)
        
        return prediction, confidence_score, class_name
        
    except Exception as e:
        print(f"Error testing image {image_path}: {e}")
        return None, None, None

def test_batch_images(model_path, image_folder, class_name=None):
    """
    Test all images in a folder.
    
    Args:
        model_path (str): Path to the saved model file
        image_folder (str): Path to folder containing images
        class_name (str): Optional class name for reference
    """
    if not os.path.exists(image_folder):
        print(f"Folder not found: {image_folder}")
        return
    
    files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not files:
        print(f"No image files found in {image_folder}")
        return
    
    print(f"\nTesting {len(files)} images from {class_name or 'folder'}:")
    print("=" * 60)
    
    correct_predictions = 0
    total_predictions = 0
    
    for file in files:
        image_path = os.path.join(image_folder, file)
        prediction, confidence, predicted_class = test_image(model_path, image_path)
        
        if prediction is not None:
            total_predictions += 1
            # If class_name is provided, check if prediction is correct
            if class_name:
                expected_label = 0 if class_name == 'genuine' else 1
                if prediction == expected_label:
                    correct_predictions += 1
    
    if class_name and total_predictions > 0:
        accuracy = correct_predictions / total_predictions
        print(f"\nAccuracy for {class_name} images: {accuracy:.3f} ({correct_predictions}/{total_predictions})")
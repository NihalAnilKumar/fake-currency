# scripts/features.py
import numpy as np
from skimage.feature import local_binary_pattern
# Compat for scikit-image API changes and American spelling
try:
    from skimage.feature import graycomatrix, graycoprops
except ImportError:
    from skimage.feature.texture import graycomatrix, graycoprops
from PIL import Image
import cv2

# Try to enable CNN features; fall back gracefully if unavailable
CNN_AVAILABLE = True
try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    try:
        from torchvision.models import ResNet18_Weights
        _weights = ResNet18_Weights.DEFAULT
        _backbone = models.resnet18(weights=_weights)
    except Exception:
        _weights = None
        _backbone = models.resnet18(weights=None)

    _cnn_model = torch.nn.Sequential(*list(_backbone.children())[:-1])
    _cnn_model.eval()

    if _weights is not None:
        _transform = _weights.transforms()
    else:
        _transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
except Exception:
    CNN_AVAILABLE = False
    _cnn_model = None
    _transform = None

# ---------------- Classical Features ----------------
def extract_features_classical(roi, edges):
    features = []
    # enforce expected dtypes for skimage/cv2
    if roi.dtype != np.uint8:
        roi = roi.astype(np.uint8, copy=False)
    if edges.dtype != np.uint8:
        edges = edges.astype(np.uint8, copy=False)
    
    # LBP
    lbp = local_binary_pattern(roi, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
    features.extend(lbp_hist)
    
    # GLCM
    glcm = graycomatrix(roi, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    features.append(graycoprops(glcm, 'contrast')[0, 0])
    features.append(graycoprops(glcm, 'correlation')[0, 0])
    
    # Edge count
    features.append(np.sum(edges > 0))
    
    # Contour area
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    features.append(np.mean(areas) if areas else 0)
    
    # Statistical
    features.append(np.mean(roi))
    features.append(np.std(roi))
    
    return np.array(features, dtype=np.float32)

# ---------------- CNN Features ----------------
def extract_features_cnn(roi):
    if not CNN_AVAILABLE:
        return np.array([], dtype=np.float32)
    
    try:
        # Convert grayscale ROI to RGB for CNN
        if len(roi.shape) == 2:
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        else:
            roi_rgb = roi
        
        pil_img = Image.fromarray(roi_rgb)
        img_tensor = _transform(pil_img).unsqueeze(0)
        
        with torch.no_grad():
            feats = _cnn_model(img_tensor)
        
        return feats.flatten().numpy().astype(np.float32, copy=False)
    except Exception as e:
        print(f"CNN feature extraction failed: {e}")
        return np.array([], dtype=np.float32)

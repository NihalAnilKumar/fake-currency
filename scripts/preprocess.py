# scripts/preprocess.py
import cv2

def preprocess_image(image_path, roi_ratio=0.6):
    """
    Preprocess ₹500 note image:
    - Read
    - Denoise
    - Grayscale conversion
    - Edge detection
    - ROI extraction
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Denoising
    denoised = cv2.GaussianBlur(image, (5, 5), 0)
    
    # Grayscale
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # ROI extraction (center crop)
    h, w = gray.shape
    start_h = int((1 - roi_ratio) / 2 * h)
    start_w = int((1 - roi_ratio) / 2 * w)
    end_h = start_h + int(h * roi_ratio)
    end_w = start_w + int(w * roi_ratio)
    
    roi = gray[start_h:end_h, start_w:end_w]
    edges_roi = edges[start_h:end_h, start_w:end_w]
    
    return roi, edges_roi

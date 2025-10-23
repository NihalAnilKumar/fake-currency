# Fake Currency Detection System

A machine learning-based system for detecting fake currency notes using computer vision and deep learning techniques.

## Features

- **Hybrid Feature Extraction**: Combines classical computer vision features (LBP, GLCM, edge detection) with CNN features
- **High Accuracy**: Achieves ~85% accuracy on test data
- **Easy-to-use GUI**: Simple graphical interface for testing individual images
- **Batch Processing**: Can process entire datasets for training and evaluation
- **Robust Preprocessing**: Handles various image formats and applies denoising

## Project Structure

```
FakeCurrencyDetection/
├── dataset/
│   ├── genuine/          # Genuine currency images
│   └── fake/             # Fake currency images
├── models/
│   └── classifier.pkl    # Trained model file
├── scripts/
│   ├── features.py       # Feature extraction functions
│   ├── preprocess.py     # Image preprocessing
│   ├── train_model.py    # Model training script
│   └── test_image_utils.py # Testing utilities
├── main.py               # Main training script
├── gui_app.py           # GUI application
└── requirements.txt     # Python dependencies
```

## Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model

Run the main script to train the model:

```bash
python main.py
```

This will:
- Process all images in the `dataset/genuine` and `dataset/fake` folders
- Extract features using both classical CV and CNN methods
- Train a Random Forest classifier
- Save the trained model to `models/classifier.pkl`
- Display training accuracy

### 2. Using the GUI Application

Launch the graphical interface:

```bash
python gui_app.py
```

Features:
- Click "Select Image" to choose a currency image
- View prediction results with confidence scores
- Color-coded results (green for genuine, red for fake)
- Warning for low-confidence predictions

### 3. Programmatic Testing

You can also test images programmatically:

```python
import sys
import os

# Add scripts to path
project_root = os.path.dirname(os.path.abspath(__file__))
scripts_path = os.path.join(project_root, 'scripts')
sys.path.append(scripts_path)

from test_image_utils import test_image

# Test a single image
model_path = "models/classifier.pkl"
image_path = "path/to/your/image.jpg"
prediction, confidence, class_name = test_image(model_path, image_path)
```

## Technical Details

### Feature Extraction

**Classical Features:**
- Local Binary Pattern (LBP) histogram
- Gray-Level Co-occurrence Matrix (GLCM) properties
- Edge count and contour analysis
- Statistical measures (mean, standard deviation)

**CNN Features:**
- ResNet-18 pre-trained model
- 512-dimensional feature vector
- Automatic fallback if PyTorch is unavailable

### Model Architecture

- **Algorithm**: Random Forest Classifier
- **Estimators**: 100 trees
- **Feature Vector**: ~520 dimensions (classical + CNN features)
- **Training Split**: 70% training, 30% testing

### Preprocessing Pipeline

1. **Image Loading**: Supports JPG, PNG, BMP formats
2. **Denoising**: Gaussian blur filter
3. **Grayscale Conversion**: RGB to grayscale
4. **Edge Detection**: Canny edge detector
5. **ROI Extraction**: Center crop (60% of original size)

## Dataset Requirements

- **Format**: JPG images recommended
- **Organization**: 
  - `dataset/genuine/` - Contains genuine currency images
  - `dataset/fake/` - Contains fake currency images
- **Size**: Any resolution (automatically resized for CNN features)

## Performance

- **Training Time**: ~5-10 minutes on CPU (671 images)
- **Inference Time**: <1 second per image
- **Memory Usage**: ~2GB during training
- **Accuracy**: ~85% on test set

## Troubleshooting

### Common Issues

1. **"Model file not found"**
   - Run `python main.py` first to train the model

2. **Import errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`

3. **CNN features not working**
   - Install PyTorch: `pip install torch torchvision`
   - The system will fallback to classical features only if CNN fails

4. **Low accuracy**
   - Ensure dataset has sufficient examples (recommended: 100+ per class)
   - Check image quality and preprocessing

### Dependencies

- Python 3.7+
- OpenCV 4.8+
- scikit-learn 1.3+
- scikit-image 0.21+
- PyTorch 2.0+ (optional, for CNN features)
- Pillow 10.0+
- NumPy 1.24+

## Future Improvements

- [ ] Support for multiple currency denominations
- [ ] Real-time camera input
- [ ] Mobile app integration
- [ ] Advanced CNN architectures
- [ ] Data augmentation techniques
- [ ] Model ensemble methods

## License

This project is for educational and research purposes. Please ensure compliance with local laws regarding currency handling and detection systems.

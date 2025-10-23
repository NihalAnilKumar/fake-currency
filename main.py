import sys
import os


# ---------------- 0. Setup paths ----------------
# Detect project root automatically
project_root = os.path.dirname(os.path.abspath(__file__))
print("Project root:", project_root)

# Scripts folder (if modules are in 'scripts')
scripts_path = os.path.join(project_root, 'scripts')
if scripts_path not in sys.path:
    sys.path.append(scripts_path)

# Import modules after adding scripts to path
from train_model import train_and_save_model
from test_image_utils import test_image



# Dataset and models folders
dataset_path = os.path.join(project_root, 'dataset')
models_path = os.path.join(project_root, 'models')
os.makedirs(models_path, exist_ok=True)  # Ensure models folder exists

# ---------------- 1. Train the model ----------------
model_file_path = os.path.join(models_path, 'classifier.pkl')
clf, X_test, y_test = train_and_save_model(
    dataset_dir=dataset_path,
    model_path=model_file_path,
    batch_size=5,      # small batch size for CPU
    test_size=0.3,     # 70-30 split
    random_state=42
)



# ---------------- 3. (Optional) Test all images in dataset ----------------
# Uncomment below to test all images and see predictions
"""
for cls in ['genuine', 'fake']:
    folder = os.path.join(dataset_path, cls)
    files = os.listdir(folder)
    print(f"\nTesting images in {cls} folder:")
    for f in files:
        img_path = os.path.join(folder, f)
        test_image(model_file_path, img_path)
"""

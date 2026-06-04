import os
import numpy as np
import joblib
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR    = "./extracted_photos"   
MODEL_PATH  = "./my_svm_model.pkl"
MAX_IMAGES  = 5000                   

# ── Step 1: Elite Pre-trained Feature Extractor (No TensorFlow) ───────────────
print("🧠 Loading Pre-trained ResNet-18 Feature Extractor...")
# Load weights and set to evaluation mode
weights = models.ResNet18_Weights.DEFAULT
base_model = models.resnet18(weights=weights)
# Strip the final classification layer so it acts purely as a 512-feature extractor
base_model = torch.nn.Sequential(*list(base_model.children())[:-1])
base_model.eval()

# Standard ImageNet image transformations
transform_pipeline = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_deep_features(img_path: str) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    tensor = transform_pipeline(img).unsqueeze(0) # Add batch dimension
    
    with torch.no_grad():
        features = base_model(tensor)
    
    return features.flatten().numpy()

def load_dataset(data_dir: str, max_per_class: int = None):
    X, y = [], []
    class_names = sorted(os.listdir(data_dir))
    class_names = [c for c in class_names if os.path.isdir(os.path.join(data_dir, c))]

    print(f"\n📂 Found classes: {class_names}")

    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        files     = [f for f in os.listdir(class_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]

        if max_per_class:
            files = files[:max_per_class]

        print(f"   Extracting deep features from {len(files):,} images in '{class_name}'...")

        for count, fname in enumerate(files):
            try:
                path = os.path.join(class_dir, fname)
                feat = extract_deep_features(path)
                X.append(feat)
                y.append(label)
                
                if (count + 1) % 200 == 0:
                    print(f"      ⚡ Processed {count + 1}/{len(files)}...")
            except Exception as e:
                print(f"   ⚠️  Skipped {fname}: {e}")

    return np.array(X), np.array(y), class_names

# ── Main Training Flow ────────────────────────────────────────────────────────
if __name__ == "__main__":
    X, y, class_names = load_dataset(DATA_DIR, MAX_IMAGES)
    print(f"\n📊 Matrix Confirmed: Features per image = {X.shape[1]} (ResNet Embeddings)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🏗️  Standardizing feature space...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print("⚙️  Fitting SVM Plane on Deep Embeddings...")
    svm_model = SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", random_state=42)
    svm_model.fit(X_train_scaled, y_train)

    y_pred = svm_model.predict(X_test_scaled)
    print(f"\n{'─'*45}\n🏆 High-Accuracy Validation Result: {accuracy_score(y_test, y_pred)*100:.1f}%\n{'─'*45}")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Save components (Scaler + SVM)
    joblib.dump({"scaler": scaler, "model": svm_model}, MODEL_PATH)
    print(f"✅ High-accuracy model saved to '{MODEL_PATH}'")
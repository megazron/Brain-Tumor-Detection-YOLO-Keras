# Brain Tumor Detection Model Training Template
# This code is made by MegaZroN, portfolio https://megazron.com
# Trains a YOLOv8 model for brain tumor detection, evaluates it, and saves the model.
# Modify paths, model parameters, and visualization settings as needed.

import os
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO
import shutil

# Define paths (update as needed)
output_root = "path/to/BrainTumorYOLO"  # Root directory for dataset and outputs
class_names = ['pituitary_tumor', 'no_tumor', 'meningioma_tumor', 'glioma_tumor']  # Class names

# Train YOLOv8 model
def train_yolo():
    """
    Train a YOLOv8 model with specified parameters.
    Adjust model type, epochs, image size, batch size, and device as needed.
    """
    model = YOLO('yolov8n.pt')  # Load pre-trained YOLOv8 nano (or other variant)
    print("Training YOLOv8 model...")
    results = model.train(
        data=os.path.join(output_root, 'data.yaml'),
        epochs=100,  # Number of training epochs
        imgsz=640,   # Image size
        batch=16,    # Batch size
        device='cpu',  # Set to '0' for GPU if available
        augment=True,  # Enable data augmentation
        lr0=0.001,     # Initial learning rate
        patience=10    # Early stopping patience
    )
    return model, results

# Evaluate and visualize
def evaluate_and_visualize(model):
    """
    Evaluate the model on the test set and visualize predictions.
    Update test image path and visualization settings as needed.
    """
    # Evaluate on test set
    metrics = model.val(data=os.path.join(output_root, 'data.yaml'), split='test')
    print(f"Test mAP@0.5: {metrics.box.map50:.4f}")
    print(f"Test mAP@0.5:0.95: {metrics.box.map:.4f}")

    # Visualize prediction on sample image
    sample_img = "path/to/sample_image.jpg"  # Update with path to a test image
    results = model.predict(sample_img, conf=0.5)
    result = results[0]
    
    img = cv2.imread(sample_img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        conf = box.conf[0]
        label = f"{class_names[class_id]} {conf:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.title('Sample Prediction')
    plt.show()

# Save model
def save_model(model):
    """
    Save the trained model in .pt and .onnx formats.
    Update save paths as needed.
    """
    pt_path = os.path.join(output_root, 'brain_tumor_yolo.pt')
    model.save(pt_path)
    print(f"Model saved as: {pt_path}")
    
    onnx_path = os.path.join(output_root, 'brain_tumor_yolo.onnx')
    model.export(format='onnx')
    shutil.move('yolov8n.onnx', onnx_path)
    print(f"Model exported as: {onnx_path}")

if __name__ == "__main__":
    model, results = train_yolo()
    evaluate_and_visualize(model)
    save_model(model)

# 🧠 Brain Tumor Detection — YOLO vs VGG16  

## 📌 Overview  
This project explores **two separate deep learning approaches** for Brain Tumor Detection from MRI scans:  

1. **YOLO (You Only Look Once)** → Object detection approach.  
2. **VGG16 (Keras CNN model)** → Image classification approach.  

Both models were trained and evaluated to compare **accuracy, generalization, and suitability for medical imaging applications**.  

---

## 📂 Repository Structure  

- `GUI_program.py` → GUI for tumor detection (VGG/YOLO switchable).  
- `GUI_Raspberry_pi.py` → Raspberry Pi-compatible GUI for real-time deployment. (Just attach a camera and it will work!)  
- `trainig_vgg16.py` → Training script for VGG16 CNN.  
- `traning_YOLO.py` → Training script for YOLO.  
- `yaml_prog.py` → Configuration (datasets, parameters).  
---

## 🚀 Approaches Compared  

### 🔹 YOLO (Object Detection)  
- Detects tumor regions in MRI scans.  
- Metrics: Precision, Recall, mAP50, mAP50-95.  
- Visualization: bounding boxes on tumor areas.  

📊 **Training Metrics**  
![YOLO Training Results](results.png)  

📌 **Findings**:  
- Precision & Recall > **90%**  
- mAP@0.5 > **0.9**  
- Model generalizes well on validation data  

---

### 🔹 VGG16 (Classification)  
- Classifies MRI scans as Tumor vs Non-Tumor.  
- Metrics: Accuracy & Loss (Training vs Validation).  

📊 **Training Curves**  
![VGG16 Training](VGG16_Training_curve.jpg)  

📌 **Findings**:  
- Training Accuracy → ~98%  
- Validation Accuracy → ~72%  
- Validation Loss increases → clear **overfitting** issue  

---

## 📊 Confusion Matrix & Curves  

- **Confusion Matrix (YOLO)**  
![Confusion Matrix](confusion_matrix.png)  

- **Precision-Recall & F1 Curves**  
![PR Curve](PR_curve.png)  
![F1 Curve](F1_curve.png)  

---

## 🖼️ Sample Predictions  

- **YOLO Detection Examples**  
![Val Batch Predictions](val_batch1_pred.jpg)  

- **Dataset Batches**  
![Train Batch](train_batch0.jpg)  

---

## 📈 Model Comparison  

| Model   | Strengths | Weaknesses | Best Use Case |
|---------|-----------|------------|---------------|
| **YOLO** | High precision, strong generalization, localizes tumor region | Requires more computation | **Detection + Localization** |
| **VGG16** | Simple classification pipeline, high training accuracy | Overfits easily, weak validation accuracy | **Binary classification** |

---

## 🔮 Future Work  

- Improve VGG16 with **data augmentation & dropout**.  
- Deploy YOLO model on **Raspberry Pi (edge inference)**.  
- Add **explainability tools (Grad-CAM, heatmaps)**.  
- Expand dataset for better generalization.  

---

### **👨‍💻 Author**

Developed by MegaZroN (Gaus Mohiuddin Sayyad)
🌐 Portfolio: https://megazron.com


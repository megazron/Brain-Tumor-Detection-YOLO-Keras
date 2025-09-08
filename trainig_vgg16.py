# Brain Tumor Detection VGG16 Model Training Template
# This code is made by MegaZroN, portfolio https://megazron.com
# Trains a VGG16-based model for brain tumor classification, evaluates it, and saves the model.
# Modify dataset paths, model architecture, and training parameters as needed.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.applications import VGG16
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Define dataset paths (update as needed)
train_paths = [
    "path/to/Training/pituitary_tumor",
    "path/to/Training/no_tumor",
    "path/to/Training/meningioma_tumor",
    "path/to/Training/glioma_tumor"
]
test_paths = [
    "path/to/Testing/pituitary_tumor",
    "path/to/Testing/no_tumor",
    "path/to/Testing/meningioma_tumor",
    "path/to/Testing/glioma_tumor"
]

# Function to load and preprocess images
def load_images(paths, img_size=(224, 224)):
    """
    Load and preprocess images from specified paths.
    Adjust image size or preprocessing steps as needed.
    """
    images = []
    labels = []
    class_names = ['pituitary_tumor', 'no_tumor', 'meningioma_tumor', 'glioma_tumor']
    
    for i, path in enumerate(paths):
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)  # Load in color for VGG16
            if img is None:
                print(f"Failed to load image: {img_path}")
                continue
            img = cv2.resize(img, img_size)  # Resize to match model input
            img = img / 255.0  # Normalize pixel values
            images.append(img)
            labels.append(i)  # Assign label based on folder index
    
    images = np.array(images)  # Shape: (N, img_size[0], img_size[1], 3)
    labels = to_categorical(labels, num_classes=len(class_names))  # One-hot encode
    return images, labels, class_names

# Load training and testing data
print("Loading training data...")
X_train, y_train, class_names = load_images(train_paths)
print("Loading testing data...")
X_test, y_test, _ = load_images(test_paths)
print(f"Training data shape: {X_train.shape}, Labels shape: {y_train.shape}")
print(f"Testing data shape: {X_test.shape}, Labels shape: {y_test.shape}")

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)

# Build model using VGG16
def build_model(num_classes=4):
    """
    Build a VGG16-based model with custom layers.
    Modify architecture or hyperparameters as needed.
    """
    # Load pre-trained VGG16 model (without top layers)
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create final model
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Initialize and summarize model
model = build_model()
model.summary()

# Learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Train the model with data augmentation
print("Training model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=30,  # Adjust number of epochs
    validation_data=(X_test, y_test),
    callbacks=[lr_scheduler]
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

# Plot training history
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()

# Function to predict on a single image
def predict_image(img_path, model, img_size=(224, 224)):
    """
    Predict the class of a single image.
    Update image size or preprocessing as needed.
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}")
        return None
    img = cv2.resize(img, img_size)
    img = img / 255.0
    img = img.reshape(1, img_size[0], img_size[1], 3)
    prediction = model.predict(img)
    predicted_class = class_names[np.argmax(prediction)]
    return predicted_class

# Example prediction
sample_img = "path/to/sample_image.jpg"  # Update with path to a test image
predicted_class = predict_image(sample_img, model)
if predicted_class:
    print(f"Predicted Class for sample image: {predicted_class}")

# Save the model in both .h5 and .keras formats
model.save(os.path.join(output_root, "brain_tumor_model.h5"))
model.save(os.path.join(output_root, "brain_tumor_model.keras"))
print(f"Model saved as 'brain_tumor_model.h5' and 'brain_tumor_model.keras' at {output_root}")
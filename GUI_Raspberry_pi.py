# Brain Tumor Detection GUI Template for Raspberry Pi
# This code is made by MegaZroN, portfolio https://megazron.com
# Designed for brain tumor detection using a pre-trained TensorFlow model and OpenCV camera input.
# Displays original and tumor-highlighted images using Grad-CAM on a Tkinter GUI.
# Modify model path, camera settings, and display parameters as needed.

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
import os

# Suppress oneDNN warnings for ARM compatibility (Raspberry Pi)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

class BrainTumorGUI:
    def __init__(self, root):
        """
        Initialize the GUI, load the model, and set up the interface.
        Modify model path, class names, and window size as needed.
        """
        self.root = root
        self.root.title("Brain Tumor Detection (Raspberry Pi)")
        self.root.geometry("600x480")  # Adjust for display size
        self.root.configure(bg="#f0f0f0")

        # Load the trained model
        self.model_path = "path/to/brain_tumor_model.keras"  # Update model path
        try:
            self.model = load_model(self.model_path, compile=False)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.root.quit()
        self.class_names = ['glioma_tumor', 'no_tumor', 'meningioma_tumor', 'pituitary_tumor']  # Update class names
        self.last_conv_layer_name = 'block5_conv3'  # Update to match your model's last convolutional layer

        # GUI Layout
        self.create_widgets()

        # Camera variables
        self.cap = None
        self.is_camera_active = False

    def create_widgets(self):
        """
        Create GUI elements including buttons, labels, and canvases for image display.
        Customize button styles, text, and canvas sizes as needed.
        """
        # Header
        header = tk.Label(self.root, text="Brain Tumor Detection", font=("Arial", 16, "bold"), bg="#f0f0f0", fg="#333")
        header.pack(pady=10)

        # Button Frame
        btn_frame = tk.Frame(self.root, bg="#f0f0f0")
        btn_frame.pack(pady=10)

        # Detect from Camera Button
        btn_camera = tk.Button(btn_frame, text="Detect from Camera", command=self.detect_from_camera,
                              font=("Arial", 10), bg="#4CAF50", fg="white", width=18, relief="flat")
        btn_camera.pack(side=tk.LEFT, padx=5)

        # Detect from Image Button
        btn_image = tk.Button(btn_frame, text="Detect from Image", command=self.detect_from_image,
                             font=("Arial", 10), bg="#2196F3", fg="white", width=18, relief="flat")
        btn_image.pack(side=tk.LEFT, padx=5)

        # Image Display Frame
        self.image_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.image_frame.pack(pady=10)

        # Original Image Label and Canvas
        self.original_label = tk.Label(self.image_frame, text="Original Image", font=("Arial", 10), bg="#f0f0f0")
        self.original_label.pack(side=tk.LEFT, padx=10)
        self.original_canvas = tk.Canvas(self.image_frame, width=200, height=200, bg="white", highlightthickness=1)
        self.original_canvas.pack(side=tk.LEFT, padx=10)

        # Result Image Label and Canvas
        self.result_label = tk.Label(self.image_frame, text="Tumor Highlighted", font=("Arial", 10), bg="#f0f0f0")
        self.result_label.pack(side=tk.LEFT, padx=10)
        self.result_canvas = tk.Canvas(self.image_frame, width=200, height=200, bg="white", highlightthickness=1)
        self.result_canvas.pack(side=tk.LEFT, padx=10)

        # Prediction Label
        self.prediction_label = tk.Label(self.root, text="Prediction: None", font=("Arial", 12, "bold"), bg="#f0f0f0", fg="#333")
        self.prediction_label.pack(pady=10)

    def preprocess_image(self, img):
        """
        Preprocess image for model input (resize and normalize).
        Adjust image size or preprocessing steps as needed.
        """
        img = img.resize((224, 224))  # Adjust size to match model input
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        return img_array

    def get_gradcam_heatmap(self, img_array, predicted_class):
        """
        Generate Grad-CAM heatmap for visualizing model focus.
        Update last_conv_layer_name if using a different model architecture.
        """
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(self.last_conv_layer_name).output, self.model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, predicted_class]
        grads = tape.gradient(loss, conv_outputs)[0]
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_mean(conv_outputs * pooled_grads, axis=-1)
        heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
        return heatmap

    def process_image(self, img):
        """
        Process image through the model, generate heatmap, and display results.
        Customize heatmap intensity or output format as needed.
        """
        img_array = self.preprocess_image(img)
        prediction = self.model.predict(img_array)
        predicted_class = np.argmax(prediction, axis=1)[0]
        predicted_label = self.class_names[predicted_class]

        # Generate heatmap
        heatmap = self.get_gradcam_heatmap(img_array, predicted_class)
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Superimpose heatmap
        original_img = image.img_to_array(img.resize((224, 224))).astype(np.uint8)
        superimposed_img = heatmap * 0.4 + original_img  # Adjust heatmap intensity
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

        # Display images
        self.display_images(img, superimposed_img, predicted_label)

    def display_images(self, original_img, result_img, predicted_label):
        """
        Display original and heatmap-superimposed images on canvases.
        Adjust canvas sizes or display format as needed.
        """
        original_pil = original_img.resize((200, 200))
        result_pil = Image.fromarray(result_img)

        self.original_photo = ImageTk.PhotoImage(original_pil)
        self.original_canvas.create_image(0, 0, anchor=tk.NW, image=self.original_photo)

        self.result_photo = ImageTk.PhotoImage(result_pil)
        self.result_canvas.create_image(0, 0, anchor=tk.NW, image=self.result_photo)

        self.prediction_label.config(text=f"Prediction: {predicted_label}")

    def detect_from_image(self):
        """
        Load and process an image file for tumor detection.
        Update file types or dialog options as needed.
        """
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if file_path:
            try:
                img = Image.open(file_path)
                self.process_image(img)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to process image: {str(e)}")

    def detect_from_camera(self):
        """
        Open camera feed and allow image capture for processing.
        Update camera index or resolution as needed.
        """
        if not self.is_camera_active:
            try:
                self.cap = cv2.VideoCapture(0)  # Update camera index if needed
                if not self.cap.isOpened():
                    raise Exception("Cannot access camera")
                self.is_camera_active = True
                self.camera_window = tk.Toplevel(self.root)
                self.camera_window.title("Camera Feed")
                self.camera_canvas = tk.Canvas(self.camera_window, width=640, height=480)
                self.camera_canvas.pack()
                self.capture_btn = tk.Button(self.camera_window, text="Capture", command=self.capture_image,
                                           font=("Arial", 10), bg="#4CAF50", fg="white")
                self.capture_btn.pack(pady=10)
                self.update_camera()
            except Exception as e:
                messagebox.showerror("Error", f"Cannot access camera: {str(e)}")
                if self.cap:
                    self.cap.release()
                self.is_camera_active = False
        else:
            messagebox.showinfo("Info", "Camera is already active")

    def update_camera(self):
        """
        Update camera feed display in real-time.
        Adjust frame rate or resolution as needed.
        """
        if self.is_camera_active:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    raise Exception("Failed to read frame")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (640, 480))  # Adjust resolution
                self.camera_photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
                self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.camera_photo)
                self.root.after(10, self.update_camera)  # Adjust update interval
            except Exception as e:
                messagebox.showerror("Error", f"Camera update failed: {str(e)}")
                self.close_camera()

    def capture_image(self):
        """
        Capture an image from the camera and process it.
        Modify capture settings as needed.
        """
        try:
            ret, frame = self.cap.read()
            if not ret:
                raise Exception("Failed to capture frame")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            self.process_image(img)
            self.close_camera()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to capture image: {str(e)}")
            self.close_camera()

    def close_camera(self):
        """
        Close the camera and clean up resources.
        """
        if self.is_camera_active:
            if self.cap:
                self.cap.release()
            self.is_camera_active = False
            self.camera_window.destroy()

    def run(self):
        """
        Start the Tkinter main loop.
        """
        self.root.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    app = BrainTumorGUI(root)
    app.run()
# Brain Tumor YOLO Dataset YAML Generator Template
# This code is made by MegaZroN, portfolio https://megazron.com
# Generates a data.yaml file for YOLO model training.
# Modify paths and class names as needed.

import os

# Define paths and class names (update as needed)
output_root = "path/to/BrainTumorYOLO"  # Root directory for dataset
class_names = ['pituitary_tumor', 'no_tumor', 'meningioma_tumor', 'glioma_tumor']  # Class names

# Create data.yaml
def create_yaml():
    """
    Create a data.yaml file for YOLO training.
    Update dataset paths or structure as needed.
    """
    yaml_content = f"""
path: {output_root}
train: train/images
val: val/images
test: test/images
nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = os.path.join(output_root, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"data.yaml created at: {yaml_path}")

if __name__ == "__main__":
    create_yaml()
import os
import zipfile
import subprocess
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import json

print("🚀 Starting training script...")

# ===== Folders =====
dataset_path = "dataset"
model_folder = "models"
os.makedirs(model_folder, exist_ok=True)

# ===== Download dataset if not exists =====
dataset_zip = "new-plant-diseases-dataset.zip"
if not os.path.exists(dataset_path):
    print("📥 Dataset not found. Downloading from Kaggle...")
    subprocess.run([
        "kaggle", "datasets", "download",
        "-d", "vipoooool/new-plant-diseases-dataset",
        "-f", dataset_zip
    ], check=True)
    print("📦 Extracting dataset...")
    with zipfile.ZipFile(dataset_zip, "r") as zip_ref:
        zip_ref.extractall(dataset_path)
    print("✅ Dataset downloaded and extracted.")
else:
    print("✅ Dataset already exists.")

# ===== Detect actual train/valid folders =====
base_folder = os.path.join(dataset_path, "New Plant Diseases Dataset(Augmented)")
# sometimes the ZIP has an extra nested folder
if os.path.exists(os.path.join(base_folder, "New Plant Diseases Dataset(Augmented)")):
    base_folder = os.path.join(base_folder, "New Plant Diseases Dataset(Augmented)")

train_dir = os.path.join(base_folder, "train")
valid_dir = os.path.join(base_folder, "valid")

print("Train folder:", train_dir)
print("Valid folder:", valid_dir)

if not os.path.exists(train_dir) or not os.path.exists(valid_dir):
    raise FileNotFoundError("Train or valid directory not found! Check the dataset path.")

# ===== Data Generators =====
IMG_SIZE = 128
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

valid_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

valid_gen = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# ===== CNN Model =====
num_classes = len(train_gen.class_indices)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE,3)),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ===== Train Model =====
EPOCHS = 10
history = model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=EPOCHS
)

# ===== Save Model =====
model_path = os.path.join(model_folder, "plant_disease_cnn.h5")
model.save(model_path)
print(f"✅ Model saved at {model_path}")

# Save class indices
class_path = os.path.join(model_folder, "class_indices.json")
with open(class_path, "w") as f:
    json.dump(train_gen.class_indices, f)
print(f"✅ Class indices saved at {class_path}")

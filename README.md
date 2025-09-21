# leaf_disease_detection

# 🌿 Leaf Disease Detection

This project uses a **Convolutional Neural Network (CNN)** to detect plant diseases from leaf images.  
Users can upload a leaf image through a **Streamlit web app** to get the predicted disease.

---

## **Dataset**

- **Source:** [New Plant Diseases Dataset (Augmented) on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)  
- The dataset contains thousands of leaf images with 38 classes of healthy and diseased plants.  
- The `train_model.py` script can **automatically download and unzip** the dataset using the Kaggle API.

---

## **Folder Structure**

leaf_disease_detection/
│── dataset/ # Kaggle dataset will be downloaded here
│── models/ # Trained CNN model and class indices will be saved here
│── train_model.py # CNN training script
│── app.py # Streamlit app for inference
│── requirements.txt # Python dependencies
│── .venv/ # Python virtual environment (optional)




---

## **Installation**

1. **Create virtual environment (Python 3.10 recommended):**


python3.10 -m venv .venv
source .venv/bin/activate
Install dependencies:

bash
Copy code
pip install --upgrade pip
pip install -r requirements.txt
Setup Kaggle API key:

Download kaggle.json from Kaggle Account → API.

Move it to .kaggle folder:

bash
Copy code
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
Test the API:

bash
Copy code
kaggle datasets list
Training the Model
Run the training script:

python train_model.py


Download and unzip the Kaggle dataset if not present.

Prepare the data using ImageDataGenerator.

Train a CNN model for 10 epochs.

Save the model to models/plant_disease_cnn.h5.

Save class indices to models/class_indices.json.

Check printed paths to ensure train and valid directories are detected correctly.

Running the Streamlit App
 


streamlit run app.py
Upload a leaf image.

The app will display:

Uploaded image

Predicted disease

CNN Model Architecture
3 convolutional layers (32, 64, 128 filters)

MaxPooling after each conv layer

Flatten → Dense(256, ReLU) → Dropout(0.5) → Dense(num_classes, Softmax)

Dependencies
Python 3.10+

tensorflow-macos, tensorflow-metal

streamlit

opencv-python

numpy

pillow

scikit-learn

matplotlib

kaggle

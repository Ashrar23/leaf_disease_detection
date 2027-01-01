# 🌿 Leaf Disease Detection

Upload a photo of a leaf and a small convolutional neural network (CNN) predicts the plant disease.

## How it works
1. `train_model.py` trains a three-layer CNN on 128×128 images with augmentation, for 10 epochs.
2. The model and class names are saved in `models/`.
3. `app.py` is a Streamlit page that loads them and classifies an uploaded image.

**Dataset:** [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset), 38 classes of healthy and diseased leaves.

## Run it
```bash
pip install streamlit tensorflow pillow numpy kaggle
python train_model.py   # needs a Kaggle API token
streamlit run app.py
```
If the automatic download fails, download the dataset by hand and unzip it into `dataset/`.

**Built with:** Python · TensorFlow / Keras · Streamlit

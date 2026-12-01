# Skin Disease Classification with a CNN

A convolutional neural network built with TensorFlow/Keras that classifies skin-lesion images into **5 classes**: Acne, Contact Dermatitis, Eczema, Fungal Infection and Psoriasis.

**Result: 87.3% accuracy on the held-out test set (48 / 55 images).**

![Confusion matrix](results/confusion_matrix.png)

## Pipeline

1. **Dataset:** `generate_image_dataset.py` procedurally creates 350 images (70 per class, 96×96 px). Each class has its own visual pattern: ring-shaped lesions for fungal infection, silvery plaques for psoriasis, clustered spots for acne, and so on. Position, colour and noise are randomised for every image.
2. **Split:** `split_dataset.py` divides the images into train / validation / test sets (70 / 15 / 15), keeping one folder per class.
3. **Augmentation:** `ImageDataGenerator` applies rescaling, rotation, shifts, zoom and horizontal/vertical flips to the training set.
4. **Model:** 3 × (Conv2D → MaxPooling) blocks with 32 → 64 → 128 filters, then Flatten → Dense(128) → Dropout(0.4) → Softmax(5).
5. **Training:** Adam optimiser, categorical cross-entropy, up to 25 epochs with EarlyStopping on validation loss.
6. **Evaluation:** accuracy, weighted precision / recall / F1, confusion matrix and sample predictions.
7. **Inference:** `predict_image.py` loads the saved model and predicts the class of any new image.

## Results

| Training curves | Sample predictions |
|---|---|
| ![Training curves](results/training_curves.png) | ![Sample predictions](results/sample_predictions.png) |

Acne and Psoriasis were classified perfectly. Most errors came from Eczema, Contact Dermatitis and Fungal Infection, which share reddish, blotchy textures.

## Project structure

```
├── Skin_Disease_CNN_Project.ipynb   # full walkthrough: data → model → evaluation
├── generate_image_dataset.py        # builds the 5-class image dataset
├── split_dataset.py                 # 70/15/15 train/val/test split
├── predict_image.py                 # CLI prediction on a new image
├── skin_disease_cnn_model.h5        # trained model
├── class_indices.json               # label ↔ index mapping
└── results/                         # training curves, confusion matrix, sample predictions
```

## Run it

```bash
pip install tensorflow numpy pillow matplotlib scikit-learn
python generate_image_dataset.py
python split_dataset.py
jupyter notebook Skin_Disease_CNN_Project.ipynb    # train and evaluate
python predict_image.py path/to/image.png         # predict with the saved model
```

## Note on the data

Real clinical skin-disease photos were not available for this mini project, so the images are **synthetic**. The pipeline (augmentation, CNN, evaluation, inference) is the same one you would use on a real dermatology dataset such as HAM10000, and the next step is to retrain it on real images. This is a learning project and not a medical diagnostic tool.

## Tech stack

Python · TensorFlow / Keras · NumPy · Pillow · Matplotlib · scikit-learn

---
**Author:** [Aaqib Faiyad](https://www.linkedin.com/in/aaqib-faiyad-09853126a/)

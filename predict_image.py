"""
Predict the disease class of a new skin image using the trained CNN model.

Usage:
    python predict_image.py path/to/new_image.jpg

Requires:
    - skin_disease_cnn_model.h5   (produced by the training notebook, Part 10)
    - class_indices.json          (produced by the training notebook, Part 10)
"""
import sys
import json
import numpy as np


def predict_skin_disease(image_path,
                          model_path="skin_disease_cnn_model.h5",
                          class_indices_path="class_indices.json",
                          img_size=96):
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image as keras_image

    model = load_model(model_path)

    with open(class_indices_path) as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}

    img = keras_image.load_img(image_path, target_size=(img_size, img_size))
    arr = keras_image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    probs = model.predict(arr)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx])

    print(f"\nImage: {image_path}")
    print(f"Predicted class : {pred_class}")
    print(f"Confidence      : {confidence:.2%}\n")

    print("All class probabilities:")
    for idx in np.argsort(probs)[::-1]:
        print(f"  {idx_to_class[idx]:<22}{probs[idx]:.2%}")

    return pred_class, confidence


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict_image.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    predict_skin_disease(image_path)

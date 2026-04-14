import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from src.config import IMG_SIZE, MODEL_PATH, CLASS_NAMES


def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def predict_image(image: Image.Image):
    model = load_model(MODEL_PATH)
    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image, verbose=0)[0][0]

    if prediction >= 0.5:
        predicted_class = CLASS_NAMES[1]
        confidence = float(prediction)
    else:
        predicted_class = CLASS_NAMES[0]
        confidence = float(1 - prediction)

    return predicted_class, confidence
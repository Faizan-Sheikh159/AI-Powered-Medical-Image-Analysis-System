import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

from src.data_loader import load_data
from src.config import MODEL_PATH, CLASS_NAMES, OUTPUT_DIR
from src.utils import save_confusion_matrix


def main():
    print("Loading test data...")
    _, _, test_generator = load_data()

    print("Loading trained model...")
    model = load_model(MODEL_PATH)

    print("Evaluating...")
    loss, accuracy = model.evaluate(test_generator, verbose=1)

    predictions = model.predict(test_generator, verbose=0)
    y_pred = (predictions >= 0.5).astype(int).flatten()
    y_true = test_generator.classes

    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    save_confusion_matrix(y_true, y_pred, CLASS_NAMES, OUTPUT_DIR)
    print(f"Confusion matrix saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
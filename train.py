from src.data_loader import load_data
from src.model import build_model
from src.config import EPOCHS, MODEL_DIR, MODEL_PATH, OUTPUT_DIR
from src.utils import ensure_dir, plot_training_history


def main():
    print("Loading dataset...")
    train_generator, val_generator, _ = load_data()

    print("Building model...")
    model = build_model()

    print("Training model...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS
    )

    ensure_dir(MODEL_DIR)
    model.save(MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")

    plot_training_history(history, OUTPUT_DIR)
    print(f"Training plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
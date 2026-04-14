import os

# Image settings
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5

# Class names
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

# Dataset paths
BASE_DATA_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR = os.path.join(BASE_DATA_DIR, "val")
TEST_DIR = os.path.join(BASE_DATA_DIR, "test")

# Model and output paths
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "medical_model.h5")

OUTPUT_DIR = "outputs"
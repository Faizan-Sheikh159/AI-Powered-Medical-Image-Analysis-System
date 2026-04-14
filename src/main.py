from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import build_model
from src.train import split_data

data_dir = "data/"

X, y = load_data(data_dir)
X = preprocess_data(X)

X_train, X_test, y_train, y_test = split_data(X, y)

model = build_model()

model.fit(X_train, y_train, epochs=5)

model.save("models/model.h5")
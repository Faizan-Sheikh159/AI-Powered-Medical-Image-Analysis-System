# 🧠 AI-Powered Medical Image Analysis System

## 📌 Overview

This project implements an **AI-powered medical image analysis system** that can analyze **Chest X-ray images** and predict whether the patient is **NORMAL** or has **PNEUMONIA**.

The system simulates real-world healthcare AI applications by combining:

* Deep learning (Transfer Learning - MobileNetV2)
* Medical image preprocessing
* Model training and evaluation
* Real-time prediction using a web-based UI

---

## 🎯 Problem Statement

Design a system that can:

* Automatically analyze chest X-ray images
* Detect signs of pneumonia
* Assist in early diagnosis
* Reduce dependency on manual analysis

---

## 🧠 Key Features

* ✅ Chest X-ray classification (NORMAL vs PNEUMONIA)
* ✅ Transfer learning using MobileNetV2
* ✅ Image preprocessing and augmentation
* ✅ Training and validation performance graphs
* ✅ Confusion matrix and classification report
* ✅ Real-time prediction using Streamlit UI
* ✅ Fully simulation-based (no hospital data required)

---

## 🏗️ System Architecture

```text
Medical Image → Preprocessing → Feature Extraction (MobileNetV2) → Classification → Prediction → UI Output
```

## 🛠️ Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- Streamlit

## 📁 Project Structure

AI-Powered-Medical-Image-Analysis/
│
├── data/                # Dataset (not included in repo)
├── models/              # Trained model
├── outputs/             # Graphs & results
├── images/              # Screenshots for README
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── predict.py
│   └── utils.py
│
├── train.py             # Model training
├── evaluate.py          # Model evaluation
├── app.py               # Streamlit UI
│
├── requirements.txt
├── .gitignore
└── README.md

## 📊 Dataset

This project uses the Chest X-Ray Images (Pneumonia) dataset from Kaggle.

🔗 Download Dataset:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia


## 📸 Output Screenshots
🖼️ Uploaded X-ray Image
![UI Upload](images/ui_upload.png)

🤖 Prediction Result

![UI Prediction](images/ui_prediction.png)

## 🎯 Results
- Successfully classifies chest X-ray images
- Achieves good accuracy using transfer learning
- Generates visual performance metrics
- Provides real-time predictions via UI

## 🚀 Future Improvements
- Add Grad-CAM visualization for explainability
- Deploy the application online (Streamlit Cloud)
- Support multiple diseases (COVID, Tuberculosis)
- Improve UI/UX design
- Integrate real-time hospital systems (simulation)

## 🎓 Learning Outcomes
- Deep learning for medical imaging
- Transfer learning using MobileNetV2
- Image preprocessing techniques
- Model evaluation and visualization
- Building UI for AI applications
- End-to-end AI project development

## ⚠️ Disclaimer

This project is for educational purposes only and is not a medical diagnosis tool.
Always consult a qualified medical professional for actual diagnosis.

👨‍💻 Author
- Faizan Sheikh

⭐ If you like this project, give it a star!
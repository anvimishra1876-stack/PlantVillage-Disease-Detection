# 🌿 PlantVillage Disease Detection using EfficientNet

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Preprocessing-orange.svg)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.30%25-brightgreen)

## 📌 Overview

This project is a deep learning-based plant disease classification system built using **EfficientNet** and **PyTorch**. It classifies images of plant leaves into different disease categories and predicts the most likely disease along with its confidence score.

The model is trained on the **PlantVillage dataset**, which contains thousands of labeled images across multiple crops and diseases. Such systems can assist farmers and agricultural researchers in identifying plant diseases early, enabling timely treatment and reducing crop losses.

---

## ✨ Features

- 🌱 Plant disease classification from leaf images
- ⚡ EfficientNet-based deep learning model
- 📊 Test Accuracy of **99.30%**
- 🎯 Predicts disease name with confidence score
- 📈 Model evaluation using confusion matrix and classification report
- 💻 Command-line inference support

---

## 🛠️ Tech Stack

- Python
- PyTorch
- TensorFlow (image preprocessing)
- EfficientNet
- NumPy
- Matplotlib

---

## 📂 Project Structure

```
PlantVillage-Disease-Detection/
│
├── models/
│   ├── best_model.pth
│   └── class_names.json
│
├── results/
│   ├── classification_report.txt
│   └── confusion_matrix.png
│
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## 📊 Model Performance

| Metric | Value |
|---------|-------|
| Test Accuracy | **99.30%** |
| Number of Classes | **38** |
| Framework | PyTorch |
| Model | EfficientNet |

The model achieved high precision and recall across nearly all disease categories, demonstrating strong generalization on the test dataset.

---

## 📈 Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/anvimishra1876-stack/PlantVillage-Disease-Detection.git
```

Move into the project directory

```bash
cd PlantVillage-Disease-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Training

```bash
python train.py
```

---

## 📊 Evaluation

```bash
python evaluate.py
```

---

## 🔍 Prediction

```bash
python predict.py
```

The prediction script accepts a leaf image as input and outputs:

- Predicted disease
- Confidence score

---

## 📚 Dataset

This project uses the **PlantVillage Dataset**, a publicly available benchmark dataset containing healthy and diseased plant leaf images across multiple crop species.

> The dataset is not included in this repository due to its size.

---

## 🔮 Future Improvements

- Develop a Streamlit-based web application
- Deploy the model on cloud platforms
- Add real-time camera-based disease detection
- Support additional crop species
- Optimize the model for mobile devices

---

## 👩‍💻 Author

**Anvi Mishra**

B.Tech Computer Science Engineering

I
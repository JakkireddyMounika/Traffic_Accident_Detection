# 🚦 Traffic Accident Detection System

## 📌 Project Overview

The Traffic Accident Detection System is an AI-powered application that detects road accidents from images and videos using the YOLO (You Only Look Once) deep learning model. The system provides real-time accident detection through an interactive Streamlit web application, helping improve road safety and enabling faster emergency response.

---

## ✨ Features

- Detects traffic accidents from uploaded images
- Detects accidents in uploaded videos
- Real-time object detection using YOLO
- User-friendly Streamlit interface
- Displays detection results with bounding boxes
- Fast and accurate accident identification

---

## 🛠️ Technologies Used

- Python
- Streamlit
- OpenCV
- YOLO (Ultralytics)
- Pandas
- NumPy

---

## 📂 Project Structure

```
Traffic_accident_detection/
│── app.py
│── dataset/
│   ├── train/
│   ├── test/
│   └── valid/
│── models/
│── runs/
│── requirements.txt (if available)
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Traffic_accident_detection.git
cd Traffic_accident_detection
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/Mac**

```bash
source venv/bin/activate
```

### 3. Install Required Packages

```bash
pip install -r requirements.txt
```

If no requirements file is available:

```bash
pip install streamlit ultralytics opencv-python pandas numpy
```

---

## ▶️ Run the Application

Start the Streamlit app using:

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

## 📊 Dataset

The project uses a dataset containing:

- Accident Images
- Non-Accident Images
- Training Dataset
- Validation Dataset
- Testing Dataset

---

## 🤖 Model

The project uses the **YOLO (You Only Look Once)** object detection model from **Ultralytics** for accident detection.

---

## 📈 Workflow

1. Upload an image or video.
2. The YOLO model processes the input.
3. Accident detection is performed.
4. Bounding boxes are drawn around detected accidents.
5. Detection results are displayed on the Streamlit dashboard.

---

## 🎯 Applications

- Smart Traffic Monitoring
- Road Safety Systems
- Emergency Response Support
- Intelligent Transportation Systems
- Smart City Surveillance

---

## 🚀 Future Enhancements

- Live CCTV camera integration
- Automatic emergency alert system
- GPS location tracking
- SMS/Email notifications
- Accident severity prediction
- Cloud deployment


## 📜 License

This project is developed for educational and research purposes.

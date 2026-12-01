# Real-Time Facial Emotion Detection

A Python project that uses a Convolutional Neural Network (CNN) built with Keras and TensorFlow to detect 7 human emotions in real-time from a webcam feed.



## 🚀 Features

* **Real-Time Classification:** Identifies emotions live from your webcam.
* **Face Detection:** Uses OpenCV's fast Haar Cascade classifier to find faces.
* **7 Emotion Classes:** Trained to recognize:
    * Angry
    * Disgust
    * Fear
    * Happy
    * Neutral
    * Sad
    * Surprise

---

## 🛠️ Technology Stack

* **Python 3.10+**
* **TensorFlow / Keras:** For building and running the CNN model.
* **OpenCV:** For video capture, face detection, and drawing on the screen.
* **NumPy:** For processing image arrays.

---

## 🏁 How to Run

Follow these steps to get the project running on your local machine.

**1. Clone the Repository**
```bash
git clone https://github.com/kotnitanish/Real-Time-Facial-Emotion-Detection.git
cd Real-Time-Facial-Emotion-Detection
```

**2. Create and Activate a Virtual Environment**
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**4. Run Real-Time Emotion Detection**
```bash
python main.py
```

> **Note:** `main.py` defaults to `cv2.VideoCapture(1)`. If you have a single built-in webcam and see `Error: Could not open webcam.`, change `1` to `0` in `main.py`. Press `q` in the video window to quit.


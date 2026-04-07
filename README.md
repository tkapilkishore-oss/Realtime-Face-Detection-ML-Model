# 🎯 Real-Time Face Detection & Age-Gender Prediction System

A real-time computer vision application that detects human faces using a webcam and predicts **age range** and **gender** using deep learning models (Caffe-based).

---

## 🚀 Overview

This project uses OpenCV’s DNN module along with pre-trained deep learning models to:

* Detect faces in real-time 🎥
* Predict **Gender (Male/Female)** 🚻
* Estimate **Age Range (e.g., 20–25, 30–35)** 🎂
* Display results live with bounding boxes 📦

---

## ✨ Key Features

* ⚡ Real-time face detection using webcam
* 🧠 Deep learning-based age & gender prediction
* 📦 Bounding box visualization with labels
* 🖥️ Lightweight and fast (runs on CPU)
* 🎯 Uses pre-trained Caffe models

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:**

  * OpenCV (cv2)
  * NumPy
* **Models:**

  * Caffe (.caffemodel)
  * Prototxt configuration files

---

## 📂 Project Structure

```id="struct2"
Realtime-Face-Detection-ML-Model/
│
├── main.py                      # Main execution file
├── main1.py                     # Alternate/testing script
├── emotion.py                   # Additional module (optional feature)
├── tts_test.py                  # Text-to-speech testing
│
├── opencv_face_detector.pbtxt
├── opencv_face_detector_uint8.pb
│
├── age_deploy.prototxt
├── age_net.caffemodel
│
├── gender_deploy.prototxt
├── gender_net.caffemodel
│
├── detection_matrix.txt
├── document.txt
│
├── .gitignore
└── README.md
```

## 🧠 How It Works

1. Webcam captures live video frames
2. OpenCV DNN detects faces using:

   * `opencv_face_detector_uint8.pb`
3. Each detected face is passed to:

   * Age model (`age_net.caffemodel`)
   * Gender model (`gender_net.caffemodel`)
4. Predictions are made:

   * Age (range-based)
   * Gender (Male/Female)
5. Results are drawn on screen in real-time

---

## ⚠️ Important Notes

* Age prediction is **approximate (range-based)**
* Works best with good lighting and clear faces
* Model files (`.caffemodel`, `.pb`) are required for execution

---

## 💡 Future Improvements

* Emotion detection integration
* Multi-face tracking with IDs
* Face recognition system
* GUI interface (desktop/web)
* Performance optimization (GPU support)

---

## 👨‍💻 Author

**Kapil Kishore**

* GitHub: https://github.com/tkapilkishore-oss

---

## ⭐ Support

If you like this project, consider giving it a ⭐ on GitHub!

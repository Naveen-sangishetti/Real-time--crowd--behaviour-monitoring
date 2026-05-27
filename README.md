# 🎥 Real-Time Crowd Behaviour & Social Distancing Monitoring

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)

A modern, web-based AI application that monitors crowd behavior and calculates social distancing violations in real-time using **YOLOv3** object detection and **Streamlit**.

This project provides an easy-to-use web interface where users can upload CCTV or drone footage, configure safe distance thresholds on the fly, and watch the AI process the video natively in the browser.

## ✨ Features
- **Real-Time Object Detection**: Powered by YOLOv3 architecture.
- **Dynamic Distance Calculation**: Uses Euclidean distance mapping between bounding box centroids.
- **Interactive UI (Streamlit)**: No terminals or popups—everything runs inside a sleek web interface.
- **Configurable Thresholds**: Easily adjust minimum confidence, Non-Maxima Suppression (NMS), and safe distance pixels via sidebar sliders.
- **Auto-Weight Download**: The YOLO weights file (237MB) is automatically downloaded upon first run, making the GitHub repository lightweight.

## 🚀 How to Run Locally

### Prerequisites
Make sure you have Python installed.

1. **Clone the repository** (or download as ZIP):
   ```bash
   git clone <your-github-repo-url>
   cd Real-time--crowd--behaviour-monitoring
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**:
   ```bash
   streamlit run app.py
   ```
   *The app will automatically open in your default web browser.*

## ☁️ Deployment (Free on Hugging Face Spaces)
This application is fully optimized to run on **Hugging Face Spaces**, which provides a generous free tier of 16GB RAM (perfect for heavy models like YOLO).

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and create a new Space.
2. Choose **Streamlit** as the SDK.
3. Upload all the files from this repository (or link it to your GitHub).
4. The space will build automatically and host your app for free!

## 🛠️ Technologies Used
- **Frontend/Backend**: Streamlit
- **Computer Vision**: OpenCV (`cv2`)
- **Deep Learning Model**: YOLOv3 (Darknet)
- **Math/Algorithms**: NumPy, SciPy (Euclidean Distance)

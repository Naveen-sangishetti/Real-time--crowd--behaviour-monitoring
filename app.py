import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from scipy.spatial import distance as dist
import imutils

# Import our custom modules
from mylib.detection import detect_people
from yolo_utils import download_weights

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Crowd Behaviour Monitoring",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 Real-Time Crowd Behaviour & Social Distancing Monitoring")
st.markdown("""
This application uses **YOLOv3** (You Only Look Once) to detect people in a video stream and calculates the distance between them to monitor social distancing violations.
""")

# --- Sidebar Configuration ---
st.sidebar.header("⚙️ Configuration")
min_conf = st.sidebar.slider("Minimum Confidence", 0.1, 1.0, 0.3, 0.05)
nms_thresh = st.sidebar.slider("NMS Threshold", 0.1, 1.0, 0.3, 0.05)
min_distance = st.sidebar.slider("Serious Violation Distance (px)", 10, 100, 50, 5)
max_distance = st.sidebar.slider("Abnormal Violation Distance (px)", 50, 150, 80, 5)
violation_threshold = st.sidebar.number_input("Alert Threshold Limit", value=15)

# --- Download Weights if Missing ---
download_weights()

# Load YOLO model
@st.cache_resource
def load_yolo():
    labelsPath = os.path.sep.join(["yolo", "coco.names"])
    LABELS = open(labelsPath).read().strip().split("\n")
    
    weightsPath = os.path.sep.join(["yolo", "yolov3.weights"])
    configPath = os.path.sep.join(["yolo", "yolov3.cfg"])
    
    net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)
    
    # Try OpenCV CPU backend for maximum compatibility on cloud
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    
    ln = net.getLayerNames()
    ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]
    
    return net, ln, LABELS

net, ln, LABELS = load_yolo()

# --- Video Upload ---
uploaded_file = st.file_uploader("Upload a Video File (.mp4, .avi)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    
    st.markdown("### 🔍 Live Processing Stream")
    FRAME_WINDOW = st.image([])
    
    # Open the video
    vs = cv2.VideoCapture(tfile.name)
    
    stop_button = st.button("Stop Processing")
    
    while vs.isOpened():
        if stop_button:
            break
            
        (grabbed, frame) = vs.read()
        if not grabbed:
            break
            
        frame = imutils.resize(frame, width=700)
        
        # Detect people
        results = detect_people(frame, net, ln, personIdx=LABELS.index("person"), 
                                min_conf=min_conf, nms_thresh=nms_thresh)
                                
        serious = set()
        abnormal = set()
        
        # Calculate distances
        if len(results) >= 2:
            centroids = np.array([r[2] for r in results])
            D = dist.cdist(centroids, centroids, metric="euclidean")
            
            for i in range(0, D.shape[0]):
                for j in range(i + 1, D.shape[1]):
                    if D[i, j] < min_distance:
                        serious.add(i)
                        serious.add(j)
                    if (D[i, j] < max_distance) and not serious:
                        abnormal.add(i)
                        abnormal.add(j)
                        
        # Draw bounding boxes and text
        for (i, (prob, bbox, centroid)) in enumerate(results):
            (startX, startY, endX, endY) = bbox
            (cX, cY) = centroid
            color = (0, 255, 0) # Green for safe
            
            if i in serious:
                color = (0, 0, 255) # Red for serious
            elif i in abnormal:
                color = (0, 255, 255) # Yellow for abnormal
                
            cv2.rectangle(frame, (int(startX), int(startY)), (int(endX), int(endY)), color, 2)
            cv2.circle(frame, (int(cX), int(cY)), 5, color, 2)
            
        # Draw informational text
        cv2.putText(frame, f"Safe distance: >{max_distance} px", (470, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 0, 0), 2)
        cv2.putText(frame, f"Threshold limit: {violation_threshold}", (470, frame.shape[0] - 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 0, 0), 2)
            
        cv2.putText(frame, f"Total serious violations: {len(serious)}", (10, frame.shape[0] - 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 255), 2)
        cv2.putText(frame, f"Total abnormal violations: {len(abnormal)}", (10, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 255, 255), 2)
            
        if len(serious) >= violation_threshold:
            cv2.putText(frame, "-ALERT: Violations over limit-", (10, frame.shape[0] - 80),
                cv2.FONT_HERSHEY_COMPLEX, 0.60, (0, 0, 255), 2)
                
        # Convert BGR (OpenCV) to RGB (Streamlit)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Display the frame in Streamlit
        FRAME_WINDOW.image(frame_rgb)
        
    vs.release()
    st.success("Processing Complete!")

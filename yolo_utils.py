import os
import requests
import streamlit as st

def download_weights(yolo_dir="yolo"):
    """
    Downloads YOLOv3 weights if they do not exist locally.
    This prevents the need to push large files to GitHub.
    """
    weights_path = os.path.join(yolo_dir, "yolov3.weights")
    url = "https://pjreddie.com/media/files/yolov3.weights"
    
    if not os.path.exists(weights_path):
        st.info("Downloading YOLOv3 weights (237MB). This will only happen once...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            
            progress_bar = st.progress(0)
            downloaded = 0
            
            with open(weights_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress_bar.progress(min(downloaded / total_size, 1.0))
                            
            st.success("Weights downloaded successfully!")
        except Exception as e:
            st.error(f"Failed to download weights: {e}")
            if os.path.exists(weights_path):
                os.remove(weights_path)

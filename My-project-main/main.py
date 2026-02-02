import streamlit as st
import cv2
import torch
import numpy as np
from models import load_models
from detection import FaceDetector
from temporal import TemporalAnalyzer
import utils
import config
import time
import pandas as pd

st.set_page_config(page_title="GuardianAI Deepfake Detector", layout="wide")

st.title("🛡️ GuardianAI | Advanced Deepfake Fraud Detector")
st.sidebar.title("Configuration")

device_status = utils.check_gpu()
st.sidebar.info(device_status)

# Init Models
@st.cache_resource
def init_pipeline():
    device = config.DEVICE
    model = load_models(device)
    detector = FaceDetector(device)
    analyzer = TemporalAnalyzer()
    return model, detector, analyzer

model, detector, analyzer = init_pipeline()

# UI Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Live Feed")
    placeholder = st.empty()

with col2:
    st.header("Metrics & Intelligence")
    verdict_placeholder = st.empty()
    confidence_chart = st.empty()
    liveness_status = st.empty()

# History for chart
history = []

# Main Loop
run = st.checkbox("Start Monitoring", value=False)
cap = None

if run:
    cap = cv2.VideoCapture(config.WEBCAM_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access camera.")
            break
            
        # 1. Detection
        faces, bboxes = detector.extract_faces(frame)
        
        current_prob = 0.0
        if faces:
            # For simplicity, check the first face detected
            face_tensor = faces[0]
            with torch.no_grad():
                current_prob = model(face_tensor).item()
        
        # 2. Temporal Analysis
        smoothed_prob, blinked = analyzer.process(frame, current_prob)
        
        # 3. Decision
        verdict = "FAKE" if smoothed_prob > config.THRESHOLD else "REAL"
        confidence = smoothed_prob if verdict == "FAKE" else (1 - smoothed_prob)
        
        # 4. Visualization
        frame_display = detector.draw_results(frame, bboxes, [smoothed_prob] * len(bboxes))
        placeholder.image(frame_display, channels="BGR", use_container_width=True)
        
        # 5. UI Updates
        color = "red" if verdict == "FAKE" else "green"
        verdict_placeholder.markdown(f"<h1 style='color: {color}; text-align: center;'>{verdict}</h1>", unsafe_allow_html=True)
        verdict_placeholder.markdown(f"<p style='text-align: center;'>Confidence: {confidence*100:.2f}%</p>", unsafe_allow_html=True)
        
        liveness_icon = "✅" if blinked else "⏳"
        liveness_status.write(f"Liveness Check (Blink): {liveness_icon}")
        
        # 6. Alerts & Logs
        if verdict == "FAKE" and confidence > 0.8:
            utils.play_alert()
            utils.log_detection(verdict, smoothed_prob)
            
        # Update Chart
        history.append(smoothed_prob)
        if len(history) > 100: history.pop(0)
        confidence_chart.line_chart(pd.DataFrame(history, columns=["Fake Probability"]))
        
        time.sleep(0.03) # Limit FPS slightly for UI responsiveness
        
        if not run:
            break

    if cap:
        cap.release()
else:
    st.info("Check 'Start Monitoring' to begin.")

import streamlit as st
import cv2
import numpy as np
import os
import time
from tensorflow.keras.models import load_model

# ==============================================================================
# 1. PAGE & PATH CONFIGURATION
# ==============================================================================
st.set_page_config(page_title="Neural Vision Dashboard", layout="wide")

# Exact paths from your original script
BASE_DIR = 'D:/college/sem4/project/face_mask_detection/'
MODEL_PATH = os.path.join(BASE_DIR, 'my_mask_detector_v2_2.h5')
HAAR_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
SAVE_PATH = os.path.join(BASE_DIR, 'session_captures')

# Ensure capture directories exist
for d in ['correct/mask', 'correct/no_mask', 'incorrect/mask', 'incorrect/no_mask']:
    os.makedirs(os.path.join(SAVE_PATH, d), exist_ok=True)

# Fixed Threshold from original script
THRESHOLD = 0.65 

# ==============================================================================
# 2. LOAD AI COMPONENTS
# ==============================================================================
@st.cache_resource
def load_ai():
    model = load_model(MODEL_PATH)
    haar = cv2.CascadeClassifier(HAAR_PATH)
    return model, haar

model, haar = load_ai()

# ==============================================================================
# 3. SESSION STATE (For Charts and Counters)
# ==============================================================================
if 'total' not in st.session_state:
    st.session_state.total = 0
    st.session_state.masks = 0
    st.session_state.no_masks = 0
    st.session_state.conf_history = []
    st.session_state.lat_history = []

# ==============================================================================
# 4. UI LAYOUT
# ==============================================================================
st.title(" Neural Visionaries: Face Mask Detection using tranfer learning VG16 + modified head layer + HaarCascade ")

# Row 1: Real-time Counter Cards
c1, c2, c3, c4 = st.columns(4)
total_metric = c1.empty()
mask_metric = c2.empty()
no_mask_metric = c3.empty()
compliance_metric = c4.empty()

# Row 2: Prediction Metric Cards (Status, Confidence, Latency)
st.markdown("---")
m1, m2, m3 = st.columns(3)
status_card = m1.empty()
conf_card = m2.empty()
lat_card = m3.empty()

# Main Body: Video Feed and Charts
col_feed, col_charts = st.columns([2, 1])

with col_feed:
    video_feed = st.empty()
    f1, f2 = st.columns(2)
    save_correct = f1.button("✅ Mark Correct")
    save_wrong = f2.button("❌ Mark Incorrect")

with col_charts:
    st.subheader("Confidence Trend (Last 30)")
    conf_chart = st.empty()
    st.subheader("Inference Latency Dist.")
    lat_hist = st.empty()

# Sidebar
st.sidebar.header("System Settings")
run_webcam = st.sidebar.checkbox("Start Webcam", value=False)
st.sidebar.info(f"Fixed Threshold: {THRESHOLD}")
st.sidebar.write(f"**Model:** {os.path.basename(MODEL_PATH)}")

# ==============================================================================
# 5. INFERENCE LOOP 
# ==============================================================================
if run_webcam:
    cap = cv2.VideoCapture(0)
    
    while run_webcam:
        ret, frame = cap.read()
        if not ret: break

        # Face Detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            start_inf = time.time()
            
            # --- Preprocessing (Matches Original) ---
            face_roi = frame[y:y+h, x:x+w]
            img = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB) 
            img = cv2.resize(img, (224, 224))
            img = np.expand_dims(img / 255.0, axis=0)
            
            # --- Prediction (Matches Original) ---
            pred = model.predict(img, verbose=0)[0][0]
            lat = (time.time() - start_inf) * 1000
            
            # Labeling Logic (ID 0 if < THRESHOLD)
            label_id = 0 if pred < THRESHOLD else 1
            
            if label_id == 0:
                label_text = "MASK ON"
                color = (0, 255, 0)
                display_conf = (1 - pred) * 100
                st.session_state.masks += 1
            else:
                label_text = "NO MASK"
                color = (0, 0, 255)
                display_conf = pred * 100
                st.session_state.no_masks += 1
            
            st.session_state.total += 1
            
            # Update Session Data for Charts
            st.session_state.conf_history.append(display_conf)
            st.session_state.lat_history.append(lat)
            if len(st.session_state.conf_history) > 30: st.session_state.conf_history.pop(0)
            if len(st.session_state.lat_history) > 100: st.session_state.lat_history.pop(0)

            # --- Update Top Counter Cards ---
            total_metric.metric("Total Scanned", st.session_state.total)
            mask_metric.metric("With Mask", st.session_state.masks)
            no_mask_metric.metric("No Mask", st.session_state.no_masks)
            
            comp = (st.session_state.masks / st.session_state.total) * 100 if st.session_state.total > 0 else 0
            compliance_metric.metric("Compliance %", f"{comp:.1f}%")

            # --- Update Metric Cards ---
            status_card.markdown(f"### {'✅ SAFE' if label_id == 0 else '⚠️ WARNING'}")
            conf_card.metric("Confidence", f"{display_conf:.1f}%")
            lat_card.metric("AI Latency", f"{lat:.1f}ms")

            # --- Update Visual Charts ---
            conf_chart.line_chart(st.session_state.conf_history)
            lat_hist.bar_chart(np.histogram(st.session_state.lat_history, bins=10)[0])

            # Draw UI on Frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
            cv2.putText(frame, label_text, (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Feedback System
            if save_correct or save_wrong:
                status = "correct" if save_correct else "incorrect"
                cls = "mask" if label_id == 0 else "no_mask"
                fname = os.path.join(SAVE_PATH, status, cls, f"{int(time.time())}.jpg")
                cv2.imwrite(fname, face_roi)
                st.toast(f"Frame saved to {status} folder!", icon="💾")

            break # Process 1 face for speed (Matches Original)

        # Update Video Feed
        video_feed.image(frame, channels="BGR", use_container_width=True)

    cap.release()
else:
    st.info("System Standby. Activate 'Start Webcam' to begin monitoring.")
    
    
#"D:/vscode/python/New folder (2)/Scripts/streamlit.exe" run "d:/college/sem4/project/face_mask_detection-github/new_inference_code.py"
import streamlit as st
import cv2
import time
import os
import math
import tempfile
import pandas as pd
import random
from datetime import datetime
from ultralytics import YOLO

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Traffic Accident Detection System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM STYLING ----------------
st.markdown("""
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        color: #d11a2a;
        margin-bottom: 0.2rem;
    }
    .sub-text {
        font-size: 16px;
        color: #555;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🚦 Traffic Accident Detection")
st.sidebar.markdown("""
### About the Project
This application detects **traffic accidents** from CCTV footage using a  
**custom-trained YOLOv8 classification model** and identifies the most likely involved vehicle.

### Key Features
- Video-based accident classification
- Vehicle identification
- SOS alert generation
- Detection confidence monitoring
- Professional dashboard view
- Detailed emergency service information
- Help centre response dashboard
- Service accepted / rejected status display
- ETA dashboard
- Accident location map

### Application Areas
- Smart cities
- Highway monitoring
- Emergency response support
- Traffic surveillance systems
""")

# ---------------- CAMERA / SERVICE DATA ----------------
CAMERA_LOCATIONS = {
    "CAM_01": {
        "area": "NH-44 Bypass, Hyderabad",
        "police": "Kukatpally Police Station",
        "hospital": "Gandhi Hospital"
    }
}

SERVICE_CONTACTS = {
    "CAM_01": {
        "area": "NH-44 Bypass, Hyderabad",
        "police_station": "Kukatpally Police Station",
        "police_contact": "+91-100 / +91-40-2785-2222",
        "hospital": "Gandhi Hospital",
        "hospital_contact": "+91-108 / +91-40-2750-5555",
        "fire_service": "Hyderabad Fire Control Room",
        "fire_contact": "+91-101",
        "traffic_control": "Hyderabad Traffic Control Room",
        "traffic_contact": "+91-40-2785-2444",
        "latitude": 17.4948,
        "longitude": 78.3996
    }
}

CAMERA_ID = "CAM_01"

# ---------------- SESSION STATE INITIALIZATION ----------------
if "service_status" not in st.session_state:
    st.session_state.service_status = {
        "Police": "Pending",
        "Hospital": "Pending",
        "Fire Service": "Pending",
        "Traffic Control": "Pending"
    }

if "service_messages" not in st.session_state:
    st.session_state.service_messages = []

if "incident_triggered" not in st.session_state:
    st.session_state.incident_triggered = False

if "eta_data" not in st.session_state:
    st.session_state.eta_data = None

if "last_incident_data" not in st.session_state:
    st.session_state.last_incident_data = None

# ---------------- UTILITY FUNCTIONS ----------------
def generate_sos(vehicle, confidence):
    loc = CAMERA_LOCATIONS[CAMERA_ID]
    time_now = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    return f"""
🚨 EMERGENCY ALERT 🚨

Traffic accident detected via CCTV surveillance.

📍 Location: {loc['area']}
🎥 Camera ID: {CAMERA_ID}
🚗 Vehicle Involved: {vehicle}
🕒 Time: {time_now}
📊 Detection Confidence: {confidence:.2f}

🚓 Nearest Police Station:
{loc['police']}

🏥 Nearest Hospital:
{loc['hospital']}

Immediate police and medical assistance required.
"""

def generate_incident_id():
    return f"INC-{datetime.now().strftime('%Y%m%d%H%M%S')}"

def get_priority_level(confidence):
    if confidence >= 0.90:
        return "HIGH"
    elif confidence >= 0.75:
        return "MEDIUM"
    return "LOW"

def get_recommended_action(vehicle_type):
    if vehicle_type.lower() in ["bus", "truck"]:
        return "Heavy vehicle involvement suspected. Dispatch police, ambulance, and traffic control immediately."
    elif vehicle_type.lower() in ["car", "motorcycle"]:
        return "Road accident suspected. Dispatch ambulance and notify police for scene control."
    return "Accident suspected. Verify CCTV feed and dispatch nearest emergency units."

@st.cache_resource
def load_models():
    accident_model_path = os.path.join("runs", "classify", "train", "weights", "best.pt")
    accident_model = YOLO(accident_model_path)
    vehicle_model = YOLO("yolov8n.pt")
    return accident_model, vehicle_model

def get_vehicle_name(class_id, model_names):
    name = model_names.get(class_id, "Unknown")
    allowed = ["car", "motorcycle", "bus", "truck"]
    if name in allowed:
        return name
    return "Unknown"

def reset_service_status():
    st.session_state.service_status = {
        "Police": "Pending",
        "Hospital": "Pending",
        "Fire Service": "Pending",
        "Traffic Control": "Pending"
    }
    st.session_state.service_messages = []
    st.session_state.incident_triggered = False
    st.session_state.eta_data = None
    st.session_state.last_incident_data = None

def update_service_status(service_name, status):
    st.session_state.service_status[service_name] = status
    st.session_state.service_messages.append((service_name, status))

def generate_eta():
    return {
        "Police": f"{random.randint(4, 8)} mins",
        "Ambulance": f"{random.randint(5, 10)} mins",
        "Fire Service": f"{random.randint(8, 15)} mins",
        "Traffic Control": f"{random.randint(3, 7)} mins"
    }

# ---------------- DASHBOARDS ----------------
def show_service_response_dashboard():
    st.markdown("## 🛟 Emergency Service Response Dashboard")

    s1, s2, s3, s4 = st.columns(4)

    police_status = st.session_state.service_status["Police"]
    hospital_status = st.session_state.service_status["Hospital"]
    fire_status = st.session_state.service_status["Fire Service"]
    traffic_status = st.session_state.service_status["Traffic Control"]

    s1.metric("Police", police_status)
    s2.metric("Hospital", hospital_status)
    s3.metric("Fire Service", fire_status)
    s4.metric("Traffic Control", traffic_status)

    st.markdown("### Service Acceptance Controls")

    c1, c2 = st.columns(2)

    with c1:
        if st.button("✅ Police Accepted", key="police_accept"):
            update_service_status("Police", "Accepted")
        if st.button("✅ Hospital Accepted", key="hospital_accept"):
            update_service_status("Hospital", "Accepted")
        if st.button("✅ Fire Service Accepted", key="fire_accept"):
            update_service_status("Fire Service", "Accepted")
        if st.button("✅ Traffic Control Accepted", key="traffic_accept"):
            update_service_status("Traffic Control", "Accepted")

    with c2:
        if st.button("❌ Police Rejected", key="police_reject"):
            update_service_status("Police", "Rejected")
        if st.button("❌ Hospital Rejected", key="hospital_reject"):
            update_service_status("Hospital", "Rejected")
        if st.button("❌ Fire Service Rejected", key="fire_reject"):
            update_service_status("Fire Service", "Rejected")
        if st.button("❌ Traffic Control Rejected", key="traffic_reject"):
            update_service_status("Traffic Control", "Rejected")

    st.markdown("### 📋 Current Response Summary")
    response_data = pd.DataFrame({
        "Service": ["Police", "Hospital", "Fire Service", "Traffic Control"],
        "Status": [
            st.session_state.service_status["Police"],
            st.session_state.service_status["Hospital"],
            st.session_state.service_status["Fire Service"],
            st.session_state.service_status["Traffic Control"]
        ]
    })
    st.table(response_data)

    st.markdown("### 🔔 Service Updates")
    if st.session_state.service_messages:
        for service, status in st.session_state.service_messages:
            if status == "Accepted":
                st.success(f"✅ {service} Service Accepted")
            elif status == "Rejected":
                st.error(f"❌ {service} Service Rejected")
    else:
        st.info("No service response updates yet.")

def show_sos_service_details(camera_id, vehicle_type, confidence):
    service = SERVICE_CONTACTS.get(camera_id, {})
    incident_id = generate_incident_id()
    priority = get_priority_level(confidence)
    action_note = get_recommended_action(vehicle_type)
    detection_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    st.session_state.last_incident_data = {
        "incident_id": incident_id,
        "camera_id": camera_id,
        "vehicle_type": vehicle_type,
        "confidence": confidence,
        "detection_time": detection_time
    }

    st.markdown("## 🚨 SOS Service Information Dashboard")

    c1, c2, c3 = st.columns(3)
    c1.metric("Incident ID", incident_id)
    c2.metric("Priority Level", priority)
    c3.metric("Vehicle Involved", vehicle_type)

    st.markdown("### 📍 Incident Information")
    st.info(f"""
**Location:** {service.get('area', 'Unknown Location')}  
**Camera ID:** {camera_id}  
**Detection Time:** {detection_time}  
**Detection Confidence:** {confidence:.2f}
""")

    st.markdown("### 🚓 Police Service")
    st.success(f"""
**Nearest Police Station:** {service.get('police_station', 'Not Available')}  
**Contact:** {service.get('police_contact', 'Not Available')}  
**Role:** Crowd control, accident verification, traffic regulation, support for emergency handling
""")

    st.markdown("### 🏥 Medical Service")
    st.error(f"""
**Nearest Hospital:** {service.get('hospital', 'Not Available')}  
**Contact:** {service.get('hospital_contact', 'Not Available')}  
**Role:** Ambulance dispatch, trauma response, emergency medical care
""")

    st.markdown("### 🚒 Fire & Rescue Service")
    st.warning(f"""
**Fire Service:** {service.get('fire_service', 'Not Available')}  
**Contact:** {service.get('fire_contact', 'Not Available')}  
**Role:** Rescue assistance in severe collisions, fire-risk handling, passenger extraction support
""")

    st.markdown("### 🚦 Traffic Control Service")
    st.info(f"""
**Traffic Control Room:** {service.get('traffic_control', 'Not Available')}  
**Contact:** {service.get('traffic_contact', 'Not Available')}  
**Role:** Rerouting vehicles, reducing congestion, clearing path for emergency units
""")

    st.markdown("### 📋 Recommended Emergency Action")
    st.write(action_note)

    st.markdown("### 📝 Service Workflow Status")
    workflow_data = pd.DataFrame({
        "Step": [
            "Accident Detected",
            "Vehicle Identified",
            "Location Verified",
            "Police Alert Prepared",
            "Medical Alert Prepared",
            "Traffic Control Notified"
        ],
        "Status": [
            "✅ Completed",
            "✅ Completed",
            "✅ Completed",
            "✅ Ready",
            "✅ Ready",
            "✅ Ready"
        ]
    })
    st.table(workflow_data)

    sos_report = f"""
================ SOS INCIDENT REPORT ================

Incident ID       : {incident_id}
Location          : {service.get('area', 'Unknown')}
Camera ID         : {camera_id}
Detection Time    : {detection_time}
Vehicle Involved  : {vehicle_type}
Confidence Score  : {confidence:.2f}
Priority Level    : {priority}

Police Station    : {service.get('police_station', 'Not Available')}
Police Contact    : {service.get('police_contact', 'Not Available')}

Hospital          : {service.get('hospital', 'Not Available')}
Hospital Contact  : {service.get('hospital_contact', 'Not Available')}

Fire Service      : {service.get('fire_service', 'Not Available')}
Fire Contact      : {service.get('fire_contact', 'Not Available')}

Traffic Control   : {service.get('traffic_control', 'Not Available')}
Traffic Contact   : {service.get('traffic_contact', 'Not Available')}

Recommended Action:
{action_note}

====================================================
"""

    st.download_button(
        "📥 Download Detailed SOS Report",
        sos_report,
        file_name=f"{incident_id}_SOS_Report.txt",
        use_container_width=True,
        key="download_detailed_sos"
    )

def show_eta_dashboard():
    st.markdown("## ⏱️ Emergency Service ETA Dashboard")

    if st.session_state.eta_data is None:
        st.session_state.eta_data = generate_eta()

    eta_data = st.session_state.eta_data

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("🚓 Police ETA", eta_data["Police"])
    e2.metric("🚑 Ambulance ETA", eta_data["Ambulance"])
    e3.metric("🚒 Fire Service ETA", eta_data["Fire Service"])
    e4.metric("🚦 Traffic Control ETA", eta_data["Traffic Control"])

    st.markdown("### 📋 ETA Summary")
    eta_table = pd.DataFrame({
        "Service": ["Police", "Ambulance", "Fire Service", "Traffic Control"],
        "Estimated Arrival Time": [
            eta_data["Police"],
            eta_data["Ambulance"],
            eta_data["Fire Service"],
            eta_data["Traffic Control"]
        ]
    })
    st.table(eta_table)

def show_incident_map(camera_id):
    service = SERVICE_CONTACTS.get(camera_id, {})

    latitude = service.get("latitude", 17.3850)
    longitude = service.get("longitude", 78.4867)

    st.markdown("## 🗺️ Accident Location Map")
    st.info(f"📍 Incident Location: {service.get('area', 'Unknown Location')}")

    map_data = pd.DataFrame({
        "lat": [latitude],
        "lon": [longitude]
    })

    st.map(map_data, zoom=14)

    st.markdown("### 📌 Location Details")
    st.write(f"**Camera ID:** {camera_id}")
    st.write(f"**Latitude:** {latitude}")
    st.write(f"**Longitude:** {longitude}")

# ---------------- LOAD MODELS ----------------
try:
    ACCIDENT_MODEL, VEHICLE_MODEL = load_models()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ---------------- MAIN TITLE ----------------
st.markdown('<div class="main-title">🚨 Traffic Accident Detection System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Upload a CCTV traffic video to detect accidents, identify the vehicle involved, and generate SOS alerts.</div>',
    unsafe_allow_html=True
)

# ---------------- SETTINGS ----------------
st.sidebar.subheader("⚙ Detection Settings")
accident_threshold = st.sidebar.slider(
    "Accident Confidence Threshold",
    min_value=0.50,
    max_value=0.99,
    value=0.75,
    step=0.01
)

frame_skip = st.sidebar.slider(
    "Process Every Nth Frame",
    min_value=1,
    max_value=5,
    value=2,
    step=1
)

confirm_frames = st.sidebar.slider(
    "Consecutive Accident Frames Required",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

# ---------------- FILE UPLOAD ----------------
video_file = st.file_uploader(
    "📂 Upload CCTV / Traffic Video",
    type=["mp4", "avi", "mov", "mkv"]
)

col1, col2 = st.columns([1, 1])
with col1:
    start_btn = st.button("▶ Start Detection", use_container_width=True)
with col2:
    clear_btn = st.button("🔄 Reset Service Status", use_container_width=True)

if clear_btn:
    reset_service_status()
    st.success("Service status reset successfully.")

# ---------------- PLACEHOLDERS ----------------
video_placeholder = st.empty()
alert_placeholder = st.empty()

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_1 = metric_col1.empty()
metric_2 = metric_col2.empty()
metric_3 = metric_col3.empty()
metric_4 = metric_col4.empty()

status_placeholder = st.empty()

# ---------------- MAIN LOGIC ----------------
if start_btn and video_file:
    try:
        reset_service_status()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            temp_video.write(video_file.read())
            temp_video_path = temp_video.name

        cap = cv2.VideoCapture(temp_video_path)

        if not cap.isOpened():
            st.error("Unable to open the uploaded video.")
            st.stop()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 25

        progress_bar = st.progress(0)
        sos_sent = False
        frame_count = 0
        processed_frames = 0
        accident_counter = 0
        accident_frames = 0
        last_vehicle = "Unknown"
        max_confidence = 0.0
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            if frame_count % frame_skip != 0:
                continue

            processed_frames += 1

            # -------- ACCIDENT CLASSIFICATION --------
            result = ACCIDENT_MODEL(frame, verbose=False)[0]
            probs = result.probs

            label = "Normal Traffic"
            confidence = 0.0

            if probs is not None:
                predicted_label = result.names[probs.top1]
                predicted_conf = float(probs.top1conf)

                if predicted_label.lower() == "accident" and predicted_conf >= accident_threshold:
                    label = "Accident"
                    confidence = predicted_conf
                else:
                    label = "Normal Traffic"
                    confidence = predicted_conf

            vehicle_type = "Unknown"

            # -------- VEHICLE DETECTION --------
            if label.lower() == "accident":
                accident_counter += 1
                accident_frames += 1
                max_confidence = max(max_confidence, confidence)

                detections = VEHICLE_MODEL(frame, verbose=False)[0].boxes

                if detections is not None and len(detections) > 0:
                    h, w, _ = frame.shape
                    frame_center = (w // 2, h // 2)

                    min_dist = float("inf")
                    chosen_box = None

                    for box in detections:
                        cls_id = int(box.cls[0])
                        detected_name = get_vehicle_name(cls_id, VEHICLE_MODEL.names)

                        if detected_name == "Unknown":
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        dist = math.hypot(cx - frame_center[0], cy - frame_center[1])

                        if dist < min_dist:
                            min_dist = dist
                            chosen_box = box
                            vehicle_type = detected_name

                    if chosen_box is not None:
                        x1, y1, x2, y2 = map(int, chosen_box.xyxy[0])

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(
                            frame,
                            f"{vehicle_type.upper()} (INVOLVED)",
                            (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2
                        )

                last_vehicle = vehicle_type
            else:
                accident_counter = 0

            # -------- TOP STATUS LABEL --------
            label_color = (0, 0, 255) if label.lower() == "accident" else (0, 180, 0)
            cv2.putText(
                frame,
                f"{label} | Confidence: {confidence:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                label_color,
                2
            )

            # -------- CAMERA INFO --------
            cv2.putText(
                frame,
                f"Camera: {CAMERA_ID}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # -------- SHOW FRAME --------
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            # -------- METRICS --------
            elapsed = time.time() - start_time
            runtime_fps = processed_frames / elapsed if elapsed > 0 else 0

            metric_1.metric("Processed Frames", processed_frames)
            metric_2.metric("Detected Accident Frames", accident_frames)
            metric_3.metric("Max Accident Confidence", f"{max_confidence:.2f}")
            metric_4.metric("Processing FPS", f"{runtime_fps:.2f}")

            status_placeholder.info(
                f"Current Status: **{label}** | Vehicle: **{last_vehicle}** | Camera: **{CAMERA_ID}**"
            )

            # -------- SOS ALERT --------
            if accident_counter >= confirm_frames and not sos_sent:
                sos_msg = generate_sos(last_vehicle, confidence)
                alert_placeholder.error(sos_msg)

                st.download_button(
                    "📥 Download SOS Alert",
                    sos_msg,
                    file_name="SOS_Alert.txt",
                    use_container_width=True,
                    key="download_sos_alert"
                )

                show_sos_service_details(CAMERA_ID, last_vehicle, confidence)
                show_eta_dashboard()
                show_incident_map(CAMERA_ID)

                st.session_state.incident_triggered = True
                sos_sent = True

            # -------- PROGRESS --------
            if total_frames > 0:
                progress = min(frame_count / total_frames, 1.0)
                progress_bar.progress(progress)

            time.sleep(1 / fps)

        cap.release()

        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)

        st.success("✅ Video processing completed successfully.")

        if not sos_sent:
            st.info("No confirmed accident detected in this video based on the selected threshold.")

    except Exception as e:
        st.error(f"An error occurred while processing the video: {e}")

elif start_btn and not video_file:
    st.warning("Please upload a video first.")

else:
    st.info("👆 Upload a video and click **Start Detection**.")

# ---------------- SHOW DASHBOARDS AFTER INCIDENT ----------------
if st.session_state.incident_triggered:
    show_service_response_dashboard()
    show_eta_dashboard()
    show_incident_map(CAMERA_ID)
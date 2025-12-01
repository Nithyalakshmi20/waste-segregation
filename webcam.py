import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from flask import Flask, render_template, Response, jsonify
from gtts import gTTS
from playsound import playsound
import os
import threading
import time

# --- Configuration ---
MODEL_FILE = 'waste_segregation_model.h5'
LABELS = [ 'metal','organic','paper', 'plastic'] # Must match training labels
IMG_WIDTH, IMG_HEIGHT = 150, 150
FILL_THRESHOLD = 20  # Max simulated items before 100% full
ALERT_PERCENT = 90  # Percentage to trigger the voice/pop-up alert

# --- Global State ---
BIN_LEVELS = {label: 0 for label in LABELS}
ALERT_FLAGS = {label: False for label in LABELS} # To prevent repetitive alerts
app = Flask(__name__)
camera = cv2.VideoCapture(0)

# Check if model exists
if not os.path.exists(MODEL_FILE):
    print(f"ERROR: Model file '{MODEL_FILE}' not found. Please run train_model.py first.")
    exit()

# Load the trained model
model = load_model(MODEL_FILE)

def trigger_voice_alert(bin_name):
    """Generates and plays a voice alert in a separate thread."""
    global ALERT_FLAGS
    if ALERT_FLAGS[bin_name]:
        return # Alert already triggered
    
    ALERT_FLAGS[bin_name] = True
    print(f"VOICE ALERT: {bin_name} Bin is full!")
    
    try:
        tts = gTTS(text=f"{bin_name} dustbin has reached {ALERT_PERCENT} percent capacity. Please empty the bin.", lang='en')
        filename = f"alert_{bin_name}.mp3"
        tts.save(filename)
        playsound(filename)
        os.remove(filename) # Clean up the file after playing
    except Exception as e:
        print(f"Error playing sound: {e}. Check if 'playsound' dependencies are met.")
    
    # Optionally reset alert flag after a delay if needed for repeated alerts
    # ALERT_FLAGS[bin_name] = False 

def generate_frames():
    """Captures webcam frames, runs prediction, and overlays results."""
    global BIN_LEVELS

    while True:
        success, frame = camera.read()
        if not success:
            print("Failed to read frame from camera.")
            break

        # --- 1. PRE-PROCESS AND PREDICT ---
        # Get a smaller region of interest (ROI) for the user to place the item
        h, w, _ = frame.shape
        roi_w, roi_h = 300, 300
        x1, y1 = (w - roi_w) // 2, (h - roi_h) // 2
        x2, y2 = x1 + roi_w, y1 + roi_h
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        # Extract ROI for prediction
        roi_frame = frame[y1:y2, x1:x2]
        
        if roi_frame.size > 0:
            # Prepare image for CNN
            img = cv2.resize(roi_frame, (IMG_WIDTH, IMG_HEIGHT))
            img = img / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Predict
            predictions = model.predict(img)
            predicted_class_index = np.argmax(predictions)
            predicted_label = LABELS[predicted_class_index]
            confidence = np.max(predictions) * 100
        else:
            predicted_label = "No Object"
            confidence = 0

        # --- 2. DISPLAY AND UPDATE LEVELS ---
        if confidence > 70: # High confidence required to update bin
            # Display classification result
            text = f"Class: {predicted_label} | Conf: {confidence:.2f}%"
            cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Increment the bin level (Simulated input)
            # In a real system, you'd increment after the object is physically placed in the bin.
            if BIN_LEVELS[predicted_label] < FILL_THRESHOLD:
                 BIN_LEVELS[predicted_label] += 0.05 # Increment slowly to show continuous change

        else:
            text = "SHOW OBJECT IN BLUE BOX"
            cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
        # --- 3. CHECK FOR ALERTS ---
        for bin_name in LABELS:
            current_level = (BIN_LEVELS[bin_name] / FILL_THRESHOLD) * 100
            if current_level >= ALERT_PERCENT and not ALERT_FLAGS[bin_name]:
                # Run voice alert in a separate thread so it doesn't block the video stream
                threading.Thread(target=trigger_voice_alert, args=(bin_name,)).start()

        # Convert the frame to JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # Yield frame for Flask
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    """Renders the main HTML page."""
    # Pass initial levels to the HTML template
    return render_template('index.html', labels=LABELS,ALERT_PERCENT=ALERT_PERCENT)

@app.route('/video_feed')
def video_feed():
    """Streams the webcam frames."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_levels')
def get_levels():
    """API endpoint to fetch current bin levels and alert status."""
    levels = {}
    for bin_name in LABELS:
        current_level = int(min((BIN_LEVELS[bin_name] / FILL_THRESHOLD) * 100, 100))
        levels[bin_name] = {
            'percent': current_level,
            'alert': ALERT_FLAGS[bin_name]
        }
    return jsonify(levels)

if __name__ == '__main__':
    # Ensure camera is working
    if not camera.isOpened():
        print("Error: Could not open video stream. Check camera ID or connection.")
        exit()
        
    # Set the FLASK run environment to be thread-safe
    app.run(debug=True, threaded=True)
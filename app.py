import base64
import numpy as np
import cv2
import time
from flask import Flask, request, jsonify, render_template
from collections import deque, Counter

# ⚠️ IMPORTANT: Import your emotion detection logic
from emotion_model import EmotionDetector 

# --- Global State Variables ---
app = Flask(__name__)
detector = None

# Session Tracking Variables
emotion_history = {} 
session_start_time = None

# --- TEMPORAL SMOOTHING CONFIGURATION ---
SMOOTHING_WINDOW_SIZE = 5 
emotion_window = deque(maxlen=SMOOTHING_WINDOW_SIZE) 
current_stable_emotion = "Neutral" 
REQUIRED_VOTE_PERCENTAGE = 0.6 # Requires at least 60% of the last 5 frames to agree

# Mapping for raw model output to display text + emoji
EMOJI_MAP = {
    'Happy': 'Happy 😊', 'Sad': 'Sad 😢', 'Angry': 'Angry 😡', 
    'Surprise': 'Surprise 😲', 'Neutral': 'Neutral 😐', 
    'Fear': 'Fear 😨', 'Disgust': 'Disgust 🤢'
}

# --- Initialization ---
try:
    detector = EmotionDetector()
    print("EmotionDetector model loaded successfully.")
except Exception as e:
    print(f"Error loading EmotionDetector: {e}")

# --- Utility Functions ---

def reset_session_data():
    """Resets all session data, including history and smoothing window."""
    global emotion_history, session_start_time, emotion_window, current_stable_emotion
    
    emotion_history = {emotion_raw: 0 for emotion_raw in EMOJI_MAP.keys()}
    session_start_time = time.time()
    
    emotion_window.clear()
    current_stable_emotion = "Neutral" 
    
    print("Session data has been reset.")

def calculate_session_summary():
    """Calculates the percentage of time spent on each emotion for the session summary."""
    total_frames = sum(emotion_history.values())
    summary = {}
    
    if total_frames == 0:
        return {}

    for emotion_raw, count in emotion_history.items():
        if count > 0:
            percentage = (count / total_frames) * 100
            display_name = EMOJI_MAP.get(emotion_raw, emotion_raw)
            summary[display_name] = round(percentage, 2)
        
    sorted_summary = dict(sorted(summary.items(), key=lambda item: item[1], reverse=True))
    return sorted_summary

def get_stable_emotion(new_emotion):
    """Implements temporal smoothing."""
    global emotion_window, current_stable_emotion
    
    emotion_window.append(new_emotion)
    
    if len(emotion_window) < SMOOTHING_WINDOW_SIZE:
        return current_stable_emotion 

    counts = Counter(emotion_window)
    majority_emotion, majority_count = counts.most_common(1)[0]
    
    if majority_count / SMOOTHING_WINDOW_SIZE >= REQUIRED_VOTE_PERCENTAGE:
        if majority_emotion != current_stable_emotion:
             current_stable_emotion = majority_emotion
    
    return current_stable_emotion


# --- Flask Routes ---

@app.route('/')
def index():
    """Renders the main index page."""
    return render_template('index.html')

@app.route('/start_session', methods=['POST'])
def start_session_route():
    """Initializes the session data."""
    reset_session_data()
    return jsonify({'status': 'ok'})

@app.route('/stop_session', methods=['GET'])
def stop_session_route():
    """Calculates and returns the final session summary."""
    summary = calculate_session_summary()
    return jsonify({
        'summary': summary,
        'status': 'ok'
    })


@app.route('/process_frame', methods=['POST'])
def process_frame():
    """Receives and processes a single frame."""
    global emotion_history, detector
    
    if detector is None:
         # Simplified model check
         return jsonify({'error': 'Model not loaded.', 'status': 'error'}), 500
         
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided', 'status': 'error'}), 400
    
    try:
        # Decode base64 string to OpenCV frame
        img_bytes = base64.b64decode(data['image'])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Could not decode image', 'status': 'error'}), 400

        # 1. Run raw detection
        emotion_raw, confidence, _ = detector.detect(frame) 
        
        if emotion_raw and emotion_raw in EMOJI_MAP:
            
            # 2. Get the temporally SMOOTHED emotion for display
            stable_emotion_raw = get_stable_emotion(emotion_raw)
            
            # 3. Update emotion history using the RAW (unsmoothed) result
            emotion_history[emotion_raw] += 1
            
            # 4. Map the STABLE emotion to display text + emoji
            emotion_display = EMOJI_MAP.get(stable_emotion_raw, stable_emotion_raw)
            
            # 5. Return the stable result
            return jsonify({
                'emotion': emotion_display,
                'confidence': f"{confidence:.2f}",
                'status': 'success'
            })
        else:
            return jsonify({
                'status': 'no_face'
            })
            
    except Exception as e:
        print(f"Error processing frame: {e}")
        return jsonify({'error': str(e), 'status': 'error'}), 500

if __name__ == '__main__':
    # Initialize the detector and session data on startup
    if detector is None:
        try:
            detector = EmotionDetector()
        except Exception as e:
            print(f"FATAL: Model initialization failed: {e}")
            detector = None
            
    reset_session_data() 
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
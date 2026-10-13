import cv2
import threading
import time
from emotion_model import predict_emotion

class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self.current_frame = None
        self.last_emotion = "Detecting..."
        self.lock = threading.Lock()
        self.running = True

        # Start background thread
        threading.Thread(target=self.update_frames, daemon=True).start()
        threading.Thread(target=self.update_emotion, daemon=True).start()

    def update_frames(self):
        while self.running:
            success, frame = self.video.read()
            if success:
                with self.lock:
                    self.current_frame = frame
            time.sleep(0.03)  # ~30 FPS

    def update_emotion(self):
        while self.running:
            with self.lock:
                if self.current_frame is not None:
                    emotion_text = predict_emotion(self.current_frame)
                    self.last_emotion = emotion_text
            time.sleep(1)  # Detect every 1 sec to reduce lag

    def get_frame(self):
        with self.lock:
            if self.current_frame is None:
                return None

            frame = self.current_frame.copy()
            cv2.putText(frame, f"Emotion: {self.last_emotion}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            _, jpeg = cv2.imencode('.jpg', frame)
            return jpeg.tobytes()

    def stop(self):
        self.running = False
        self.video.release()

import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from db import get_or_create_user, punch_in, punch_out, get_today_record

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "face_model.xml"


class FaceAuthenticator:
    """
    Face authentication and attendance using OpenCV LBPH recognizer.

    - Registration: capture multiple face images per user and store under dataset/{user_id}
    - Training: train an LBPH model from all stored images
    - Recognition: run webcam, recognize faces, and mark punch-in / punch-out
    - Spoof prevention: require small head movement before marking attendance
    """

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        # Needs opencv-contrib-python for this:
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._ensure_dirs()

    def _ensure_dirs(self):
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- Registration ----------

    def register_user(self, name: str, num_samples: int = 20) -> None:
        user_id = get_or_create_user(name)
        user_dir = DATASET_DIR / str(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        print(f"Registering user '{name}' (ID={user_id}).")
        print("Look at the camera. Press 'q' to cancel.")

        count = 0
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            frame = self._preprocess_frame(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                face_img = cv2.resize(roi_gray, (200, 200))
                img_path = user_dir / f"{name}_{count}.png"
                cv2.imwrite(str(img_path), face_img)
                count += 1

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Saved {count}/{num_samples}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

                if count >= num_samples:
                    break

            cv2.imshow("Registration", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Registration cancelled.")
                break

        cap.release()
        cv2.destroyAllWindows()

        if count >= num_samples:
            print("Registration complete. Training model...")
            self.train_model()
        else:
            print("Not enough samples captured. Model not updated.")

    # ---------- Training ----------

    def _load_images_and_labels(self) -> Tuple[List[np.ndarray], List[int]]:
        images: List[np.ndarray] = []
        labels: List[int] = []

        for user_dir in DATASET_DIR.iterdir():
            if not user_dir.is_dir():
                continue
            try:
                user_id = int(user_dir.name)
            except ValueError:
                continue

            for img_path in user_dir.glob("*.png"):
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                images.append(img)
                labels.append(user_id)

        return images, labels

    def train_model(self) -> None:
        images, labels = self._load_images_and_labels()
        if not images:
            print("No training data found. Please register at least one user.")
            return

        self.recognizer.train(images, np.array(labels))
        self.recognizer.save(str(MODEL_PATH))
        print(f"Model trained and saved to {MODEL_PATH}")

    def load_model(self) -> bool:
        if not MODEL_PATH.exists():
            print("Trained model not found. Please register users first.")
            return False
        self.recognizer.read(str(MODEL_PATH))
        return True

    # ---------- Recognition & Attendance ----------

    def start_attendance_loop(self, confidence_threshold: float = 70.0) -> None:
        if not self.load_model():
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        print("Starting attendance. Press 'q' to quit.")
        last_face_center = None
        last_face_time = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            frame = self._preprocess_frame(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                face_img = cv2.resize(roi_gray, (200, 200))

                label, confidence = self.recognizer.predict(face_img)

                if confidence < confidence_threshold:
                    center = (x + w // 2, y + h // 2)
                    now = time.time()

                    is_live = False
                    if last_face_center is None:
                        last_face_center = center
                        last_face_time = now
                    else:
                        dist = np.linalg.norm(
                            np.array(center) - np.array(last_face_center)
                        )
                        time_diff = now - last_face_time
                        if dist > 10 and time_diff < 3.0:
                            is_live = True
                        if time_diff >= 3.0:
                            last_face_center = center
                            last_face_time = now

                    if is_live:
                        self._mark_attendance(label)
                        text = f"ID {label} conf={confidence:.1f}"
                        color = (0, 255, 0)
                    else:
                        text = "Move head slightly (liveness check)"
                        color = (0, 255, 255)
                else:
                    text = "Unknown"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.imshow("Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    def _mark_attendance(self, user_id: int) -> None:
        record = get_today_record(user_id)
        if record is None:
            print(f"Punch-in for user {user_id}")
            punch_in(user_id)
        else:
            if record["punch_in"] is None:
                print(f"Punch-in for user {user_id}")
                punch_in(user_id)
            elif record["punch_out"] is None:
                print(f"Punch-out for user {user_id}")
                punch_out(user_id)
            else:
                print(f"Attendance already complete for user {user_id}")

    # ---------- Preprocessing ----------

    def _preprocess_frame(self, frame):
        """
        Basic lighting normalization:
        - Convert to YCrCb and apply CLAHE to Y channel
        """
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        y_eq = clahe.apply(y)
        ycrcb_eq = cv2.merge((y_eq, cr, cb))
        frame_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
        return frame_eq
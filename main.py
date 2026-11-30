import cv2
import numpy as np
import argparse
import os
import time
from datetime import datetime
from collections import deque


class SimpleCentroidTracker:
    """Tracks moving objects across frames using Euclidean distance between centroids."""

    def __init__(self, max_disappeared=15, max_distance=60):
        self.next_object_id = 1
        self.objects = {}
        self.disappeared = {}
        self.trails = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.trails[self.next_object_id] = deque(maxlen=25)
        self.trails[self.next_object_id].append(centroid)
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.trails[object_id]

    def update(self, input_centroids):
        # If no objects are detected, mark existing ones as disappeared
        if len(input_centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        # If not currently tracking anything, register all detected centroids
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        # Compute distance matrix between existing and new centroids
        used_rows = set()
        used_cols = set()

        for row, obj_c in enumerate(object_centroids):
            best_col = -1
            best_dist = self.max_distance

            for col, inp_c in enumerate(input_centroids):
                if col in used_cols:
                    continue
                dist = np.linalg.norm(np.array(obj_c) - np.array(inp_c))
                if dist < best_dist:
                    best_dist = dist
                    best_col = col

            if best_col != -1:
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[best_col]
                self.disappeared[object_id] = 0
                self.trails[object_id].append(input_centroids[best_col])
                used_rows.add(row)
                used_cols.add(best_col)

        # Handle unmatched existing objects
        for row in range(len(object_centroids)):
            if row not in used_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        # Register new unmatched centroids
        for col in range(len(input_centroids)):
            if col not in used_cols:
                self.register(input_centroids[col])

        return self.objects


def preprocess_frame(frame, width=800):
    """Topic A: Image Operations - resize, convert to grayscale, and apply Gaussian blur."""
    h, w = frame.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(frame, (width, int(h * scale)))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return resized, gray, blurred


def segment_motion(blurred_frame, bg_subtractor, min_area=1800):
    """Topic B: Image Segmentation - background subtraction, thresholding, morphology, and contours."""
    fg_mask = bg_subtractor.apply(blurred_frame)

    # Remove shadows (MOG2 marks shadows as gray value 127) using binary threshold
    _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    # Morphological operations to remove small noise and fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    cleaned = cv2.dilate(cleaned, kernel, iterations=2)

    # Find contours of moving objects
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_boxes = []
    centroids = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        motion_boxes.append((x, y, w, h))
        centroids.append((int(x + w / 2), int(y + h / 2)))

    return cleaned, motion_boxes, centroids


def detect_faces(gray_frame, face_cascade):
    """Topic C: Haar Cascade Classifier - detect frontal faces in the frame."""
    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(50, 50)
    )
    return faces


def draw_hud(frame, status_text, status_color, motion_count, face_count, show_mask):
    """Draws an overlay bar with system status, counts, timestamp, and controls."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, f"STATUS: {status_text}", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.putText(frame, f"Tracked Objects: {motion_count}  |  Faces: {face_count}", (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.putText(frame, timestamp, (frame.shape[1] - 210, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    mask_state = "ON" if show_mask else "OFF"
    cv2.putText(frame, f"[M] Mask: {mask_state}  [S] Save  [R] Reset  [Q] Quit",
                (frame.shape[1] - 390, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def main():
    parser = argparse.ArgumentParser(description="SafeWatch CV - Security & Face Monitor")
    parser.add_argument("--video", type=str, default=None, help="Path to a video file (optional)")
    args = parser.parse_args()

    # Create snapshots directory if it does not exist
    os.makedirs("snapshots", exist_ok=True)

    # Load OpenCV built-in Haar Cascade for frontal face detection
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("Error: Could not load Haar Cascade XML file.")
        return

    # Open video file or default webcam
    source = args.video if args.video else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    # Initialize background subtractor and centroid tracker
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)
    tracker = SimpleCentroidTracker(max_disappeared=15, max_distance=70)

    show_mask = False
    last_snapshot_time = 0
    snapshot_cooldown = 5  # seconds between auto-snapshots

    print("SafeWatch CV started. Press 'q' to quit.")

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            print("End of video stream or camera disconnected.")
            break

        # Step 1: Image Operations
        frame, gray, blurred = preprocess_frame(raw_frame, width=800)

        # Step 2: Image Segmentation (Motion Mask & Contours)
        motion_mask, motion_boxes, centroids = segment_motion(blurred, bg_subtractor)

        # Step 3: Motion and Object Tracking
        tracked_objects = tracker.update(centroids)

        # Draw motion bounding boxes
        for (x, y, w, h) in motion_boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
            cv2.putText(frame, "Motion", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        # Draw tracked object IDs and movement trails
        for object_id, centroid in tracked_objects.items():
            cv2.circle(frame, centroid, 4, (0, 255, 0), -1)
            cv2.putText(frame, f"ID {object_id}", (centroid[0] - 15, centroid[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            trail = tracker.trails[object_id]
            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (0, 255, 0), 2)

        # Step 4: Haar Cascade Face Detection
        faces = detect_faces(gray, face_cascade)
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 0, 255), 2)
            cv2.putText(frame, "Person / Face", (fx, fy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Determine system status and trigger auto-snapshot if face is detected
        current_time = time.time()
        if len(faces) > 0:
            status_text = "ALERT: PERSON DETECTED"
            status_color = (0, 0, 255)
            if current_time - last_snapshot_time >= snapshot_cooldown:
                filename = f"snapshots/alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                print(f"[AUTO-SAVE] Snapshot saved to {filename}")
                last_snapshot_time = current_time
        elif len(motion_boxes) > 0:
            status_text = "MOTION DETECTED"
            status_color = (0, 200, 255)
        else:
            status_text = "CLEAR / MONITORING"
            status_color = (0, 255, 0)

        # Draw HUD overlay
        draw_hud(frame, status_text, status_color, len(tracked_objects), len(faces), show_mask)

        # Display main window
        cv2.imshow("SafeWatch CV - Security Monitor", frame)

        # Optional segmentation mask window
        if show_mask:
            cv2.imshow("Segmentation Mask (MOG2 + Morphology)", motion_mask)
        else:
            if cv2.getWindowProperty("Segmentation Mask (MOG2 + Morphology)", cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow("Segmentation Mask (MOG2 + Morphology)")

        # Handle keyboard controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            show_mask = not show_mask
        elif key == ord('r'):
            bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=True)
            print("[INFO] Background model reset.")
        elif key == ord('s'):
            filename = f"snapshots/manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"[MANUAL SAVE] Screenshot saved to {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
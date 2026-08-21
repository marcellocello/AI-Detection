import cv2
import time
import threading
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

RTSP_URL = ""
SIT_DURATION_LIMIT = 1 * 60 # 1 menit
TRACK_LOST_GRACE_PERIOD = 5
SITTING_RATIO_THRESHOLD = 1.8

class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_boxes = []
        self.running = True
 
 
state = SharedState()

track_data = {}

def detection_worker():
    while state.running:
        with state.lock:
            frame = state.latest_frame.copy() if state.latest_frame is not None else None

        if frame is not None:
            results = model.track(
                frame, classes=[0], conf=0.15, imgsz=1280,
                persist=True, verbose=False, tracker="bytetrack.yaml"
            )

            boxes = []
            now = time.time()

            if results[0].boxes.id is not None:
                for box, track_id in zip(results[0].boxes, results[0].boxes.id):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    tid = int(track_id)
                    boxes.append((int(x1), int(y1), int(x2), int(y2), tid))

                    h = y2 - y1
                    w = x2 - x1
                    ratio = h / w if w > 0 else 0
                    is_sitting_now = ratio < SITTING_RATIO_THRESHOLD

                    if tid not in track_data:
                        track_data[tid] = {
                            "last_seen": now,
                            "is_sitting": is_sitting_now,
                            "sit_start": now if is_sitting_now else None,
                        }
                    else:
                        was_sitting = track_data[tid]["is_sitting"]

                        if is_sitting_now and not was_sitting:
                            track_data[tid]["sit_start"] = now
                        elif not is_sitting_now:
                            track_data[tid]["sit_start"] = None

                        track_data[tid]["is_sitting"] = is_sitting_now
                        track_data[tid]["last_seen"] = now

            expired = [
                tid for tid, d in track_data.items()
                if now - d["last_seen"] > TRACK_LOST_GRACE_PERIOD
            ]
            for tid in expired:
                del track_data[tid]

            with state.lock:
                state.latest_boxes = boxes
        else:
            time.sleep(0.01)

cap = cv2.VideoCapture(RTSP_URL)
if not cap.isOpened():
    print("Gagal connect ke RTSP stream.")
    exit()

worker = threading.Thread(target=detection_worker, daemon=True)
worker.start()

print("Berhasil connect. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.5)
        continue

    with state.lock:
        state.latest_frame = frame
        boxes = state.latest_boxes

    display = frame.copy()
    now = time.time()

    for (x1, y1, x2, y2, tid) in boxes:
        if tid in track_data and track_data[tid]["sit_start"] is not None:
            duration = now - track_data[tid]["sit_start"]
            status_text = "DUDUK"
        else:
            duration = 0
            status_text = "BERDIRI"

        minutes = int(duration // 60)
        seconds = int(duration % 60)

        over_limit = duration > SIT_DURATION_LIMIT
        color = (0, 0, 255) if over_limit else (0, 255, 0)

        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        if status_text == "BERDIRI":
            label = f"ID {tid}: BERDIRI"
        else:
            label = f"ID {tid}: {minutes}m{seconds}s"
            if over_limit:
                label += " - HARUS BERDIRI!"

        cv2.putText(display, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(display, f"Orang terdeteksi: {len(boxes)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    cv2.imshow("Sitting Duration Tracker", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

state.running = False
cap.release()
cv2.destroyAllWindows()
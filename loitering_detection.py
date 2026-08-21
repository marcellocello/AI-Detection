import cv2
import time
import threading
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

RTSP_URL = ""

LOITER_THRESHOLD = 1 * 60 # 5 menit
TRACK_LOST_GRACE_PERIOD = 8 # dalam detik

# Isi hanya jika ingin memantau sebagian area pada view
LOITER_ZONES = [
    # (x1, y1, x2, y2)
    (882, 520, 1276, 955)
]

def is_inside_zone(cx, cy):
    if not LOITER_ZONES:
        return True
    for (zx1, zy1, zx2, zy2) in LOITER_ZONES:
        if (zx1 <= cx <= zx2 and zy1 <= cy <= zy2):
            return True

    return False

class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_people = []
        self.running = True

state = SharedState()
track_data = {}

def detection_worker():
    while state.running:
        with state.lock:
            frame = state.latest_frame.copy() if state.latest_frame is not None else None

        if frame is not None:
            results = model.track(
                frame, classes=[0], conf=0.3, imgsz=1280,
                persist=True, verbose=False, tracker="bytetrack.yaml"
            )

            people = []
            now = time.time()

            if results[0].boxes.id is not None:
                for box, track_id in zip(results[0].boxes, results[0].boxes.id):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    tid = int(track_id)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                    in_zone = is_inside_zone(cx, cy)

                    if tid not in track_data:
                        track_data[tid] = {
                            "first_seen_in_zone": now if in_zone else None,
                            "last_seen": now,
                        }
                    else:
                        if in_zone and track_data[tid]["first_seen_in_zone"] is None:
                            track_data[tid]["first_seen_in_zone"] = now
                        elif not in_zone:
                            track_data[tid]["first_seen_in_zone"] = None

                        track_data[tid]["last_seen"] = now

                    first_seen = track_data[tid]["first_seen_in_zone"]
                    duration = (now - first_seen) if first_seen is not None else 0

                    people.append((int(x1), int(y1), int(x2), int(y2), tid, duration, in_zone))

            expired = [tid for tid, d in track_data.items() if now - d["last_seen"] > TRACK_LOST_GRACE_PERIOD]
            for tid in expired:
                del track_data[tid]

            with state.lock:
                state.latest_people = people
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
        people = state.latest_people

    display = frame.copy()

    for (zx1, zy1, zx2, zy2) in LOITER_ZONES:
        cv2.rectangle(display, (zx1, zy1), (zx2, zy2), (255, 255, 0), 2)
        cv2.putText(display, "LOITER ZONE", (zx1, zy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    alert_count = 0
    for (x1, y1, x2, y2, tid, duration, in_zone) in people:
        if not in_zone:
            color = (150, 150, 150)  # abu-abu: terdeteksi tapi di luar zona pantauan
            label = f"ID {tid}"
        else:
            minutes, seconds = int(duration // 60), int(duration % 60)
            over_limit = duration > LOITER_THRESHOLD
            color = (0, 0, 255) if over_limit else (0, 255, 0)
            label = f"ID {tid}: {minutes}m{seconds}s"
            if over_limit:
                label += " - LOITERING!"
                alert_count += 1

        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    header = f"Orang terdeteksi: {len(people)}"
    if alert_count > 0:
        header += f" | ALERT: {alert_count} orang loitering!"
        cv2.putText(display, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    else:
        cv2.putText(display, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Loitering Detection", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

state.running = False
cap.release()
cv2.destroyAllWindows()
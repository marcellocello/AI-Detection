import cv2
import time
import math
import threading
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

RTSP_URL = ""

SIT_DURATION_LIMIT = 1 * 60
TRACK_LOST_GRACE_PERIOD = 5

NOSE_IDX = 0
HIP_L, HIP_R = 11, 12
KNEE_L, KNEE_R = 13, 14
ANKLE_L, ANKLE_R = 15, 16

KNEE_ANGLE_SITTING_MAX = 120

SEAT_ZONES = [

]

def get_seat_zone(x):
    for (x_min, x_max, line_y) in SEAT_ZONES:
        if x_min <= x <= x_max:
            return line_y
    return None

def calc_angle(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 == 0 or mag2 == 0:
        return None
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_angle))

def estimate_knee_angle(kp):
    angles = []
    for hip_i, knee_i, ankle_i in [(HIP_L, KNEE_L, ANKLE_L), (HIP_R, KNEE_R, ANKLE_R)]:
        if max(hip_i, knee_i, ankle_i) >= len(kp):
            continue
        hip, knee, ankle = kp[hip_i], kp[knee_i], kp[ankle_i]
        if (hip[0] == 0 and hip[1] == 0) or (knee[0] == 0 and knee[1] == 0) or (ankle[0] == 0 and ankle[1] == 0):
            continue
        angle = calc_angle(hip.tolist(), knee.tolist(), ankle.tolist())
        if angle is not None:
            angles.append(angle)
    if not angles:
        return None
    return sum(angles) / len(angles)
 
def get_nose_point(kp):
    if len(kp) <= NOSE_IDX:
        return None
    nose_x, nose_y = kp[NOSE_IDX].tolist()
    if nose_x == 0 and nose_y == 0:
        return None
    return nose_x, nose_y

def classify_sitting(kp, tid, track_data):
    """
    Prioritas metode:
    1. Knee angle (kalau keypoint kaki valid) -- paling akurat & general
    2. Zona nose_y (kalau SEAT_ZONES diisi & kaki tidak kelihatan)
    3. Pertahankan status terakhir (kalau dua2nya tidak tersedia)
    Return: (is_sitting, method_used, debug_value)
    """
    angle = estimate_knee_angle(kp)
    if angle is not None:
        return angle < KNEE_ANGLE_SITTING_MAX, "knee_angle", angle

    nose = get_nose_point(kp)
    if nose is not None and SEAT_ZONES:
        nose_x, nose_y = nose
        standing_line = get_seat_zone(nose_x)
        if standing_line is not None:
            return nose_y >= standing_line, "nose_zone", nose_y

    last_status = track_data.get(tid, {}).get("is_sitting", False)
    return last_status, "last_known", None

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
                frame, conf=0.3, imgsz=1280,
                persist=True, verbose=False, tracker="bytetrack.yaml"
            )

            people = []
            now = time.time()

            for r in results:
                if r.boxes.id is None or r.keypoints is None:
                    continue

                for box, track_id, kp in zip(r.boxes, r.boxes.id, r.keypoints.xy):
                    tid = int(track_id)
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    is_sitting_now, method, debug_val = classify_sitting(kp, tid, track_data)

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

                    sit_start = track_data[tid]["sit_start"]
                    duration = (now - sit_start) if sit_start is not None else 0
                    status = "DUDUK" if sit_start is not None else "BERDIRI"

                    people.append((int(x1), int(y1), int(x2), int(y2), tid, method, debug_val, status, duration))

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
    now = time.time()

    for (x1, y1, x2, y2, tid, method, debug_val, status, duration) in people:
        minutes, seconds = int(duration // 60), int(duration % 60)
        over_limit = duration > SIT_DURATION_LIMIT
        color = (0, 0, 255) if over_limit else (0, 255, 0)

        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        debug_text = f"{debug_val:.0f}" if debug_val is not None else "-"
        label = f"ID {tid}: {status} [{method}:{debug_text}]"
        if status == "DUDUK":
            label += f" {minutes}m{seconds}s"
            if over_limit:
                label += " - HARUS BERDIRI!"

        cv2.putText(display, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("Sitting Tracker", display)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

state.running = False
cap.release()
cv2.destroyAllWindows()
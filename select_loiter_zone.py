import cv2

RTSP_URL = ""

cap = cv2.VideoCapture(RTSP_URL)
ret, frame = cap.read()
if not ret:
    print("Gagal baca frame pertama")
    exit()

print("Drag kotak di sekitar area yang mau dipantau, lalu tekan ENTER/SPACE.")
roi = cv2.selectROI("Pilih Loiter Zone", frame, showCrosshair=True)
cv2.destroyAllWindows()

x, y, w, h = roi
x1, y1, x2, y2 = x, y, x + w, y + h

print(f"/nCopy baris ini ke LOITER_ZONES:")
print(f"({x1}, {y1}, {x2}, {y2})")

cap.release()
import cv2
KAMERA_INDEX = 1  # Testte telefon kamerasi hangi index'te ciktiysa onu yaz (0, 1, 2...)
for idx in range(5):
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            cv2.imshow(f"Kamera Index: {idx}", frame)
            print(f"Index {idx} acildi -> {frame.shape[1]}x{frame.shape[0]}")
        cap.release()

cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2
print("starting...")
cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())
ok, frame = cap.read()
print("Frame grabbed:", ok)
cap.release()

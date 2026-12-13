
print("Camera test script started!")

import cv2

print("OpenCV version:", cv2.__version__)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam could not be opened.")
    camera.release()
    raise SystemExit

print("Webcam opened successfully. Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Could not read webcam frame.")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Camera test finished.")

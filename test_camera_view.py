
import cv2

# Open both cameras
front_camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
side_camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not front_camera.isOpened():
    print("Front camera could not be opened.")

if not side_camera.isOpened():
    print("Side camera could not be opened.")

print("Press Q to close both camera windows.")

try:
    while True:

        front_ok, front_frame = front_camera.read()
        side_ok, side_frame = side_camera.read()

        if front_ok:
            cv2.imshow("FRONT CAMERA - Index 0", front_frame)

        if side_ok:
            cv2.imshow("SIDE CAMERA - Index 1", side_frame)

        if not front_ok and not side_ok:
            print("No camera frames received.")
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    front_camera.release()
    side_camera.release()
    cv2.destroyAllWindows()
    print("Both cameras released successfully.")

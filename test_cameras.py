
import cv2

for camera_index in range(4):

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if camera.isOpened():
        success, frame = camera.read()

        if success:
            height, width = frame.shape[:2]
            print(
                f"Camera index {camera_index}: CONNECTED "
                f"({width} x {height})"
            )
        else:
            print(f"Camera index {camera_index}: Opened, but no frame")

        camera.release()

    else:
        print(f"Camera index {camera_index}: Not available")

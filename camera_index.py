import cv2

# Optional: suppress OpenCV warning logs for empty indices
cv2.setLogLevel(0)

def get_camera_indices(max_index=10):
    available = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(index)
            cap.release()
    return available

if __name__ == "__main__":
    indices = get_camera_indices()
    print("Available camera indices:", indices)
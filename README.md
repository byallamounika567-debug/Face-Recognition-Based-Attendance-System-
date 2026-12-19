# Face-Recognition-Based-Attendance-System
import cv2
import csv
import os
from datetime import datetime

# Load face detection model
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Attendance file
filename = "attendance.csv"

# Create CSV file if not available
if not os.path.exists(filename):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Name", "Date", "Time"])

# Record attendance
def mark_attendance(name):

    today = datetime.now().strftime("%Y-%m-%d")

    current_time = datetime.now().strftime("%H:%M:%S")

    with open(filename, "r") as file:
        records = list(csv.reader(file))

    # Avoid duplicate attendance
    for row in records[1:]:
        if row[0] == name and row[1] == today:
            return

    with open(filename, "a", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            name,
            today,
            current_time
        ])

    print(name, "Attendance Marked Successfully!")


# Start webcam
camera = cv2.VideoCapture(0)

print("Face Detection Attendance System Started")

# Demo name for testing
person_name = input("Enter registered person's name: ")

while True:

    success, frame = camera.read()

    if not success:
        print("Camera not available!")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        mark_attendance(person_name)

    cv2.imshow(
        "Attendance System",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()

cv2.destroyAllWindows()

print("Attendance System Closed")

import os
import cv2
import numpy as np
from PIL import Image
import sqlite3
import datetime
import time
import csv

# Load face detection model
facedetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Start camera
cam = cv2.VideoCapture(0)

# Load trained face recognizer
recogniser = cv2.face.LBPHFaceRecognizer_create()
recogniser.read('recogniser/trainer.yml')

# Attendance folder + file
if not os.path.exists('Attendance'):
    os.makedirs('Attendance')

attendance_file = "Attendance/attendance.csv"

# Create CSV with header if it doesn't exist
if not os.path.isfile(attendance_file):
    with open(attendance_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Name", "Age", "Department", "Date", "Time", "Status"])

# Keep track of who has been recorded
recorded_ids = set()

def getProfile(id):
    conn = sqlite3.connect("sqlite.db")
    cursor = conn.execute("SELECT * FROM Staff WHERE Id= ?", (id,))
    profile = None
    for row in cursor:
        profile = row
    conn.close()
    return profile

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        id, conf = recogniser.predict(gray[y:y+h, x:x+w])
        print("Predicted ID:", id, " Confidence:", conf)
        profile = getProfile(id)
        print(profile)

        if profile is not None:
            # Show text on screen (smaller font)
            cv2.putText(img, "Name: " + str(profile[1]), (x, y+h+20),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 127), 1)
            cv2.putText(img, "Age: " + str(profile[2]), (x, y+h+40),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 127), 1)
            cv2.putText(img, "Department: " + str(profile[3]), (x, y+h+60),
                        cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 127), 1)

            # Record attendance only once
            if profile[0] not in recorded_ids:
                ts = time.time()
                date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
                timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')

                with open(attendance_file, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([profile[0], profile[1],profile[2],profile[3], date, timeStamp, "Present"])

                print(f"[INFO] Attendance recorded for {profile[1]} at {timeStamp}")
                recorded_ids.add(profile[0])  # mark as recorded

    cv2.imshow("Face Recognition & Attendance", img)

    # Press 'q' to quit
    if cv2.waitKey(1) == ord('q'):
        break

# Release resources
cam.release()
cv2.destroyAllWindows()

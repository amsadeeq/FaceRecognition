import os
import cv2
import numpy as np
from PIL import Image
import sqlite3
import datetime
import time

facedetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)
recogniser = cv2.face.LBPHFaceRecognizer_create()
recogniser.read('recogniser/trainer.yml')

def getProfile(id):
    conn = sqlite3.connect("sqlite.db")

    cursor = conn.execute("SELECT * FROM Staff WHERE Id= ? ", str(id))
    profile = None
    for row in cursor:
        profile = row
    conn.close()
    return profile

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3,5)
    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y), (x+w, y+h), (0,255, 0), 2)
        id, conf = recogniser.predict(gray[y:y+h, x:x+w])
        profile = getProfile(id)
        if(profile != None):
            cv2.putText(img, "Name: " + str(profile[1]), (x, y+h+30), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0,255,127), 1)
            cv2.putText(img, "Age: " + str(profile[2]), (x, y+h+60), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0,255,127), 1)
            cv2.putText(img, "Department: " + str(profile[3]), (x, y+h+90), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0,255,127), 1)
            ts = time.time()
            date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
            timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
            attendance = str(profile[0]) + "," + str(profile[1]) + "," + date + "," + timeStamp + ",Present"
            with open("Attendance/attendance.csv", 'a') as f:
                f.write(attendance + '\n')
            f.close()
    cv2.imshow("Face", img)
    if(cv2.waitKey(1) == ord('q')):
        break
cam.release()
cv2.destroyAllWindows()
if not os.path.exists('Attendance'):
    os.makedirs('Attendance')

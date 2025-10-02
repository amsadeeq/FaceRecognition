import cv2              # OpenCV for image processing Camera
import numpy as np
import os
import sqlite3

faceDetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)             # Use 0 for web camera
def insertOrUpdate(Id, Name, Dep, Age):     # Function to insert or update user details in the SQLITE database
    conn = sqlite3.connect("sqlite.db")   # Connect to database
    cmd = "SELECT * FROM Staff WHERE Id = " + str(Id)
    cursor = conn.execute(cmd)          # Execute the command to check if the ID already exists
    isRecordExist = 0                   # Flag to check if record exists
    for row in cursor:
        isRecordExist = 1
    if(isRecordExist == 1): # If record exists, update the details
        conn.execute("UPDATE Staff SET Name = ?, Age = ?, Dep = ? WHERE Id = ?", (Name, Dep, Age, Id))
    else:       #
        conn.execute("INSERT INTO Staff(Id, Name, Age, Dep) VALUES(?, ?, ?, ?)", (Id, Name, Age, Dep))
    conn.commit()
    conn.close()

#Insert user Defined values into the database
Id = input('Enter your ID: ')
Name = input('Enter your Name: ')
Dep = input('Enter your Department: ')
Age = input('Enter your Age: ')
insertOrUpdate(Id, Name, Dep, Age)  # Call the function to insert or update user details

sampleNum = 0
while(True):
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # Convert the image to grayscale
    faces = faceDetect.detectMultiScale(gray, 1.3, 5)  # Detect faces in the image
    for (x,y,w,h) in faces:
        sampleNum +=1
        cv2.imwrite("dataset/User."+str(Id)+"."+str(sampleNum)+".jpg", gray[y:y+h,x:x+w])  # Save the captured image into the datasets folder
        cv2.rectangle(img,(x,y), (x+w, y+h), (0,255,0), 2)   # Draw rectangle around the face
        cv2.waitKey(200)   # Wait for 100 milliseconds
    cv2.imshow("Face", img)  # Display the image
    cv2.waitKey(1)
    if(sampleNum > 50):
        break
cam.release()
cv2.destroyAllWindows()
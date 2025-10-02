import os
import cv2
import numpy as np
from PIL import Image


recognizer = cv2.face.LBPHFaceRecognizer_create() # Initialize the LBPH face recognizer
path = 'dataset'  # Path to the dataset folder
def getImageWithId(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]  # Get the paths of all images in the dataset folder
    faces = []
    ids = []
    for single_image_path in imagePaths:
        faceImage = Image.open(single_image_path).convert('L')  # Convert the image to grayscale L stands for Luminance
        faceNp = np.array(faceImage,np.uint8)  # Convert the image to a numpy array
        id = int(os.path.split(single_image_path)[-1].split(".")[1])  # Get the ID from the image filename
        print(id)
        faces.append(faceNp) # append the face to the faces list
        ids.append(id)      # append the ID to the ids list
        cv2.imshow("Training...",faceNp)  # Display the image
        cv2.waitKey(10)
    return np.array(ids), faces  # Return the IDs and faces as numpy arrays
ids,faces = getImageWithId(path)  # Call the function to get the IDs and faces
recognizer.train(faces, ids)  # Train the recognizer with the faces and IDs
recognizer.save('recogniser/trainer.yml')  # Save the trained model to trainer/trainer.yml
cv2.destroyAllWindows()



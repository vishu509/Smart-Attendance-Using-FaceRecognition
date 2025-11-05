import cv2
import face_recognition
import os
import pickle

# Path to your images folder
path = 'Images'
images = []
names = []

# Load images and names
for file in os.listdir(path):
    img = cv2.imread(f'{path}/{file}')
    images.append(img)
    names.append(os.path.splitext(file)[0])

print("Encoding faces... Please wait...")

encodeList = []
for img in images:
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encode = face_recognition.face_encodings(rgb_img)[0]
    encodeList.append(encode)

# Save encodings
with open('encode_faces.pkl', 'wb') as f:
    pickle.dump((encodeList, names), f)

print("✅ Encoding Complete! Encodings saved to encode_faces.pkl")

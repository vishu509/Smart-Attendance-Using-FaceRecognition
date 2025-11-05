import cv2
import numpy as np
import face_recognition
import pickle
from datetime import datetime
import os
import pyttsx3

# ✅ Initialize voice engine
engine = pyttsx3.init('sapi5')
voices = engine.getProperty('voices')
engine.setProperty('voice', voices[0].id)  # Male voice
engine.setProperty('rate', 170)

# ✅ Load encodings
with open('encode_faces.pkl', 'rb') as f:
    encodeListKnown, names = pickle.load(f)

# ✅ Make daily attendance folder & file
today = datetime.now().strftime('%Y-%m-%d')
attendance_folder = "attendance_records"
if not os.path.exists(attendance_folder):
    os.makedirs(attendance_folder)

attendance_file = os.path.join(attendance_folder, f"attendance_{today}.csv")

if not os.path.exists(attendance_file):
    with open(attendance_file, 'w') as f:
        f.write("Name,Time\n")

# ✅ Function to mark attendance
def markAttendance(name):
    with open(attendance_file, 'r+') as f:
        data = f.readlines()
        nameList = [line.split(',')[0] for line in data]
        if name not in nameList:
            now = datetime.now()
            timeString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{timeString}')
            print(f"✅ Attendance marked for {name}")
            engine.say(f"Welcome {name}, your attendance is marked.")
            engine.runAndWait()

# ✅ Start webcam
cap = cv2.VideoCapture(0)
print("🎥 Starting camera... Press 'Q' to quit")
engine.say("Hello Vishal System started. Camera is on.")
engine.runAndWait()

while True:
    success, img = cap.read()
    if not success:
        print("⚠️ Camera not detected!")
        break

    # Resize for faster processing
    small_img = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    small_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(small_img)
    encodesCurFrame = face_recognition.face_encodings(small_img, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = names[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ✅ Exit voice
engine.say("System closed. Have a great day Vishal.")
engine.runAndWait()

cap.release()
cv2.destroyAllWindows()

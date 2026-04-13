import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import pyttsx3
import speech_recognition as sr

# ================== LOAD IMAGES ==================
path = 'images'
images = []
classNames = []

for cl in os.listdir(path):
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is not None:
        images.append(curImg)
        classNames.append(os.path.splitext(cl)[0])

print("Loaded Names:", classNames)

# ================== ENCODING ==================
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if len(encodes) > 0:
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete")

# ================== ATTENDANCE ==================
def markAttendance(name):
    if not os.path.exists('attendance.csv'):
        with open('attendance.csv', 'w') as f:
            f.write("Name,Time\n")

    with open('attendance.csv', 'r+') as f:
        data = f.readlines()
        nameList = [line.split(',')[0] for line in data]

        if name not in nameList:
            now = datetime.now()
            timeString = now.strftime('%H:%M:%S')
            dateString = now.strftime('%Y-%m-%d')

            f.writelines(f"{name},{timeString},{dateString}\n")

# ================== CAMERA ==================
cap = cv2.VideoCapture(0)

# Reduce resolution (important for speed)
cap.set(3, 640)
cap.set(4, 480)

process_this_frame = True


def show_success(name):
    import numpy as np
    import cv2
    import os
    from datetime import datetime

    # Create dark background
    img = np.zeros((500, 800, 3), dtype=np.uint8)
    img[:] = (30, 30, 30)

    # Draw card
    cv2.rectangle(img, (100, 80), (700, 420), (50, 50, 50), -1)
    cv2.rectangle(img, (100, 80), (700, 420), (0, 255, 0), 2)

    # ================= IMAGE =================
    try:
        img_path = f"images/{name.lower()}.jpg"

        if os.path.exists(img_path):
            face_img = cv2.imread(img_path)
            face_img = cv2.resize(face_img, (120, 120))

            # Place image
            img[150:270, 130:250] = face_img
        else:
            cv2.putText(img, "No Image", (130, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    except:
        pass

    # ================= TEXT =================

    # Tick circle
    cv2.circle(img, (550, 140), 35, (0, 200, 0), -1)
    cv2.putText(img, "✓", (535, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255,255,255), 3)

    # Title
    cv2.putText(img, "VERIFIED", (350, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)

    # Subtitle
    cv2.putText(img, "Authentication Successful", (320, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

    # Name
    cv2.putText(img, f"Name: {name}", (320, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # Time
    time_now = datetime.now().strftime('%H:%M:%S')
    cv2.putText(img, f"Time: {time_now}", (320, 330),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

    # Footer
    cv2.putText(img, "Attendance Marked", (320, 370),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,255,150), 1)

    cv2.imshow("Verification Status", img)
    cv2.waitKey(2500)
    
    
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

def listen():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        r.adjust_for_ambient_noise(source)

        try:
            audio = r.listen(source, timeout=5)
            command = r.recognize_google(audio)
            print("You said:", command)
            return command.lower()
        except:
            return ""    


# ================== MAIN LOOP ==================
frame_count = 0
name = "UNKNOWN"
verified_once = False
while True:
    success, img = cap.read()
    if not success:
        break

    # Resize once
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    frame_count += 1

    # 🔥 Process only every 5th frame (VERY IMPORTANT)
    if frame_count % 5 == 0:

        facesCurFrame = face_recognition.face_locations(imgS, model='hog')

        if len(facesCurFrame) > 0:
            encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

            for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
                faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

                if len(faceDis) == 0:
                    continue

                matchIndex = np.argmin(faceDis)

                # ✅ Better accuracy threshold
                if faceDis[matchIndex] < 0.5:
                    name = classNames[matchIndex].upper()
                    color = (0, 255, 0)
                    label = "VERIFIED"
                else:
                    name = "UNKNOWN"
                    color = (0, 0, 255)
                    label = "UNKNOWN"

                y1, x2, y2, x1 = faceLoc
                y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

                # Draw box
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                # Show name
                cv2.putText(img, name, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                # Show VERIFIED / UNKNOWN
                cv2.putText(img, label, (x1, y2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                if label == "VERIFIED" and not verified_once:

                    speak(f"Are you {name}? Say yes to confirm")

                    command = listen()

                    if "yes" in command:
                        speak("Attendance marked successfully")
                        markAttendance(name)
                        show_success(name)
                        verified_once = True
                    else:
                        speak("Verification failed")

    # Always show frame (even if not processed)
    cv2.imshow('Face Attendance System', img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
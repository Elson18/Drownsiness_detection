from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2
import winsound
from twilio.rest import Client
import time

# ====== Twilio Configuration ======
ACCOUNT_SID = "your_twilio_account_sid"
AUTH_TOKEN = "your_twilio_auth_token"
FROM_NUMBER = "your_twilio_number"
TO_NUMBER = "your_phone_number"

def make_alert_call():
    try:
        client = Client(ACCOUNT_SID, AUTH_TOKEN)
        call = client.calls.create(
            twiml='<Response><Say voice="alice">Alert! Drowsiness detected. Please wake up!</Say></Response>',
            to=TO_NUMBER,
            from_=FROM_NUMBER
        )
        print(f"📞 Alert call sent successfully! Call SID: {call.sid}")
    except Exception as e:
        print(f"❌ Twilio call error: {e}")

# ====== Beep Config ======
frequency = 2500
duration = 1000

# ====== EAR Calculation ======
def eyeAspectRatio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ====== Thresholds ======
count = 0
earThresh = 0.3
earFrames = 48
alert_sent = False

shapePredictor = "shape_predictor_68_face_landmarks.dat"

# ====== Initialize ======
cam = cv2.VideoCapture(1)  # your external webcam index
if not cam.isOpened():
    print("❌ Error: Unable to access camera.")
    exit()

print("✅ Camera opened successfully. Starting Drowsiness Detection...")

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(shapePredictor)
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# ====== Main Loop ======
while True:
    ret, frame = cam.read()
    if not ret or frame is None:
        print("⚠️ Frame not captured. Retrying...")
        time.sleep(0.1)
        continue

    try:
        frame = imutils.resize(frame, width=450)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)
    except Exception as e:
        print(f"⚠️ Detector error: {e}")
        continue

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eyeAspectRatio(leftEye)
        rightEAR = eyeAspectRatio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 0, 255), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 0, 255), 1)

        if ear < earThresh:
            count += 1
            if count >= earFrames:
                cv2.putText(frame, "DROWSINESS DETECTED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                winsound.Beep(frequency, duration)

                if not alert_sent:
                    print("🚨 Drowsiness detected! Making a call...")
                    make_alert_call()
                    alert_sent = True
        else:
            count = 0
            alert_sent = False

    cv2.imshow("Drowsiness Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()

import cv2
import onnxruntime as ort
import numpy as np
from PIL import Image

# ==== Load ONNX gaze model ====
sess = ort.InferenceSession("models/mobilenetv2_gaze.onnx")
input_name = sess.get_inputs()[0].name

# ==== Haarcascade detectors ====
face_cascade = cv2.CascadeClassifier("models/haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("models/haarcascade_eye.xml")

# ==== Helper: preprocess eye image ====
def preprocess_eye(eye_img):
    img = Image.fromarray(cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)).resize((448,448))
    arr = np.array(img).astype(np.float32)/255.0
    arr = np.transpose(arr, (2,0,1))  # C,H,W
    return arr[np.newaxis, :]  # add batch dimension


# ==== Webcam capture ====
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        gray_face = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(gray_face, 1.3, 5)
        for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):
            eye_img = face_roi[ey:ey+eh, ex:ex+ew]
            if eye_img.size == 0:
                continue

            inp = preprocess_eye(eye_img)
            gaze = sess.run(None, {input_name: inp})[0][0]  # (x, y)
            label = "LEFT" if i==0 else "RIGHT"

            cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), (0,255,0), 2)
            cv2.putText(frame, f"{label} gaze: x={gaze[0]:.2f}, y={gaze[1]:.2f}",
                        (10, 30+30*i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Gaze Demo", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC za izlaz
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# --- 1. LOAD YOUR MODEL AND CLASSIFIER ---

# Load your trained model
model_path = 'models/facial_emotion_detection_model.keras' 
model = load_model(model_path)

# Load the Haar Cascade for face detection
# This file is included with OpenCV. Find its full path.
# On many systems, it's at: cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
try:
    face_cascade_path = 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
except Exception as e:
    print(f"Error loading Haar cascade: {e}")
    print("Please find 'haarcascade_frontalface_default.xml' and provide the full path.")
    exit()

# !!! --- YOU MUST UPDATE THIS --- !!!
# Make sure this list is in the *exact* same order as your training
# (The order given by `train_generator.class_indices`)
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# --- 2. START THE WEBCAM FEED ---
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to grayscale (Haar Cascade works on grayscale)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # --- 3. PROCESS EACH DETECTED FACE ---
    for (x, y, w, h) in faces:
        # Extract the face Region of Interest (ROI)
        roi_gray = gray_frame[y:y+h, x:x+w]
        
        # Resize the ROI to 48x48 (your model's input size)
        roi_gray_resized = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        
        # --- 4. PRE-PROCESS THE ROI FOR THE MODEL ---
        # Convert to array, normalize, and add batch dimension
        img_array = img_to_array(roi_gray_resized)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0) # Shape becomes (1, 48, 48, 1)

        # --- 5. MAKE A PREDICTION ---
        prediction = model.predict(img_array)
        
        # Find the winning class
        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = round(prediction[0][predicted_index] * 100, 2)
        
        # Create the label text
        label_text = f"{predicted_class} ({confidence}%)"

        # --- 6. DRAW THE RESULTS ON THE FRAME ---
        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Put the label text above the face
        cv2.putText(
            frame,
            label_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Display the final frame
    cv2.imshow('Real-time Emotion Detection', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 7. CLEAN UP ---
cap.release()
cv2.destroyAllWindows()
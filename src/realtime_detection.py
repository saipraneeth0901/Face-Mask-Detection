import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime
from visualization import visualize
from logging_system import log_counts
import os

def load_trained_model(model_path='models/mask_detector.h5'):
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    else:
        # Try to find model in src/models if not in root models
        src_model_path = os.path.join('src', 'models', 'mask_detector.h5')
        if os.path.exists(src_model_path):
            return tf.keras.models.load_model(src_model_path)
        else:
            raise FileNotFoundError(f"Model file not found at {model_path} or {src_model_path}")

def detect_and_classify(frame, face_cascade, model, img_size=(128,128)):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    results = []
    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        if face_img.size == 0:
            continue
        resized = cv2.resize(face_img, img_size) / 255.0
        pred = model.predict(np.expand_dims(resized, axis=0), verbose=0)
        # Get the index of the class with highest probability
        class_idx = np.argmax(pred)
        confidence = float(pred[0][class_idx])
        results.append(((x, y, w, h), class_idx, confidence))
    return results

def run_realtime_detection():
    cap = None  # Initialize cap to None
    try:
        model = load_trained_model()
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
            
        print("Webcam opened successfully. Press ESC to exit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam")
                break
                
            detections = detect_and_classify(frame, face_cascade, model)
            counts = {'mask': 0, 'no_mask': 0}
            
            # Process detections and update counts
            processed_detections = []
            for coords, label, confidence in detections:
                processed_detections.append((coords, label))
                if label == 0:  # Mask
                    counts['mask'] += 1
                else:  # No Mask
                    counts['no_mask'] += 1
                    
            total = counts['mask'] + counts['no_mask']
            frame = visualize(frame, processed_detections)
            log_counts(counts, total)
            
            # Display counts on frame
            cv2.putText(frame, f"Mask: {counts['mask']} No Mask: {counts['no_mask']} Total: {total}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.imshow('Face Mask Detector', frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break
                
    except Exception as e:
        print(f"Error during detection: {str(e)}")
    finally:
        # Only release cap if it was successfully created
        if cap is not None:
            try:
                cap.release()
            except:
                pass  # Ignore errors during release
        cv2.destroyAllWindows()
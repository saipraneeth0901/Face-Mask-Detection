import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from PIL import Image
import tempfile
import os

# Function to load models
@st.cache_resource
def load_models():
    # Load face detector model
    prototxtPath = r"face_detector\deploy.prototxt"
    weightsPath = r"face_detector\res10_300x300_ssd_iter_140000.caffemodel"
    faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)
    
    # Load mask detector model
    maskNet = load_model("mask_detector.model")
    
    return faceNet, maskNet

def detect_and_predict_mask(frame, faceNet, maskNet):
    # grab the dimensions of the frame and then construct a blob
    # from it
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224),
        (104.0, 177.0, 123.0))

    # pass the blob through the network and obtain the face detections
    faceNet.setInput(blob)
    detections = faceNet.forward()

    # initialize our list of faces, their corresponding locations,
    # and the list of predictions from our face mask network
    faces = []
    locs = []
    preds = []

    # loop over the detections
    for i in range(0, detections.shape[2]):
        # extract the confidence (i.e., probability) associated with
        # the detection
        confidence = detections[0, 0, i, 2]

        # filter out weak detections by ensuring the confidence is
        # greater than the minimum confidence
        if confidence > 0.5:
            # compute the (x, y)-coordinates of the bounding box for
            # the object
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # ensure the bounding boxes fall within the dimensions of
            # the frame
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            # extract the face ROI, convert it from BGR to RGB channel
            # ordering, resize it to 224x224, and preprocess it
            face = frame[startY:endY, startX:endX]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            # add the face and bounding boxes to their respective
            # lists
            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # only make a predictions if at least one face was detected
    if len(faces) > 0:
        # for faster inference we'll make batch predictions on *all*
        # faces at the same time rather than one-by-one predictions
        # in the above `for` loop
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    # return a 2-tuple of the face locations and their corresponding
    # locations
    return (locs, preds)

def process_frame(frame, faceNet, maskNet):
    # detect faces in the frame and determine if they are wearing a
    # face mask or not
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)

    # Initialize counters
    mask_count = 0
    no_mask_count = 0

    # loop over the detected face locations and their corresponding
    # locations
    for (box, pred) in zip(locs, preds):
        # unpack the bounding box and predictions
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred

        # determine the class label and color we'll use to draw
        # the bounding box and text
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        
        # Update counters
        if label == "Mask":
            mask_count += 1
        else:
            no_mask_count += 1

        # include the probability in the label
        label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)

        # display the label and bounding box rectangle on the output
        # frame
        cv2.putText(frame, label, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # Display the counts on the frame
    total_count = mask_count + no_mask_count
    cv2.putText(frame, f"Total: {total_count} Mask: {mask_count} No Mask: {no_mask_count}", 
               (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
               
    return frame, mask_count, no_mask_count

def main():
    st.set_page_config(page_title="Face Mask Detection", layout="wide")
    st.title("Face Mask Detection System")
    
    # Load models
    with st.spinner("Loading models..."):
        faceNet, maskNet = load_models()
    
    # Create tabs for different options
    tab1, tab2 = st.tabs(["Live Camera Detection", "Image Upload Detection"])
    
    with tab1:
        st.header("Live Camera Detection")
        st.write("Click the button below to start live camera detection. Press 'q' in the OpenCV window to stop.")
        
        if st.button("Start Live Camera Detection"):
            st.write("Starting video stream...")
            
            # initialize the video stream
            vs = cv2.VideoCapture(0)
            
            if not vs.isOpened():
                st.error("Error: Could not open webcam")
                return
            
            st.write("Detecting faces and masks. Check the OpenCV window. Press 'q' to stop.")
            
            while True:
                ret, frame = vs.read()
                if not ret:
                    st.error("Error: Could not read frame from webcam")
                    break
                
                # Process the frame
                frame, mask_count, no_mask_count = process_frame(frame, faceNet, maskNet)
                
                # Display the frame
                cv2.imshow("Face Mask Detection - Live", frame)
                key = cv2.waitKey(1) & 0xFF
                
                # if the `q` key was pressed, break from the loop
                if key == ord("q"):
                    break
            
            # cleanup
            vs.release()
            cv2.destroyAllWindows()
            st.write("Live detection stopped.")
    
    with tab2:
        st.header("Image Upload Detection")
        st.write("Upload an image to detect face masks.")
        
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Convert the file to an opencv image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)
            
            if frame is not None:
                # Process the frame
                processed_frame, mask_count, no_mask_count = process_frame(frame, faceNet, maskNet)
                
                # Convert BGR to RGB for display
                processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Display the results
                st.image(processed_frame_rgb, caption="Processed Image", use_column_width=True)
                st.write(f"Total people detected: {mask_count + no_mask_count}")
                st.write(f"People with masks: {mask_count}")
                st.write(f"People without masks: {no_mask_count}")
            else:
                st.error("Error: Could not process the uploaded image")

if __name__ == "__main__":
    main()
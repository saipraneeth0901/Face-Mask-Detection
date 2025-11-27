import cv2

def visualize(frame, detections):
    for (x, y, w, h), label in detections:
        if label == 0:  # Mask
            color = (0, 255, 0)
            label_text = "Mask"
        else:
            color = (0, 0, 255)
            label_text = "No Mask"
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame
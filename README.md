# Face Mask Detection System

A real-time face mask detection system using computer vision and deep learning with a Streamlit web interface.

## Features

- Real-time face mask detection using webcam
- Image upload detection for static images
- Counting of people with and without masks
- User-friendly web interface built with Streamlit
- Pre-trained deep learning models

## Project Structure

```
Face Mask Detection/
├── app.py                 # Main Streamlit application
├── detect_mask_video.py   # Command-line detection script
├── face_detector/         # Face detection models
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── mask_detector.model    # Pre-trained mask detection model
├── requirements.txt       # Python dependencies
└── dataset/              # Training data (with_mask, without_mask)
```

## Requirements

- Python 3.7+
- OpenCV
- TensorFlow
- Streamlit
- NumPy
- imutils

## Installation

1. Clone the repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Web Interface (Recommended)
Run the Streamlit app:
```bash
streamlit run app.py
```

The web interface provides two options:
1. **Live Camera Detection** - Real-time detection using your webcam
2. **Image Upload Detection** - Upload an image for detection

### Command-line Interface
Run the command-line version:
```bash
python detect_mask_video.py
```

## How It Works

1. **Face Detection**: Uses a pre-trained Caffe model to detect faces in the image/video
2. **Mask Classification**: Uses a custom-trained MobileNetV2 model to classify if each detected face is wearing a mask
3. **Visualization**: Draws bounding boxes around faces with labels indicating mask status
4. **Counting**: Tracks and displays the number of people with and without masks

## Models

- **Face Detection**: Pre-trained Caffe model (deploy.prototxt, res10_300x300_ssd_iter_140000.caffemodel)
- **Mask Detection**: Custom-trained MobileNetV2 model (mask_detector.model)

## Dataset

The system was trained on a dataset containing images of people with and without face masks:
- `dataset/with_mask/` - Images of people wearing masks
- `dataset/without_mask/` - Images of people not wearing masks

## License

This project is for educational purposes only.
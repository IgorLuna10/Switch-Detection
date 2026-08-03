# Switch Detection

Switch Detection is a classification and identification system for Nintendo Switch, PS5, and Xbox game boxes. It uses a webcam, a classification model, and text recognition.

## Features

- **Object Detection**: Detects game boxes in a video stream using YOLO11.
- **Platform Classification**: Identifies the platform (Switch, PS5, Xbox) with a ResNet-18 model.
- **User Masking**: Blocks out hands and faces in the frame using MediaPipe to prevent text interference.
- **Text Recognition**: Reads titles from game boxes using EasyOCR.
- **Title Matching**: Matches recognized text against a JSON database using fuzzy string matching.
- **Telemetry Display**: Transmits data via UDP to a terminal interface.

## Project Structure

- `sensor_node.py`: Main script for camera input, model inference, and UDP transmission.
- `app_tui.py`: Terminal interface for data display.
- `yolo11n.pt`: Weights for box detection.
- `model/switch_box_classifier.pt`: Classifier weights.
- `config/game_correction.json`: Corrections list.

## Dependencies

- Python 3.10+
- Tesseract OCR
- OpenCV
- MediaPipe
- PyTorch
- EasyOCR
- Textual

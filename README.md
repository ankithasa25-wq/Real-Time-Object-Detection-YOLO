# Real-Time Object Detection Using YOLO

## Project Overview

This project implements a real-time object detection system using a laptop webcam and the YOLO object detection model.

The system captures live video, identifies objects, draws bounding boxes around detected objects, displays their class labels and confidence scores, and calculates the inference speed in FPS.

## Objectives

- Implement real-time object detection using YOLO.
- Detect and localise selected object classes.
- Display bounding boxes, class labels and confidence scores.
- Evaluate model performance using precision, recall and mAP.
- Measure inference speed and analyse hardware limitations.

## Technologies Used

- Python
- YOLO-World (Ultralytics)
- OpenCV
- PyTorch
- PyCharm

## Selected Object Classes

The current model uses text-based prompts for the following objects:

- Person
- Book
- Bottle
- Chair
- Laptop
- Cell phone
- Ballpoint pen
- Black ink pen
- Wristwatch
- Analog wristwatch
- Digital wristwatch

## Project Structure

```text
Real_Time_Object_Detection/
│
├── main.py
├── README.md
├── .gitignore
│
├── datasets/
│   └── coco8/
│
├── runs/
│   └── detect/
│       ├── val/
│       └── val-2/
│
├── weights/
│
└── yolov8s-worldv2.pt
```

Additional YOLO model files may also be present in the project directory.

## Installation

1. Install Python 3.12.
2. Install the required libraries:

```bash
pip install ultralytics opencv-python
```

3. Clone this repository:

```bash
git clone https://github.com/ankithasa25-wq/Real-Time-Object-Detection-YOLO.git
```

4. Open the project in PyCharm.

## How to Run

Execute the following command:

```bash
python main.py
```

The laptop webcam will open and start detecting objects.

Press **Q** to stop the detection window.

The YOLO-World model weights are downloaded automatically if they are not already available locally.

## Model Details

The current implementation uses the pretrained YOLO-World model:

`yolov8s-worldv2.pt`

YOLO-World supports open-vocabulary object detection, allowing the user to specify object categories through text prompts.

## Performance Measurement

The program calculates:

- Current inference FPS
- Average inference FPS
- Total number of processed frames

A previous YOLO-World run recorded:

- Total frames processed: 108
- Average inference FPS: 3.19

Performance depends on the computer's hardware and processing capabilities.

## Model Evaluation

The project includes COCO8 validation results generated during earlier experiments with YOLO11 Nano.

The evaluation outputs include:

- Precision curve
- Recall curve
- Precision-Recall curve
- F1 score curve
- Confusion matrix
- Normalised confusion matrix
- Actual validation labels
- Predicted validation results

**Note:** These earlier COCO8 evaluation results are separate from the current YOLO-World webcam implementation.

## Hardware

The project was tested on:

- Processor: Intel Core i7-13620H
- RAM: 16 GB
- GPU: CPU-based inference (no CUDA GPU available)

## Limitations

- Detection accuracy can vary depending on lighting, camera quality and object size.
- Small objects such as pens and wristwatches can be difficult to recognise.
- CPU-based inference can result in lower FPS.
- The current model uses pretrained weights and has not been fine-tuned on a custom dataset.

## Future Improvements

- Improve detection of small objects.
- Create a labelled custom dataset.
- Fine-tune YOLO using custom object images.
- Improve detection speed and accuracy.

## Author

Developed as an academic project on Real-Time Object Detection Using YOLO.

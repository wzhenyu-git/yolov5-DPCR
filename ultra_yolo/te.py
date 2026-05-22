from ultralytics import YOLO

from pathlib import Path
import pathlib
pathlib.PosixPath = pathlib.WindowsPath

# Load a model
model = YOLO("yolo11n.pt")  # load an official model
model = YOLO("yolov5s.pt")  # load a custom trained model

# Export the model
model.export(format="onnx", dynamic=False, simplify=True, opset=11)


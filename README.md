# Ultra YOLO for Digital PCR

This repository provides a lightweight YOLOv5-based detection framework and a complete digital PCR (dPCR) image analysis pipeline, including droplet detection, image stitching, preprocessing, and Poisson confidence interval calculation.

---

# Repository Structure

```bash
├── ultra_yolo/
├── DETECT_DPCR/
├── DPCR_IMAGE_Pre/
└── README.md
```
---

# The datasets used for training and testing are available at [Zenodo](https://doi.org/10.5281/zenodo.20339911).
---

# 1. `ultra_yolo/`

This folder is cloned and modified from the official YOLOv5 repository:

[https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)

It contains customized lightweight models for digital PCR droplet detection.

## Custom Models

Located in:

```bash
ultra_yolo/models/
```

### `yolov5_DPCR.yaml`

An ultra-lightweight YOLOv5 model specifically designed for digital PCR droplet detection.

Features:

* Reduced model complexity
* Faster inference speed
* Optimized for dense small circular targets
* Suitable for embedded or low-resource deployment

### `yolov5_4_Head.yaml`

A modified YOLOv5 architecture with an additional small-object detection head.

Features:

* Enhanced detection performance for tiny droplets
* Improved sensitivity for low-size targets
* Better performance under dense droplet distributions

### Other Model Files

All other files remain consistent with the official YOLOv5 implementation.

---

## YOLOv5 Training

Example training command:

```bash
python train.py \
    --img 640 \
    --batch 16 \
    --epochs 300 \
    --data data/dpcr.yaml \
    --cfg models/yolov5_DPCR.yaml \
    --weights yolov5s.pt \
    --name dpcr_train
```

For the 4-head model:

```bash
python train.py \
    --img 640 \
    --batch 16 \
    --epochs 300 \
    --data data/dpcr.yaml \
    --cfg models/yolov5_4_Head.yaml \
    --weights yolov5s.pt \
    --name dpcr_4head
```

---

## YOLOv5 Inference / Testing

Single image inference:

```bash
python detect.py \
    --weights runs/train/dpcr_train/weights/best.pt \
    --img 640 \
    --source test.jpg
```

Folder inference:

```bash
python detect.py \
    --weights runs/train/dpcr_train/weights/best.pt \
    --img 640 \
    --source ./images/
```

Validation:

```bash
python val.py \
    --weights runs/train/dpcr_train/weights/best.pt \
    --data data/dpcr.yaml \
    --img 640
```

---

# 2. `DETECT_DPCR/`

This folder contains the complete digital PCR inference and image stitching pipeline.

---

## `D_PCR_DETECT_ALL.py`

Full-image digital PCR inference script.

Functions:

* Integrated graphical file selection window
* Automatically selects image folders
* Performs full-image droplet detection
* Outputs digital PCR quantitative analysis results automatically

Usage:

```bash
python D_PCR_DETECT_ALL.py
```

---

## `Template_conbie_fusion.py`

Template-matching-based droplet image stitching script.

Functions:

* Integrated graphical file selection window
* Automatically selects image folders
* Performs image stitching and fusion automatically
* Suitable for large-field digital PCR image reconstruction

Usage:

```bash
python Template_conbie_fusion.py
```

---

# 3. `DPCR_IMAGE_Pre/`

This folder contains preprocessing utilities for digital PCR image datasets.

---

## `detect_train.py`

Preliminary droplet detection using the Hough Circle Transform algorithm.

Functions:

* Detects droplets automatically
* Generates YOLO-format label files
* Provides initial annotations for training datasets

---

## `yolo_label_to_labme.py`

Converts YOLO-format labels into LabelMe-compatible JSON annotation files.

Functions:

* Supports manual annotation correction and review
* Simplifies annotation refinement workflow

Related tool:

[https://github.com/wkentaro/labelme](https://github.com/wkentaro/labelme)

---

## `img_split.py`

Image preprocessing and segmentation script.

Functions:

* Splits raw digital PCR images
* Generates smaller sub-images for training or inference
* Improves processing efficiency for ultra-large images

---

## `proportion_cnf_0.95.py`

Poisson confidence interval calculation script for digital PCR quantification.

Functions:

* Calculates Poisson-based confidence intervals
* Supports 95% confidence interval estimation
* Suitable for absolute quantification analysis in dPCR

---

# Environment Requirements

Recommended environment:

```bash
Python >= 3.8
PyTorch >= 1.10
CUDA >= 11.0
OpenCV
NumPy
Tkinter
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Citation

If you use this repository in your research, please cite the related work appropriately.

---

# Acknowledgments

This project is partially based on:

* [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
* [https://github.com/wkentaro/labelme](https://github.com/wkentaro/labelme)

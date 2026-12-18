# Image Segmentation with U-Net

Semantic segmentation with a U-Net built in TensorFlow/Keras, trained on
COCO-style annotated images.

## Problem

Binary semantic segmentation: predict a pixel-level mask separating target
objects (cake, cat, dog, person) from background.

## Data

COCO-format dataset (`train-300` / `validation-300` splits, images + `labels.json`
polygon annotations). Polygons are converted to masks with pycocotools
(`annToMask`) and all target classes merged into one binary mask
(object = 1, background = 0). Images and masks are resized to 128×128
(nearest-neighbour for masks) and image values normalised.

## Approach

U-Net architecture:

- **Encoder:** pairs of 3×3 ReLU convolutions at 64 → 128 → 256 filters, each
  followed by 2×2 max-pooling; 512-filter bottleneck
- **Decoder:** 2×2 transposed convolutions upsampling back through 256 → 128 → 64
  filters, concatenating the matching encoder feature maps (skip connections),
  each followed by two 3×3 ReLU convolutions
- **Output:** 1×1 convolution, single channel, sigmoid activation

Training: Adam optimiser, binary cross-entropy loss, accuracy and MeanIoU
metrics, 10 epochs. Augmentation explored: horizontal/vertical flips and
90° rotation.

Tools: TensorFlow/Keras, pycocotools, scikit-image, Pillow, NumPy, Matplotlib.

## Results

Evaluation is set up with accuracy and MeanIoU (2 classes) and training-history
plots for loss/accuracy. Saved notebook outputs do not include a completed
training run, so no IoU/Dice score is claimed here.

## How to run

Open `segmentation.ipynb` in Google Colab/Jupyter. Place the dataset archive at
`/content/drive/MyDrive/RM_Segmentation_Assignment_dataset.zip` (or adjust the
paths), install dependencies (`tensorflow`, `pycocotools`, `scikit-image`,
`keras-cv`, `scikit-learn`) and run all cells.

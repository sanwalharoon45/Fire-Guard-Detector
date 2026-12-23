# Dataset + YOLO Training Guide (simple steps)

The system already works with its built-in OpenCV engine. This guide adds
the trained **YOLO** engine for much better accuracy — the main AI part
for your FYP report/viva.

## 1. Download a fire & smoke dataset (Kaggle, YOLO format)

Pick ONE (free Kaggle account needed). Recommended first choices:

1. **Smoke-Fire-Detection-YOLO** (based on the D-Fire dataset, ~21,000 images,
   classes `0=smoke, 1=fire`)
   https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
2. **Fire & Smoke Detection – Cleaned** (YOLO format, train/valid/test split,
   classes `0=fire, 1=smoke`)
   https://www.kaggle.com/datasets/moujibboughdiri/fire-data-2
3. **Home fire dataset** (indoor fires, ~6,500 images, flame/smoke)
   https://www.kaggle.com/datasets/pengbo00/home-fire-dataset
4. **Forest Fire** (D-Fire copy)
   https://www.kaggle.com/datasets/datascientist97/forest-fire

> ⚠️ Class order differs between datasets! D-Fire based sets use
> `smoke=0, fire=1`; others use `fire=0, smoke=1`. Always check the
> dataset page / its `data.yaml`, and put the SAME order in
> `dataset/data.yaml` here. FireGuard reads class **names**, so either
> order works in the app after training — but training labels must match.

## 2. Put the dataset in place

Unzip the download so you have, for example:

```
dataset/fire-smoke/train/images + labels
dataset/fire-smoke/valid/images + labels     (some sets call it "val")
dataset/fire-smoke/test/images  + labels
```

Then edit `dataset/data.yaml` in this project: fix `path`, `train`,
`val` folder names, and `names` order to match your dataset.

## 3. Install YOLO tools

```bash
pip install -r requirements-yolo.txt
```

(This installs Ultralytics + PyTorch — a large download. A GPU helps a
lot but CPU training works for a small run; or use free Google Colab GPU:
upload the dataset + this project, run the same train command there,
download `best.pt`.)

## 4. Train

```bash
python tools/train_yolo.py --data dataset/data.yaml --epochs 50
```

Options: `--model yolov8s.pt` (more accurate, slower than default
`yolov8n.pt`), `--imgsz 640`, `--batch 16` (lower batch if out of memory).

When training finishes, the script automatically copies the best weights
to `models/best.pt`.

## 5. Use the trained model

```bash
python app.py
```

Dashboard should now say **Engine: YOLO**. Test again with
`samples/sample_fire.jpg`, your webcam, and real fire/smoke photos/videos
from the dataset test split.

## 6. Numbers for your report

Ultralytics prints precision / recall / mAP50 at the end of training and
saves graphs in `runs/detect/fire-smoke/` (confusion matrix, PR curve,
results.png). Put those in your FYP report, and compare against the
OpenCV fallback engine on the same test images — that comparison table
is strong viva material.

## Tips

- 50 epochs on ~20k images: use Colab/Kaggle GPU if your laptop has no GPU.
- Keep some "hard negative" images (sunset, orange lights, fog, steam)
  in training to reduce false alarms.
- Never present this as a replacement for certified fire alarms.

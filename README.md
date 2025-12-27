# Face Recognition Evaluation and Fine-Tuning

## Overview
This project evaluates and fine-tunes a pretrained FaceNet model on a low-quality facial image dataset. The focus is on maintaining strict experimental integrity while analyzing real-world performance.

## Environment Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt


Dataset Structure

    data/
    ├── train/
    │   ├── ananthu/
    │   ├── firoz/
    │   └── ...
    ├── eval/
    │   ├── suresh/
    │   └── thomas/

Baseline Evaluation
    python evaluate.py

Results are saved to:
    outputs/baseline/

Fine-Tuning
    python train.py

Fine-tuned model saved to:
    outputs/finetuned/facenet_finetuned.pth

Post Fine-Tuning Evaluation
    python evaluate.py

Fine-tuned results saved to:
    outputs/finetuned/




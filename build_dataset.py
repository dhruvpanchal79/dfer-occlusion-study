"""Build the HDF5 files used by the training scripts.

Input : datasets/KMU-FED/<anger|disgust|fear|happy|sadness|surprise>/*
Output: datasets/KMUMTCN/<class>/*.png        (MTCNN face crops, 224x224)
        KMUtada/baseline.h5                   (clean)
        KMUtada/occluded.h5                   (25% eye, 25% mouth per class)
        KMUtada/mtcnnkmunew.h5                (copy of baseline, for mainKMU.py)

Not part of the original repository: written to fill the missing step.
"""
import os
import shutil
import sys

import h5py
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extension'))
from occlusion import apply_eye_occlusion, apply_mouth_occlusion

CLASSES = ['anger', 'disgust', 'fear', 'happy', 'sadness', 'surprise']
RAW, CROPS, OUT = 'datasets/KMU-FED', 'datasets/KMUMTCN', 'KMUtada'

detector = MTCNN(select_largest=True, device='cpu')
rng = np.random.default_rng(42)
clean, occluded, labels, missed = [], [], [], []

for label, name in enumerate(CLASSES):
    folder = os.path.join(RAW, name)
    if not os.path.isdir(folder):
        sys.exit(f'Missing folder: {folder}')
    os.makedirs(os.path.join(CROPS, name), exist_ok=True)
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))
    if not files:
        sys.exit(f'No images in {folder}')

    images = []
    for f in files:
        img = Image.open(os.path.join(folder, f)).convert('RGB')
        boxes, _ = detector.detect(img)
        if boxes is None:
            missed.append(f'{name}/{f}')
        else:
            x1, y1, x2, y2 = boxes[0]
            img = img.crop((max(0, x1), max(0, y1), min(img.width, x2), min(img.height, y2)))
        img = img.resize((224, 224))
        img.save(os.path.join(CROPS, name, os.path.splitext(f)[0] + '.png'))
        images.append(np.array(img, dtype=np.uint8))

    order = rng.permutation(len(images))
    quarter = len(images) // 4
    eye, mouth = set(order[:quarter]), set(order[quarter:2 * quarter])
    for i, img in enumerate(images):
        clean.append(img)
        labels.append(label)
        if i in eye:
            occluded.append(apply_eye_occlusion(img))
        elif i in mouth:
            occluded.append(apply_mouth_occlusion(img))
        else:
            occluded.append(img)
    print(f'{name}: {len(images)} images')

os.makedirs(OUT, exist_ok=True)
for filename, data in [('baseline.h5', clean), ('occluded.h5', occluded)]:
    with h5py.File(os.path.join(OUT, filename), 'w') as h:
        h.create_dataset('data_pixel', data=np.stack(data), dtype='uint8')
        h.create_dataset('data_label', data=np.array(labels), dtype='int64')
shutil.copy(os.path.join(OUT, 'baseline.h5'), os.path.join(OUT, 'mtcnnkmunew.h5'))

print(f'Total: {len(labels)} images. No face found in {len(missed)} (full image used).')
for m in missed[:20]:
    print('  ', m)

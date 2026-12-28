"""Download KMU-FED from Kaggle and sort it into datasets/KMU-FED/<class>/."""
import hashlib
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

WORDS = {'anger': 'anger', 'angry': 'anger', 'an': 'anger',
         'disgust': 'disgust', 'di': 'disgust',
         'fear': 'fear', 'fe': 'fear',
         'happy': 'happy', 'happiness': 'happy', 'ha': 'happy',
         'sadness': 'sadness', 'sad': 'sadness', 'sa': 'sadness',
         'surprise': 'surprise', 'surprised': 'surprise', 'su': 'surprise'}
CLASSES = ['anger', 'disgust', 'fear', 'happy', 'sadness', 'surprise']
DEST = Path(__file__).resolve().parent / 'datasets' / 'KMU-FED'


def emotion_of(rel):
    """Use the folder names first (closest first), then the file name."""
    for part in reversed(rel.parts[:-1]):
        if part.lower() in WORDS:
            return WORDS[part.lower()]
    found = {WORDS[t] for t in re.split(r'[^a-z]+', rel.stem.lower()) if t in WORDS}
    return found.pop() if len(found) == 1 else None


def main():
    if len(sys.argv) > 1:          # optional: path to an already downloaded copy
        src = Path(sys.argv[1])
    else:
        import kagglehub
        src = Path(kagglehub.dataset_download('kenshiro013/kmu-fed'))
    print('Path to dataset files:', src)

    images = sorted(p for p in src.rglob('*')
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
    matched, unmatched, seen = [], [], set()
    for p in images:
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:         # skip exact duplicates
            continue
        seen.add(digest)
        label = emotion_of(p.relative_to(src))
        if label:
            matched.append((p, label))
        else:
            unmatched.append(p.relative_to(src))

    counts = Counter(label for _, label in matched)
    if unmatched or any(counts[c] == 0 for c in CLASSES):
        print(f'Could not sort this layout. Images: {len(images)}, unlabelled: {len(unmatched)}')
        print('Counts:', dict(counts))
        print('Examples:', *[str(p) for p in (unmatched or [i.relative_to(src) for i in images])[:15]], sep='\n  ')
        sys.exit(1)

    for c in CLASSES:
        shutil.rmtree(DEST / c, ignore_errors=True)
        (DEST / c).mkdir(parents=True)
    for p, label in matched:
        target = DEST / label / p.name
        n = 1
        while target.exists():
            target = DEST / label / f'{p.stem}_{n}{p.suffix}'
            n += 1
        shutil.copy(p, target)

    print('Counts:', {c: counts[c] for c in CLASSES}, 'Total:', len(matched))
    if len(matched) != 1106:
        print('Note: KMU-FED is reported to have 1106 images; check this copy.')


if __name__ == '__main__':
    main()

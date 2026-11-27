"""Do an RTX mesh render and a Warp volume render of the same view cover the same pixels?
    python samples/silhouette_check.py <label> <rtx image> <volume image> [<label> <rtx image> <volume image> ...]
Silhouette = pixels differing from the corner background by more than 18 grey levels. Prints the overlap (IoU) as
rendered and the best overlap over whole-pixel shifts of the volume image (|shift| <= 12 px)."""
import sys

import numpy as np
from PIL import Image


def sil(f):
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    return np.abs(a - np.median(a[:30, :30].reshape(-1, 3), 0)).max(2) > 18


for k in range(1, len(sys.argv) - 2, 3):
    label, A, B = sys.argv[k], sil(sys.argv[k + 1]), sil(sys.argv[k + 2])
    iou = lambda b: (A & b).sum() / max(1, (A | b).sum())
    best = max(((iou(np.roll(np.roll(B, dy, 0), dx, 1)), dy, dx) for dy in range(-12, 13) for dx in range(-12, 13)))
    print(f"[i4c] silhouette {label}: IoU as rendered {iou(B):.4f}; best {best[0]:.4f} at shift (rows, cols) = ({best[1]}, {best[2]}) px; "
          f"mesh pixels {int(A.sum())}, volume pixels {int(B.sum())}")

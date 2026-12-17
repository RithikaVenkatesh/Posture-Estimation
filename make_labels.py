"""python make_labels.py input.mp4
Creates:  label_frames/   one picture per sampled frame (boxes + IDs, no predictions)
          label_crops/    one small picture per box, named by its row number
          labels.csv      one row per box; you fill in the 'true' column
Pictures show NO predictions, so your labels are unbiased."""
import os, sys
import cv2
import pandas as pd

STEP = 15   # label every 15th frame (use 10 if you end up with fewer than 200 boxes)

if os.path.exists("labels.csv"):
    sys.exit("labels.csv already exists. Rename it first so your work is not lost.")
pred = pd.read_csv("predictions.csv")
cap = cv2.VideoCapture(sys.argv[1])
os.makedirs("label_frames", exist_ok=True)
os.makedirs("label_crops", exist_ok=True)
rows, n = [], 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if n % STEP == 0:
        H, W = frame.shape[:2]
        scale = max(H, W) / 1000
        raw = frame.copy()
        for r in pred[pred.frame == n].itertuples():
            row = len(rows) + 1
            cv2.rectangle(frame, (r.x1, r.y1), (r.x2, r.y2), (0, 255, 0), max(2, int(2 * scale)))
            cv2.putText(frame, f"row{row} ID{r.id}", (r.x1, max(r.y1 - 8, int(30 * scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 0, 255), max(2, int(2 * scale)))
            pad = 20
            crop = raw[max(r.y1 - pad, 0):min(r.y2 + pad, H), max(r.x1 - pad, 0):min(r.x2 + pad, W)]
            if crop.size:
                cv2.imwrite(f"label_crops/row{row:04d}_frame{n}_ID{r.id}.jpg", crop)
            rows.append([row, n, r.id, r.x1, r.y1, r.x2, r.y2, ""])
        cv2.imwrite(f"label_frames/{n:05d}.jpg", frame)
    n += 1
pd.DataFrame(rows, columns=["row", "frame", "id", "x1", "y1", "x2", "y2", "true"]).to_csv("labels.csv", index=False)
print(len(rows), "boxes to label")

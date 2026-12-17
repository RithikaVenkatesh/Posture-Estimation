"""python run.py input.mp4 [tag]  ->  output[_tag].mp4 and predictions[_tag].csv"""
import csv, sys, time, platform
from collections import Counter, defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO
from posture import classify

SMOOTH = 7   # frames used for majority voting
WALK = 0.05  # how much the knees must alternate to count as walking


def hidden_legs(label, conf, kp, box, frame_h, last, frame_no, max_age):
    """Legs not found. Memory first, then: legs cut by the frame edge -> trust the
    rules; box ends well above the edge -> something (desk, chair) hides the legs."""
    visible = any(min(kp[h, 2], kp[k, 2]) >= 0.4 for h, k in ((11, 13), (12, 14)))
    if label in ("Unknown", "Lying down") or visible:
        return label, conf, visible
    recent = last and frame_no - last[1] <= max_age
    if label == "Bending":
        if recent and last[0] == "Standing":       # was standing a moment ago
            return label, conf, visible
    elif recent:                                   # legs were seen recently
        return last[0], round(conf * 0.8, 2), visible
    near_bottom = box[3] >= 0.96 * frame_h         # feet probably out of frame
    if near_bottom:
        return label, conf, visible
    return "Sitting", 0.3, visible                 # legs hidden by furniture


def is_walking(steps, kp):
    """While walking, one knee is higher than the other in turn."""
    if min(kp[i, 2] for i in (5, 6, 11, 12, 13, 14)) < 0.4:
        return False
    torso = abs((kp[11, 1] + kp[12, 1]) - (kp[5, 1] + kp[6, 1])) / 2 + 1e-6
    steps.append((kp[13, 1] - kp[14, 1]) / torso)
    return len(steps) >= 12 and float(np.std(steps)) > WALK

src = sys.argv[1]
# optional 2nd argument: a tag, so test runs do not overwrite each other
tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
OUT_VIDEO, OUT_CSV = f"output{tag}.mp4", f"predictions{tag}.csv"
model = YOLO("yolo11n-pose.pt")          # downloads automatically
cap = cv2.VideoCapture(src)
assert cap.isOpened(), f"Cannot open {src}"
fps = cap.get(cv2.CAP_PROP_FPS)
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
out = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

history = defaultdict(lambda: deque(maxlen=SMOOTH))
knee_steps = defaultdict(lambda: deque(maxlen=25))
last_seen = {}                     # id -> (label, frame) with legs visible
rows, frame_no, start = [], 0, time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.track(frame, persist=True, verbose=False, conf=0.35)[0]
    canvas = res.plot(boxes=False)       # draws the skeletons
    if res.boxes is not None and len(res.boxes):
        boxes = res.boxes.xyxy.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy()
        ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [-1] * len(boxes)
        for box, kp, pid in zip(boxes, kps, ids):
            x1, y1, x2, y2 = map(int, box)
            label, conf = classify(kp, y2 - y1)
            label, conf, legs_ok = hidden_legs(label, conf, kp, (x1, y1, x2, y2), size[1],
                                               last_seen.get(pid) if pid != -1 else None,
                                               frame_no, 3 * fps)
            if legs_ok and pid != -1 and label != "Unknown":
                last_seen[pid] = (label, frame_no)
            if pid != -1:
                history[pid].append((label, conf))
                label = Counter(l for l, _ in history[pid]).most_common(1)[0][0]
                same = [c for l, c in history[pid] if l == label]
                conf = round(sum(same) / len(same), 2)
            # display only: the assignment counts walking as Standing
            text = label
            if pid != -1 and is_walking(knee_steps[pid], kp) and label == "Standing":
                text = "Standing (walking)"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(canvas, f"ID{pid} {text} {conf:.2f}", (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            rows.append([frame_no, pid, x1, y1, x2, y2, label, conf])
    out.write(canvas)
    frame_no += 1

cap.release()
out.release()
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "id", "x1", "y1", "x2", "y2", "label", "conf"])
    w.writerows(rows)
elapsed = time.time() - start
print(f"Saved {OUT_VIDEO} and {OUT_CSV}")
print(f"{frame_no} frames, {frame_no / elapsed:.1f} FPS on {platform.processor() or platform.machine()}")

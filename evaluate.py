"""python evaluate.py
Fill the 'true' column of labels.csv with:
  st=Standing si=Sitting ly=Lying be=Bending sq=Squatting un=Unknown
  skip = transition frame     fp = box is not a person
For a person with NO box, add a row: frame,missed,0,0,0,0,<label>
Each labelled box is matched to the prediction with the largest overlap (IoU >= 0.5)
in the same frame. A labelled person with no such prediction counts as a missed detection."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

IOU_MIN = 0.5
names = {"st": "Standing", "si": "Sitting", "ly": "Lying down",
         "be": "Bending", "sq": "Squatting", "un": "Unknown"}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


lab = pd.read_csv("labels.csv", sep=None, engine="python", dtype=str)   # finds , or ;
lab.columns = [str(c).strip().lower().lstrip("\ufeff") for c in lab.columns]
if "true" not in lab.columns:
    raise SystemExit(f"labels.csv has no 'true' column. Columns found: {list(lab.columns)}\n"
                     "Rename your label column to exactly: true")
for c in ("frame", "x1", "y1", "x2", "y2"):
    lab[c] = pd.to_numeric(lab[c], errors="coerce")
lab = lab.dropna(subset=["frame"])          # ignore blank lines at the bottom
lab["id"] = lab["id"].astype(str).str.replace(r"\.0$", "", regex=True)
pred = pd.read_csv("predictions.csv", dtype={"id": str})
lab["true"] = lab["true"].fillna("").str.strip().str.lower()

bad = lab[~lab["true"].isin(list(names) + ["skip", "fp"])]
if len(bad):
    raise SystemExit(f"Empty or wrong codes in labels.csv:\n{bad.head(10)}")

missed = int((lab.id == "missed").sum())
false_boxes = int((lab["true"] == "fp").sum())
skipped = int((lab["true"] == "skip").sum())
y_true, y_pred, lost = [], [], 0
for r in lab[(lab.id != "missed") & ~lab["true"].isin(["skip", "fp"])].itertuples():
    cands = pred[pred.frame == r.frame]
    best, best_iou = None, 0
    for p in cands.itertuples():
        v = iou((r.x1, r.y1, r.x2, r.y2), (p.x1, p.y1, p.x2, p.y2))
        if v > best_iou:
            best, best_iou = p, v
    if best is None or best_iou < IOU_MIN:
        lost += 1          # the detector no longer has a box for this person
    else:
        y_true.append(names[r.true])
        y_pred.append(best.label)

order = [c for c in names.values() if c in set(y_true) | set(y_pred)]
print("Person-instances evaluated:", len(y_true))
print("Skipped as transitions:", skipped, "| Boxes that were not people:", false_boxes)
print("Missed detections (no box):", missed + lost, f"(of which {lost} labelled boxes lost their prediction)")
print(f"Unknown rate: {sum(p == 'Unknown' for p in y_pred) / max(len(y_pred), 1):.1%}")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
print(classification_report(y_true, y_pred, labels=order, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=order, xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

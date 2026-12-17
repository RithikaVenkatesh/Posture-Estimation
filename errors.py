import pandas as pd
FPS = 30
names = {"st": "Standing", "si": "Sitting", "ly": "Lying down", "be": "Bending", "sq": "Squatting", "un": "Unknown"}
lab = pd.read_csv("labels.csv", sep=None, engine="python", dtype=str)
lab.columns = [c.strip().lower() for c in lab.columns]
for c in ("frame", "x1", "y1", "x2", "y2"):
    lab[c] = pd.to_numeric(lab[c])
lab["true"] = lab["true"].fillna("").str.strip().str.lower()
pred = pd.read_csv("predictions.csv")

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0

rows = []
for r in lab[lab["true"].isin(names)].itertuples():
    best, bi = None, 0
    for p in pred[pred.frame == r.frame].itertuples():
        v = iou((r.x1, r.y1, r.x2, r.y2), (p.x1, p.y1, p.x2, p.y2))
        if v > bi: best, bi = p, v
    if best is not None and bi >= 0.5:
        rows.append((int(r.frame), round(r.frame / FPS, 1), r.id, names[r.true], best.label, best.conf))
df = pd.DataFrame(rows, columns=["frame", "second", "id", "true", "predicted", "conf"])
print(pd.crosstab(df["true"], df["predicted"]))
print()
print(df[df["true"] != df["predicted"]].sort_values("frame").to_string(index=False))

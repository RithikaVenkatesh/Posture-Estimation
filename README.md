# Posture estimation of people in video

Detects every person, estimates body keypoints (pretrained YOLO11n-pose) and classifies posture
(Standing, Sitting, Lying down, Bending, Squatting, Unknown) with rules I wrote in `posture.py`.
No ready-made posture or action-recognition model is used, and nothing was trained.
Short report: see `REPORT.md`.

## Reproduce the output video
    pip install -r requirements.txt
    python run.py input.mp4

This writes `output.mp4` (box, skeleton, posture label and confidence on every frame, same resolution and
frame rate as the input) and `predictions.csv` (frame, id, box, label, confidence).
On Google Colab: upload the repository files and `input.mp4`, then run the two lines above.
Speed: 4.6 FPS on Google Colab (x86_64, [CPU]), measured on the 1250-frame video.

## Videos (too large for GitHub)
- Input video (`input.mp4`, 41.6 s, 1920x1080, 30 fps): [GOOGLE DRIVE LINK - "https://drive.google.com/file/d/1_8AWQePuTSgyGTfHp72ezKakjMzIkH_7/view?usp=sharing"]
- Output video with predictions (`output_final.mp4`): [GOOGLE DRIVE LINK - "https://drive.google.com/file/d/11iiis2BOq3MxJXplyfiTv6wiaQCLECtY/view?usp=sharing"]
- 

`input.mp4` is 3 clips joined in this order:

| # | Clip | Source link | Licence |
|---|------|-------------|---------|
| 1 | Park crowd | pexels | https://www.pexels.com/license/ |
| 2 | Yoga / forward bend | pexels | https://www.pexels.com/license/ |
| 3 | Gym squats (rear view) | pexels | https://www.pexels.com/license/ |

Postures in the video: Standing, Sitting, Bending, Squatting (Lying down is not in it).
Several people are visible together in the park clip.
Hard conditions: partial occlusion (crowd), non-front-on cameras (rear view in the gym clip, side view in
the yoga clip), people at very different distances (park clip).

## Evaluate
    python evaluate.py     # accuracy, per-class precision/recall/F1, confusion matrix (confusion_matrix.png)
    python errors.py       # every wrong prediction with its time in the video

`labels.csv` holds my hand labels: 279 person-instances, every 15th frame, no transition frames excluded.
Codes: st=Standing, si=Sitting, ly=Lying down, be=Bending, sq=Squatting, un=Unknown, skip=transition, fp=not a person.
`results.txt` has the printed metrics.

How the labels were made: `make_labels.py input.mp4` samples every 15th frame and creates `labels.csv` plus
cropped pictures. I filled in the `true` column by hand in Google Sheets, following the assignment's posture
definitions and without looking at the predictions. The final `labels.csv` is included, so the labelling does not
need to be repeated (the script refuses to overwrite an existing `labels.csv`).

`python test.py` checks the rules on made-up skeletons.

## Files
`posture.py` rules | `run.py` pipeline | `make_labels.py`, `evaluate.py`, `errors.py` evaluation | `test.py` rule checks |
`labels.csv`, `predictions.csv`, `results.txt`, `confusion_matrix.png` results | `REPORT.md` short report

## Credits
- Ultralytics YOLO11n-pose (AGPL-3.0): https://github.com/ultralytics/ultralytics
- Clip sources: see the table above.
- AI tools used: see the end of `REPORT.md`.

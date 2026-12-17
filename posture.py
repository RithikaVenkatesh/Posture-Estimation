"""Posture rules. Input: 17 COCO keypoints (x, y, score). Output: (label, confidence).
Image coordinates: y grows DOWNWARD."""
import numpy as np

SHOULDERS, HIPS = (5, 6), (11, 12)
LEGS = ((11, 13, 15), (12, 14, 16))          # (hip, knee, ankle) left, right
MIN_KP = 0.4          # ignore keypoints the model is unsure about
MIN_HEIGHT = 80       # pixels, from the assignment
LEAN = 45             # torso tilt (degrees) for bending / lying
BENT_KNEE = 125       # knee angle below this = bent
BENT_THIGH = 50       # thigh tilt above this = bent
SHORT_THIGH = 0.55    # thigh/torso ratio; thigh pointing at the camera looks short
LOW_HIP = 0.35        # (hip-to-ankle height)/(leg length) below this = squat
FEET_UNDER = 0.5      # side view: |ankle x - hip x| / thigh length below this = squat

WIDE_KNEES = 1.5      # front/rear view: knee gap / hip gap above this = knees pushed out


def wide_squat(kp, torso_len):
    """Deep squat seen from front or back: knees spread, hips below knees, feet well below hips."""
    if kp[[11, 12, 13, 14, 15, 16], 2].min() < MIN_KP:
        return False
    hip_y, knee_y, ankle_y = (kp[[a, a + 1], 1].mean() for a in (11, 13, 15))
    spread = abs(kp[13, 0] - kp[14, 0]) / (abs(kp[11, 0] - kp[12, 0]) + 1e-6)
    return (spread > WIDE_KNEES
            and (hip_y - knee_y) / torso_len > 0.05
            and (ankle_y - hip_y) / torso_len > 0.25)


def tilt(a, b):
    """Angle between the line a->b and the vertical, 0..180 degrees (0 = straight down)."""
    d = b - a
    return float(np.degrees(np.arctan2(abs(d[0]), d[1])))


def angle(a, b, c):
    """Angle at point b, in degrees (180 = straight)."""
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def mid(kp, ids):
    pts = [kp[i, :2] for i in ids if kp[i, 2] >= MIN_KP]
    return np.mean(pts, axis=0) if pts else None


def score(kp_conf, margin, scale):
    """Keypoint quality x how far we are from the deciding threshold."""
    certainty = 0.5 + 0.5 * min(abs(margin) / scale, 1.0)
    return round(float(kp_conf * certainty), 2)


def classify(kp, box_height):
    if box_height < MIN_HEIGHT and (kp[:, 2] >= MIN_KP).sum() < 17:
        # small AND incomplete. A lying person has a low box but visible joints.
        return "Unknown", 0.0
    shoulder, hip = mid(kp, SHOULDERS), mid(kp, HIPS)
    if shoulder is None or hip is None:
        return "Unknown", 0.0

    torso = tilt(hip, shoulder)
    torso = 180 - torso               # 0 = upright, 90 = horizontal
    torso_len = np.linalg.norm(shoulder - hip) + 1e-6
    conf = float(np.mean(kp[list(SHOULDERS + HIPS), 2]))

    legs = []
    for h, k, a in LEGS:
        if min(kp[h, 2], kp[k, 2], kp[a, 2]) >= MIN_KP:
            H, K, A = kp[h, :2], kp[k, :2], kp[a, :2]
            thigh, shin = np.linalg.norm(K - H), np.linalg.norm(A - K)
            legs.append(dict(
                knee=angle(H, K, A),
                thigh_tilt=tilt(H, K),
                leg_tilt=tilt(H, A),
                thigh_ratio=thigh / torso_len,
                feet_offset=abs(A[0] - H[0]) / (thigh + 1e-6),
                hip_height=(A[1] - H[1]) / (thigh + shin + 1e-6),
                conf=float(np.mean(kp[[h, k, a], 2])),
            ))

    if not legs:   # ankles hidden or out of frame: judge from torso and thighs
        if torso >= LEAN:
            return "Bending", round(conf * 0.4, 2)
        thighs = [tilt(kp[h, :2], kp[k, :2]) for h, k, _ in LEGS
                  if min(kp[h, 2], kp[k, 2]) >= MIN_KP]
        if thighs and min(thighs) > BENT_THIGH:
            return "Sitting", round(conf * 0.5, 2)
        # no sign of a bent leg: upright people are most often standing
        return "Standing", round(conf * (0.6 if thighs else 0.4), 2)

    if torso < LEAN and wide_squat(kp, torso_len):
        return "Squatting", score(conf, 0.2, 0.3)

    # use the straighter leg, so a walking person is not called squatting
    leg = max(legs, key=lambda l: l["knee"])
    conf = (conf + leg["conf"]) / 2

    # Lying: torso near horizontal and legs not underneath the body
    if torso > LEAN and leg["leg_tilt"] > LEAN:
        deeply_bent = leg["knee"] < 80
        if not deeply_bent:
            return "Lying down", score(conf, torso - LEAN, 30)

    short_thigh = leg["thigh_ratio"] < SHORT_THIGH and torso < LEAN
    bent = leg["knee"] < BENT_KNEE or leg["thigh_tilt"] > BENT_THIGH or short_thigh

    if bent:
        # side view squat: thighs tipped far over, but feet still under the hips
        # (on a chair the feet are usually out in front, about a thigh length away)
        if leg["thigh_tilt"] > BENT_THIGH and leg["feet_offset"] < FEET_UNDER:
            return "Squatting", score(conf, FEET_UNDER - leg["feet_offset"], 0.3)
        if leg["hip_height"] < LOW_HIP:
            return "Squatting", score(conf, LOW_HIP - leg["hip_height"], 0.2)
        return "Sitting", score(conf, leg["hip_height"] - LOW_HIP, 0.2)

    if torso >= LEAN:
        return "Bending", score(conf, torso - LEAN, 25)
    return "Standing", score(conf, LEAN - torso, 25)

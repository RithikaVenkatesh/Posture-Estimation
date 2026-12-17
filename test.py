import numpy as np
from posture import classify

def person(sh, hip, knee, ankle):
    kp = np.zeros((17, 3))
    for ids, p in (((5, 6), sh), ((11, 12), hip), ((13, 14), knee), ((15, 16), ankle)):
        for i in ids:
            kp[i] = (*p, 0.9)
    return kp

cases = {
    "Standing": person((100, 100), (100, 200), (100, 300), (100, 400)),
    "Sitting": person((100, 100), (100, 200), (190, 205), (195, 300)),
    "Lying down": person((100, 300), (200, 305), (300, 305), (400, 305)),
    "Bending": person((190, 210), (100, 200), (105, 300), (100, 400)),
    "Squatting": person((140, 250), (100, 340), (180, 310), (120, 400)),
}
for want, kp in cases.items():
    got = classify(kp, 300)
    print(f"{want:11} -> {got}")

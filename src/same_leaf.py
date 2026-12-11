"""Same-leaf detection with ORB keypoints + RANSAC homography (OpenCV).
Two photos of the same physical leaf (re-shot, shifted, cropped) share many
geometrically consistent keypoint matches; photos of different leaves do not.
Calibration on this dataset: random image pairs give a median of 1 and a 99th
percentile of about 10 inliers; confirmed repeat photos give 30 to 600."""
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ORB_SIZE = 400
ORB_FEATURES = 1500
_K = None


def _keypoints(path):
    im = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (ORB_SIZE, ORB_SIZE))
    k, d = cv2.ORB_create(nfeatures=ORB_FEATURES).detectAndCompute(im, None)
    return np.float32([x.pt for x in k]), d


def _init(K):
    global _K
    _K = K
    cv2.setRNGSeed(0)  # RANSAC sampling is random; fix it in every worker


def _inliers(pair):
    a, b = pair
    pa, da = _K[a]
    pb, db = _K[b]
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]  # Lowe ratio test
    if len(good) < 8:
        return 0
    src = pa[[g.queryIdx for g in good]]
    dst = pb[[g.trainIdx for g in good]]
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


def keypoints(paths, workers=4):
    cv2.setRNGSeed(0)
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_keypoints, paths, chunksize=32))


def inlier_counts(K, pairs, workers=4):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(K,)) as ex:
        return np.array(list(ex.map(_inliers, pairs, chunksize=200)))

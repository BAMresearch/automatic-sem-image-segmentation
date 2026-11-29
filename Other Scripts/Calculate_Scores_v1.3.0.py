"""Regression evaluation of segmentation models on a fixed test set with manually annotated ground truth masks.

For every model (subdirectory of INPUT_DIR with the raw UNet outputs) and every threshold (0.0 to 1.0 in steps of 0.1), the predictions are segmented
(threshold, optional watershed and filter) and compared to the ground truth. All scores are averaged per image (equal weight for every image) over the
test set, and for every score the threshold that gives the best average is reported (independently for each score; for ties, the lowest threshold).

Scores (IoUScores_*.csv):
- Whole-image IoU: intersection over union of all foreground pixels.
- Legacy instance IoU (all instances / instances > 9 sq. pixel): for every predicted contour (with a contour area > minArea), the best IoU with any
  ground truth contour, averaged over the predicted contours. This is not a one-to-one matching (e.g., several predictions can match the same ground truth
  object). It is kept so that results remain comparable with historical results (see calculateInstanceIoULegacy for a small difference at the minArea
  boundary since v1.3.0).
- New one-to-one matched instance metrics (calculateInstanceMetrics): objects are the 4-connected components of the binary masks. Every predicted object is
  matched to at most one ground truth object and vice versa (Hungarian algorithm; maximizing the number of matches first and their total IoU second), and only
  matches with an IoU >= MIN_INSTANCE_IOU are accepted (true positives). Unmatched predictions are false positives, unmatched ground truth objects are
  false negatives.
    * Object precision = TP / (TP + FP): fraction of predicted objects that correspond to a ground truth particle (low precision: spurious objects,
      over-segmentation, i.e., fragments from watershed).
    * Object recall = TP / (TP + FN): fraction of ground truth particles that were found (low recall: missed or merged particles).
    * Object F1 = 2 * precision * recall / (precision + recall): the most useful single summary of the object-level performance.
    * Matched instance IoU: mean IoU of the accepted matches (how accurate the outlines of the correctly detected particles are).
  "GT Instances > 9 sq.pixel": ground truth objects with a pixel area <= MIN_GT_INSTANCE_AREA are ignored: they cannot be false negatives, and a prediction
  that matches one of them is neither a true nor a false positive. All other predictions are kept, so small unmatched fragments (e.g., from watershed)
  still count as false positives.
  For zero denominators (e.g., no predicted or no ground truth objects), the metrics are 0.

Output files: each run writes new files with a time stamp in the file name (IoUScores_..._<date>_<time>.csv and ROCValues_..._<date>_<time>.csv).
"""
from __future__ import annotations

import os
import multiprocessing as mp
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from Measurements import Measure, eight_to_four_connected

ROOT_DIR = os.path.abspath("./")
INPUT_DIR = os.path.join(ROOT_DIR, "Masks_Predicted")                # One subdirectory per model, containing the raw UNet outputs (<name>_raw.tif)
IMAGE_DIR = os.path.join(ROOT_DIR, "Input_Images")                   # Real images (only needed if FILTER = True)
GROUNDTRUTH_DIR = os.path.join(ROOT_DIR, "TiO2_Masks_Manual_4connected")  # Manually annotated masks (<name>_m.tif)
WATERSHED = True
FILTER = False
RESCALING = 1  # Factor by which the predictions are scaled to the resolution of the ground truth (e.g., 2 if the images were downscaled by a factor of 2 for the prediction). All scores are calculated at the resolution of the ground truth.
THREADS = max(1, mp.cpu_count() - 2)
MIN_INSTANCE_IOU = 0.5      # Minimum IoU of a predicted and a ground truth object to count as a match (true positive) in the new instance metrics
MIN_GT_INSTANCE_AREA = 9    # Ground truth objects with a pixel area <= this value are ignored in the filtered new instance metrics ("GT Instances > 9 sq.pixel")

# New instance metrics: (key in the dictionary returned by calculateInstanceMetrics, CSV column name) and evaluated variants (CSV name suffix, minArea)
NEW_INSTANCE_METRICS = [('matched_iou', 'New Matched Instance IoU'), ('precision', 'New Object Precision'), ('recall', 'New Object Recall'), ('f1', 'New Object F1')]
NEW_INSTANCE_VARIANTS = [('All', 0), (f'GT Instances > {MIN_GT_INSTANCE_AREA} sq.pixel', MIN_GT_INSTANCE_AREA)]
IOU_CSV_HEADER = ';'.join(['Model', 'Average IoU score (Whole Image)', 'At Threshold',
                           'Legacy Average IoU score (All Instances)', 'At Threshold', 'Legacy Average IoU score (Instances > 9 sq.pixel)', 'At Threshold']
                          + [col for variant, _ in NEW_INSTANCE_VARIANTS for _, name in NEW_INSTANCE_METRICS for col in (f'{name} ({variant})', 'At Threshold')])

inputDirectories = sorted(os.path.join(INPUT_DIR, d) for d in os.listdir(INPUT_DIR) if os.path.isdir(os.path.join(INPUT_DIR, d))) if os.path.isdir(INPUT_DIR) else []
groundTruthImages = sorted(os.path.join(GROUNDTRUTH_DIR, f) for f in os.listdir(GROUNDTRUTH_DIR) if f.endswith('.tif')) if os.path.isdir(GROUNDTRUTH_DIR) else []


def load_image(path: str) -> np.ndarray:
    """Loads an image as a numpy array (palette and color images are converted to grayscale)."""
    image = Image.open(path)
    if image.mode in ('P', 'RGB', 'RGBA', 'LA'):
        image = image.convert('L')
    return np.array(image)


def _stem_without_suffix(ground_truth_path: str) -> str:
    """Returns the file name of a ground truth mask without extension and without the '_m' suffix (e.g., '1908248_m.tif' -> '1908248')."""
    stem = os.path.splitext(os.path.basename(ground_truth_path))[0]
    return stem[:-2] if stem.endswith('_m') else stem


def prediction_path(ground_truth_path: str, model_dir: str) -> str:
    """Path of the raw UNet output that corresponds to a ground truth mask (only the file name is changed, not the directories)."""
    return os.path.join(model_dir, _stem_without_suffix(ground_truth_path) + '_raw.tif')


def input_image_path(ground_truth_path: str) -> str:
    """Path of the real image that corresponds to a ground truth mask (named '<name>.<ext>' or '<name>_raw.<ext>')."""
    stem = _stem_without_suffix(ground_truth_path)
    ext = os.path.splitext(ground_truth_path)[1]
    candidates = [os.path.join(IMAGE_DIR, stem + ext), os.path.join(IMAGE_DIR, stem + '_raw' + ext)]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f'No input image found for {ground_truth_path} (tried {candidates})')


def model_name(model_dir: str) -> str:
    return os.path.basename(model_dir.rstrip(os.sep))


def calculateWholeImageIoU(image1: np.ndarray, image2: np.ndarray) -> float:
    return np.sum(np.logical_and(image1, image2)) / np.sum(np.logical_or(image1, image2))


def calculateInstanceIoULegacy(image1: np.ndarray, image2: np.ndarray, minArea: float = 0) -> float:
    """Legacy instance IoU (kept for comparability with historical results): for every contour in image1 with a contour area > minArea,
    the best IoU with any contour in image2, averaged over these contours. This is not a one-to-one matching, see calculateInstanceMetrics.

    NB: Since v1.3.0, the contour area is calculated with cv2.contourArea instead of the previous own implementation of the shoelace formula. The previous
    implementation had floating point residues at the minArea boundary (e.g., 5.6e-17 instead of 0 for degenerate line-shaped contours, or 9.000000000000002
    instead of 9), so it counted some contours with an area of exactly minArea. This can change results slightly for segmentations with many small fragments
    (on the TiO2 test set: 78 of 880 values differed, typically by ~1e-5 and at most by 0.0074, all at the thresholds 0.0, 0.1, and 0.9)."""
    contours1, contourHierarchy1 = cv2.findContours(image=image1, mode=cv2.RETR_LIST, method=cv2.CHAIN_APPROX_SIMPLE)
    contours2, contourHierarchy2 = cv2.findContours(image=image2, mode=cv2.RETR_LIST, method=cv2.CHAIN_APPROX_SIMPLE)

    # Every contour is rasterized (filled) only once, inside its own bounding box, and the IoU of a pair is counted only inside the intersection of the two
    # bounding boxes (all pixels outside are zero in both masks). This gives exactly the same pixel counts (and IoUs) as drawing both contours into
    # full-size images, but is much faster.
    raster2 = [_rasterize_contour(c) for c in contours2]
    boxes2 = np.asarray([box for box, _, _ in raster2], dtype=np.int64).reshape(-1, 4)

    instanceIoU = []
    totalIoU = 0
    for i in range(0, len(contours1)):
        curIoU = 0

        # Filter out false positives (i.e., everything with an area smaller than minArea)
        if cv2.contourArea(contours1[i]) > minArea:
            (x1, y1, w1, h1), mask1, area1 = _rasterize_contour(contours1[i])
            # Contours in image2 whose axis-aligned bounding boxes overlap (in the same order as before)
            x2, y2, w2, h2 = boxes2.T
            candidates = np.flatnonzero(~((x2 > x1 + w1 - 1) | (x2 + w2 - 1 < x1) | (y2 > y1 + h1 - 1) | (y2 + h2 - 1 < y1)))
            for j in candidates:
                (bx, by, bw, bh), mask2, area2 = raster2[j]
                left, top = max(x1, bx), max(y1, by)
                right, bottom = min(x1 + w1, bx + bw), min(y1 + h1, by + bh)
                intersection = np.count_nonzero(mask1[top - y1:bottom - y1, left - x1:right - x1] & mask2[top - by:bottom - by, left - bx:right - bx])
                tmp = np.int64(intersection) / np.int64(area1 + area2 - intersection)
                if tmp > curIoU:
                    curIoU = tmp

            instanceIoU.append(curIoU)
            totalIoU += curIoU
    if len(instanceIoU) == 0:
        return 0
    else:
        return totalIoU/len(instanceIoU)


def _rasterize_contour(contour: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray, int]:
    """Filled mask of a contour inside its bounding box. :return: bounding box (x, y, w, h), boolean mask (h, w), and number of pixels"""
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], 0, 1, cv2.FILLED, offset=(-x, -y))
    mask = mask.astype(bool)
    return (x, y, w, h), mask, int(np.count_nonzero(mask))


def label_instances(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels the individual objects (4-connected components) of a mask (which is converted to binary first).
    :return: Label image (0 = background, 1..n = objects) and the pixel area of every label (index 0 = background)
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((np.asarray(mask) > 0).astype(np.uint8), connectivity=4)
    return labels, stats[:, cv2.CC_STAT_AREA].astype(np.int64)


def pairwise_instance_iou(pred_labels: np.ndarray, pred_areas: np.ndarray, gt_labels: np.ndarray, gt_areas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IoU of all pairs of predicted and ground truth objects that overlap (all other pairs have IoU = 0).

    The intersections of all overlapping pairs are obtained in a single pass over the pixels in which both label images are nonzero (co-occurrence of
    labels), so no per-pair masks or bounding box comparisons are needed.
    :return: Arrays with the predicted label, the ground truth label, and the IoU of every overlapping pair
    """
    overlap = (pred_labels > 0) & (gt_labels > 0)
    num_gt_labels = len(gt_areas)
    codes = pred_labels[overlap].astype(np.int64) * num_gt_labels + gt_labels[overlap].astype(np.int64)
    codes, intersections = np.unique(codes, return_counts=True)
    pred_idx, gt_idx = codes // num_gt_labels, codes % num_gt_labels
    unions = pred_areas[pred_idx] + gt_areas[gt_idx] - intersections
    return pred_idx, gt_idx, intersections / unions


def match_instances(pred_idx: np.ndarray, gt_idx: np.ndarray, iou: np.ndarray, min_iou: float = MIN_INSTANCE_IOU) -> list[tuple[int, int, float]]:
    """One-to-one matching of predicted and ground truth objects (every object is matched at most once).

    Only pairs with IoU >= min_iou are valid matches. The matching maximizes the number of valid matches first and their total IoU second (Hungarian
    algorithm, scipy.optimize.linear_sum_assignment, with a bonus for every valid match that is larger than any possible sum of IoUs). The valid pairs are
    split into connected components of the bipartite graph, which are matched independently (this gives the same result as one global assignment, but is
    much faster for images with many objects; for min_iou >= 0.5, the components are almost always single pairs).
    :param pred_idx, gt_idx, iou: Overlapping pairs and their IoU (see pairwise_instance_iou)
    :return: List of accepted matches (predicted label, ground truth label, IoU)
    """
    valid = iou >= min_iou
    pred_idx, gt_idx, iou = pred_idx[valid], gt_idx[valid], iou[valid]
    if len(iou) == 0:
        return []
    pred_nodes, pred_node = np.unique(pred_idx, return_inverse=True)
    gt_nodes, gt_node = np.unique(gt_idx, return_inverse=True)
    num_nodes = len(pred_nodes) + len(gt_nodes)
    graph = coo_matrix((np.ones(len(iou)), (pred_node, len(pred_nodes) + gt_node)), shape=(num_nodes, num_nodes))
    _, component = connected_components(graph, directed=False)
    edge_component = component[pred_node]

    matches = []
    order = np.argsort(edge_component, kind='stable')
    for edges in np.split(order, np.flatnonzero(np.diff(edge_component[order])) + 1):
        if len(edges) == 1:
            e = edges[0]
            matches.append((int(pred_idx[e]), int(gt_idx[e]), float(iou[e])))
            continue
        rows, row = np.unique(pred_node[edges], return_inverse=True)
        cols, col = np.unique(gt_node[edges], return_inverse=True)
        bonus = min(len(rows), len(cols)) + 1  # larger than the maximum possible sum of IoUs -> the number of valid matches is maximized first
        pair_iou = np.zeros((len(rows), len(cols)))
        is_valid = np.zeros((len(rows), len(cols)), dtype=bool)
        pair_iou[row, col] = iou[edges]
        is_valid[row, col] = True
        gain = np.where(is_valid, bonus + pair_iou, 0.0)
        for r, c in zip(*linear_sum_assignment(gain, maximize=True)):
            if is_valid[r, c]:
                matches.append((int(pred_nodes[rows[r]]), int(gt_nodes[cols[c]]), float(pair_iou[r, c])))
    return matches


def calculateInstanceMetrics(prediction: np.ndarray, groundTruth: np.ndarray, minArea: float = 0, minIoU: float = MIN_INSTANCE_IOU) -> dict[str, float]:
    """One-to-one matched instance metrics of a predicted mask with respect to a ground truth mask.

    Objects are the 4-connected components of the binary masks. Predicted and ground truth objects are matched one-to-one (see match_instances); matches with
    IoU >= minIoU are true positives, unmatched predicted objects are false positives, and unmatched ground truth objects are false negatives.
    Ground truth objects with a pixel area <= minArea are ignored: they cannot be false negatives, and a prediction matched to one of them is neither a true
    nor a false positive. All predicted objects are kept (small unmatched fragments count as false positives). With minArea = 0, all objects are evaluated.
    :return: Dictionary with
        'tp', 'fp', 'fn': number of true positives (accepted matches), false positives (unmatched predicted objects), and false negatives (unmatched ground truth objects)
        'precision': TP / (TP + FP), 'recall': TP / (TP + FN), 'f1': 2 * precision * recall / (precision + recall) (0 for zero denominators)
        'matched_iou': mean IoU of the accepted matches (0 if there are none)
        'num_predicted', 'num_ground_truth': number of predicted objects and of evaluated (not ignored) ground truth objects
    """
    pred_labels, pred_areas = label_instances(prediction)
    gt_labels, gt_areas = label_instances(groundTruth)
    ignored_gt = gt_areas <= minArea
    ignored_gt[0] = True  # background
    num_predicted = len(pred_areas) - 1
    num_ground_truth = int(np.count_nonzero(~ignored_gt))

    matches = match_instances(*pairwise_instance_iou(pred_labels, pred_areas, gt_labels, gt_areas), min_iou=minIoU)
    tp_ious = [m_iou for _, g, m_iou in matches if not ignored_gt[g]]
    num_matched_to_ignored = len(matches) - len(tp_ious)

    tp = len(tp_ious)
    fp = num_predicted - tp - num_matched_to_ignored
    fn = num_ground_truth - tp
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    matched_iou = float(np.mean(tp_ious)) if tp > 0 else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1, 'matched_iou': matched_iou,
            'num_predicted': num_predicted, 'num_ground_truth': num_ground_truth}


def ROC(predicted: np.ndarray, groundTruth: np.ndarray) -> tuple[float, float, float, float]:
    """True positive, true negative, false positive, and false negative rates of a binary (0/1) prediction."""
    FP = float(np.count_nonzero(predicted > groundTruth))
    FN = float(np.count_nonzero(predicted < groundTruth))
    TN = float(np.count_nonzero((predicted == groundTruth) & (predicted == 0)))
    TP = float(np.count_nonzero((predicted == groundTruth) & (predicted == 1)))

    TPR = 0  # recall
    TNR = 0  # specificity
    FPR = 0  # fallout
    FNR = 0  # missrate
    if TP+FN > 0:
        TPR = TP/(TP+FN)
    if TN+FP > 0:
        TNR = TN/(TN+FP)
    if TN+FP > 0:
        FPR = FP/(TN+FP)
    if TP+FN > 0:
        FNR = FN/(TP+FN)

    return TPR, TNR, FPR, FNR


def applyMeanFilter(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = Measure(mask, darkBackground=True, threshold=0.5, applyWatershed=False, excludeEdges=False, grayscaleImage=img)
    m.calculateMeanIntensities()
    m.filterResults('meanIntensity', np.mean(img))

    contours = np.zeros(img.shape, dtype='uint8')
    cv2.drawContours(image=contours, contours=m.contours, contourIdx=-1, color=(255, 255, 255), thickness=-1)

    return contours


def load_ground_truth(path: str) -> np.ndarray:
    """Loads a ground truth mask as a binary (0/1) uint8 image."""
    return (load_image(path) > 0).astype('uint8')


def load_prediction(path: str) -> np.ndarray:
    """Loads a raw prediction (probabilities) as float32 image in [0, 1]."""
    image = np.asarray(load_image(path), dtype='float32').copy()
    if np.max(image) > 1.0:
        image /= np.max(image)
    return image


def load_prediction_and_ground_truth(ground_truth_path: str, model_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Loads a raw prediction (rescaled to the resolution of the ground truth if RESCALING != 1) and the corresponding ground truth mask
    (cropped to the size of the prediction, e.g., to remove the data bar of SEM images)."""
    groundTruth = load_ground_truth(ground_truth_path)
    image = load_prediction(prediction_path(ground_truth_path, model_dir))
    if RESCALING != 1:
        # Scale the probabilities (not the ground truth), so that the scores are calculated with respect to the original annotation
        image = cv2.resize(np.asarray(image, dtype='float32'), dsize=None, fx=RESCALING, fy=RESCALING, interpolation=cv2.INTER_CUBIC)
        image = np.clip(image, 0, 1)  # cubic interpolation can overshoot slightly
    return image, groundTruth[:image.shape[0], :image.shape[1]]


def segment_prediction(image: np.ndarray, threshold: float, ground_truth_path: str) -> np.ndarray:
    """Thresholds (and optionally watersheds and filters) a raw prediction and returns a binary (0/1) uint8 mask."""
    seg = Measure.segment(image, threshold=threshold, applyWatershed=WATERSHED, darkBackground=True)
    seg = eight_to_four_connected(seg)
    if FILTER:
        img = np.asarray(load_image(input_image_path(ground_truth_path)), dtype='float32').copy()[:seg.shape[0], :seg.shape[1]]
        seg = applyMeanFilter(img, seg)
    # Measure.segment returns 0/255, the ground truth is 0/1
    return (seg > 0).astype(np.uint8)


def calculateROC(dir: str) -> str:
    print('\nCalculating ROC Curve for ' + model_name(dir) + ':')
    avgTP = [0.0 for _ in range(0, 11)]
    avgTN = [0.0 for _ in range(0, 11)]
    avgFP = [0.0 for _ in range(0, 11)]
    avgFN = [0.0 for _ in range(0, 11)]
    avgYI = [0.0 for _ in range(0, 11)]
    for f in groundTruthImages:
        image, groundTruth = load_prediction_and_ground_truth(f, dir)

        for t in range(0, 11):
            THRESHOLD = t/10.0
            seg = segment_prediction(image, THRESHOLD, f)
            TP, TN, FP, FN = ROC(seg, groundTruth)
            print('Model ' + model_name(dir) + ' ROC values for Image ' + os.path.basename(f) + ' at Threshold ' + str(THRESHOLD) + ': True Positives: ' + str(TP) + ', True Negatives: ' + str(TN) + ', False Positives: ' + str(FP) + ', False Negatives: ' + str(FN))
            avgTP[t] += TP / float(len(groundTruthImages))
            avgTN[t] += TN / float(len(groundTruthImages))
            avgFP[t] += FP / float(len(groundTruthImages))
            avgFN[t] += FN / float(len(groundTruthImages))
            avgYI[t] += (TP + TN - 1) / float(len(groundTruthImages))

    ROCValues = ""
    for t in range(0, 11):
        ROCValues += (model_name(dir) + ';' + str(t/10.0) + ";" + str(avgTP[t]) + ';' + str(avgTN[t]) + ';' + str(avgFP[t]) + ';' + str(avgFN[t]) + ";" + str(avgYI[t]) + '\n')
    return ROCValues + '\n'


def calculateIoU(dir: str) -> str:
    print('\nCalculating IoU Scores for ' + model_name(dir) + ':')
    avgIoUWhole = [0.0 for i in range(0, 11)]
    avgIoUInstanceAll = [0.0 for i in range(0, 11)]
    avgIoUInstanceFiltered = [0.0 for i in range(0, 11)]
    avgNew = {(variant, key): [0.0 for i in range(0, 11)] for variant, _ in NEW_INSTANCE_VARIANTS for key, _ in NEW_INSTANCE_METRICS}
    for f in groundTruthImages:
        image, groundTruth = load_prediction_and_ground_truth(f, dir)

        for thresh in range(0, 11):
            THRESHOLD = thresh/10.0
            seg = segment_prediction(image, THRESHOLD, f)

            IoUWhole = calculateWholeImageIoU(seg, groundTruth)
            IoUInstanceAll = calculateInstanceIoULegacy(seg, groundTruth, 0)
            IoUInstanceFiltered = calculateInstanceIoULegacy(seg, groundTruth, 9)
            newMetrics = {variant: calculateInstanceMetrics(seg, groundTruth, minArea=min_area) for variant, min_area in NEW_INSTANCE_VARIANTS}
            print('Model ' + model_name(dir) + ' IoU score for Image ' + os.path.basename(f) + ' at Threshold ' + str(THRESHOLD) + ': Whole Image: ' + str(IoUWhole) + '; Instances (all): ' + str(IoUInstanceAll) + '; Instances (Area > 9 sq.pixel): ' + str(IoUInstanceFiltered)
                  + ''.join(f'; Object F1 ({variant}): {m["f1"]} (TP {m["tp"]}, FP {m["fp"]}, FN {m["fn"]})' for variant, m in newMetrics.items()))
            avgIoUWhole[thresh] += IoUWhole / float(len(groundTruthImages))
            avgIoUInstanceAll[thresh] += IoUInstanceAll / float(len(groundTruthImages))
            avgIoUInstanceFiltered[thresh] += IoUInstanceFiltered / float(len(groundTruthImages))
            for variant, _ in NEW_INSTANCE_VARIANTS:
                for key, _ in NEW_INSTANCE_METRICS:
                    avgNew[(variant, key)][thresh] += newMetrics[variant][key] / float(len(groundTruthImages))
    avgIoUWholeBest = 0.0
    avgIoUInstanceAllBest = 0.0
    avgIoUInstanceFilteredBest = 0.0
    bestThresholdWhole = 0.0
    bestThresholdInstanceAll = 0.0
    bestThresholdInstanceFiltered = 0.0
    for i in range(0, len(avgIoUWhole)):
        if avgIoUWhole[i] > avgIoUWholeBest:
            avgIoUWholeBest = avgIoUWhole[i]
            bestThresholdWhole = i/10.0
        if avgIoUInstanceAll[i] > avgIoUInstanceAllBest:
            avgIoUInstanceAllBest = avgIoUInstanceAll[i]
            bestThresholdInstanceAll = i/10.0
        if avgIoUInstanceFiltered[i] > avgIoUInstanceFilteredBest:
            avgIoUInstanceFilteredBest = avgIoUInstanceFiltered[i]
            bestThresholdInstanceFiltered = i/10.0
    # New instance metrics: best threshold for every metric independently (same rule as above: first maximum, i.e., lowest threshold for ties)
    newBest = []
    for variant, _ in NEW_INSTANCE_VARIANTS:
        for key, _ in NEW_INSTANCE_METRICS:
            best, bestThreshold = 0.0, 0.0
            for i, value in enumerate(avgNew[(variant, key)]):
                if value > best:
                    best, bestThreshold = value, i/10.0
            newBest += [best, bestThreshold]
    print('Model ' + model_name(dir) + ' average IoU scores: Whole Image: ' + str(avgIoUWholeBest) + ' at Threshold ' + str(bestThresholdWhole) + '; Instances (all): ' + str(avgIoUInstanceAllBest) + ' at Threshold ' + str(bestThresholdInstanceAll) + '; Instances (Area > 9 sq.pixel): ' + str(avgIoUInstanceFilteredBest) + ' at Threshold ' + str(bestThresholdInstanceFiltered))
    return (model_name(dir) + ';' + str(avgIoUWholeBest) + ';' + str(bestThresholdWhole) + ';' + str(avgIoUInstanceAllBest) + ';' + str(bestThresholdInstanceAll) + ';' + str(avgIoUInstanceFilteredBest) + ';' + str(bestThresholdInstanceFiltered)
            + ''.join(';' + str(v) for v in newBest) + '\n')


if __name__ == '__main__':
    pool = mp.Pool(THREADS)

    result_objectsIoU = [pool.map_async(calculateIoU, [f for f in inputDirectories])]
    result_objectsROC = [pool.map_async(calculateROC, [f for f in inputDirectories])]

    pool.close()
    pool.join()

    IoUScores = [r.get() for r in result_objectsIoU][0]
    ROCValues = [r.get() for r in result_objectsROC][0]

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')  # Every run writes new files (with the same time stamp for both files)

    print('\n\n\n------------')
    fName = 'IoUScores_Variable_Threshold'
    if WATERSHED:
        fName += '_Watershed'
    else:
        fName += '_No_Watershed'

    if FILTER:
        fName += '_Filtered'
    fName += f'_{timestamp}.csv'

    f = open(os.path.join(ROOT_DIR, fName), 'w')
    f.write(IOU_CSV_HEADER + '\n')
    print(IOU_CSV_HEADER + '\n')
    for i in IoUScores:
        f.write(str(i))
        print(str(i))
    f.close()

    print('\n\n\n------------')
    fName = 'ROCValues_Variable_Threshold'
    if WATERSHED:
        fName += '_Watershed'
    else:
        fName += '_No_Watershed'

    if FILTER:
        fName += '_Filtered'
    fName += f'_{timestamp}.csv'

    f = open(os.path.join(ROOT_DIR, fName), 'w')
    f.write('Model;Threshold;True Positves;True Negatives;False Positives;False Negatives;Youdens Index\n')
    print('Model;Threshold;True Positves;True Negatives;False Positives;False Negatives;Youdens Index\n')
    for i in ROCValues:
        f.write(str(i))
        print(str(i))
    f.close()

    bestYoudenIndices = []
    maxValue = 0.0
    atThreshold = 0.0
    modelName = ''
    for i in ROCValues:
        j = i.split('\n')
        for k in j:
            tmp = k.split(';')
            if len(tmp) > 5:
                if float(tmp[6]) > maxValue:
                    maxValue = float(tmp[6])
                    atThreshold = float(tmp[1])
                    modelName = str(tmp[0])
        bestYoudenIndices.append(str(modelName) + ';' + str(maxValue) + ';' + str(atThreshold) + '\n')
        maxValue = 0.0
        atThreshold = 0.0
        modelName = ''

    f = open(os.path.join(ROOT_DIR, fName), 'a')
    f.write('\n\nModel;Best Youdens Index;At Threshold\n')
    print('\n\nModel;Best Youdens Index;At Threshold\n')
    for i in bestYoudenIndices:
        f.write(str(i))
        print(str(i))
    f.close()

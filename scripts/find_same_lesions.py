"""STEP 2 of the shared data work: find photos of the SAME skin spot.

python -m scripts.find_same_lesions

Some lesions were photographed twice (other zoom or angle) but have no shared id.
1. DermLIP features tell us which photos look alike (a quick first filter).
2. SIFT finds small skin details in both photos. If 8 or more details are in the same
   arrangement, after moving / rotating / zooming, it is the same skin spot.
3. Photos that look extremely alike are linked too, to be safe.

Be careful: some weak matches are only the ruler lines that the camera prints on the photo.
We keep them, because putting too many photos in one group is safe. Too few is leakage.

Makes data/same_lesion_pairs.csv, which make_splits.py uses. Labels are never used here.
"""
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch

from src.data.embeddings import get_all_features
from src.models.dermlip import load_dermlip
from src.utils.config import load_config

AUDIT_PATH = "data/processed/audit.csv"
PAIRS_PATH = "data/same_lesion_pairs.csv"
MIN_LOOK_ALIKE = 0.94    # compare every pair that is at least this similar
NEIGHBOURS = 20          # and always the 20 most similar photos of each photo
DETAILS = 600            # skin details per photo
MIN_MATCHES = 8  # tested on known pairs: only 8 of 3,573 different lesions reached this
EXTREMELY_ALIKE = 0.975  # a lower limit starts to join thousands of unrelated photos


def find_look_alikes(features):
    """Quick filter: returns pairs of positions that deserve a careful look."""
    pairs = set()
    for start in range(0, len(features), 1000):
        similarity = features[start:start + 1000] @ features.T
        rows, columns = torch.where(similarity >= MIN_LOOK_ALIKE)
        close = list(zip((rows + start).tolist(), columns.tolist()))
        best = similarity.topk(NEIGHBOURS + 1, dim=1).indices.tolist()
        for row in range(len(best)):
            for column in best[row]:
                close.append((row + start, column))
        for first, second in close:
            if first < second:
                pairs.add((first, second))
            elif second < first:
                pairs.add((second, first))
    return np.array(sorted(pairs))


def get_details(path):
    """Positions and descriptions of small skin details in one photo."""
    points = np.zeros((DETAILS, 2), dtype=np.float32)
    descriptions = np.zeros((DETAILS, 128), dtype=np.float16)
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    found_points, found = cv2.SIFT_create(DETAILS).detectAndCompute(image, None)
    if found is not None:
        count = min(len(found), DETAILS)
        found = found[:count]
        descriptions[:count] = np.sqrt(found / (found.sum(axis=1, keepdims=True) + 1e-7))
        points[:count] = [point.pt for point in found_points[:count]]
    return points, descriptions


def count_matches(points_a, points_b):
    """How many matched details agree on ONE movement + rotation + zoom?"""
    movement, agree = cv2.estimateAffinePartial2D(points_a, points_b, ransacReprojThreshold=4)
    if movement is None:
        return 0
    zoom = np.hypot(movement[0, 0], movement[1, 0])
    if zoom < 0.2 or zoom > 5:
        return 0
    return int(agree.sum())


def compare_pairs(pairs, points, descriptions, device):
    counts = np.zeros(len(pairs), dtype=int)
    descriptions = torch.from_numpy(descriptions)
    for start in range(0, len(pairs), 256):
        block = pairs[start:start + 256]
        a = descriptions[block[:, 0]].to(device).float()
        b = descriptions[block[:, 1]].to(device).float()
        # For each detail in photo A: the best and second best detail in photo B
        top = (a @ b.transpose(1, 2)).clamp(max=1).topk(2, dim=2)
        distance = torch.sqrt(2 - 2 * top.values)
        is_clear = (distance[:, :, 0] < 0.75 * distance[:, :, 1]) & (a.sum(dim=2) > 0)
        enough = (is_clear.sum(dim=1) >= MIN_MATCHES).nonzero()[:, 0].tolist()
        is_clear = is_clear.cpu().numpy()
        best = top.indices[:, :, 0].cpu().numpy()
        for i in enough:
            points_a = points[block[i, 0]][is_clear[i]]
            points_b = points[block[i, 1]][best[i][is_clear[i]]]
            counts[start + i] = count_matches(points_a, points_b)
        if start % (256 * 200) == 0:
            print(f"compared {start} of {len(pairs)} pairs", flush=True)
    return counts


def main():
    config = load_config("configs/dermlip.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setRNGSeed(config["seed"])

    names = pd.read_csv(AUDIT_PATH)["image_name"].sort_values().tolist()
    ids = [name.replace(".jpg", "") for name in names]

    clip_model, transform, _ = load_dermlip(config["model"]["repo_id"], config["model"]["revision"], device)
    features = get_all_features(clip_model, transform, ids, names, config, device).to(device)
    pairs = find_look_alikes(features)
    print("pairs to compare:", len(pairs), flush=True)

    paths = [config["data"]["root"] + "/" + name for name in names]
    with Pool(8) as pool:
        details = pool.map(get_details, paths, chunksize=100)
    points = np.stack([item[0] for item in details])
    descriptions = np.stack([item[1] for item in details])
    print("skin details found", flush=True)

    counts = compare_pairs(pairs, points, descriptions, device)
    pair_rows = torch.from_numpy(pairs).to(device)
    alike = (features[pair_rows[:, 0]] * features[pair_rows[:, 1]]).sum(dim=1).cpu().numpy()
    same = (counts >= MIN_MATCHES) | (alike >= EXTREMELY_ALIKE)
    names = np.array(names)
    result = pd.DataFrame({
        "first": names[pairs[same, 0]],
        "second": names[pairs[same, 1]],
        "matching_details": counts[same],
        "look_alike": alike[same].round(4),
    })
    result.to_csv(PAIRS_PATH, index=False)
    print("pairs that are possibly the same skin spot:", len(result))


if __name__ == "__main__":
    main()

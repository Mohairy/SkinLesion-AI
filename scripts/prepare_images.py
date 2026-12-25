"""STEP 1 of the shared data work: check every image and make a small copy.

python -m scripts.prepare_images

Reads the images directly from data/raw/Skin2025.zip (no need to unzip 9 GB).
Makes:
  data/processed/images/        small square copies (256 x 256), all models use these
  data/processed/audit.csv      one row of facts for each image
"""
import hashlib
import io
import os
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

ZIP_PATH = "data/raw/Skin2025.zip"
METADATA_PATH = "data/raw/skin2025_metadata.csv"
IMAGE_FOLDER = "data/processed/images"
AUDIT_PATH = "data/processed/audit.csv"
DARK = 0.4  # a corner darker than 40% of the skin brightness is probably the lens frame
SIZE = 256  # models use 224, so 256 leaves a little room for cropping

opened_zip = None  # each worker process keeps its own open zip file


def open_zip(path):
    global opened_zip
    opened_zip = zipfile.ZipFile(path)


def make_look_code(image):
    """A code describing how the image LOOKS (256 zeros and ones).

    We shrink the image and ask: is each pixel brighter than its neighbour?
    Two almost identical photos get almost the same code, even if one was resized.
    """
    small = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    pixels = np.array(small).astype(int)
    brighter = pixels[:, 1:] > pixels[:, :-1]
    return np.packbits(brighter).tobytes().hex()


def has_dark_corner(square, skin):
    """Is one of the four corners much darker than the skin?"""
    c = max(len(square) // 12, 4)
    corners = [square[:c, :c], square[:c, -c:], square[-c:, :c], square[-c:, -c:]]
    darkest = min(corner.mean() for corner in corners)
    return darkest <= DARK * skin


def find_square(image):
    """Find a big square without the black frame of the camera lens.

    The black frame comes almost only from one hospital, which sent only cancer photos.
    If we keep it, a model can learn "black frame = cancer".
    Returns the square and its size (1.0 = the full short side of the photo).
    """
    short_side = min(image.width, image.height)
    scale = 128 / short_side
    small = image.convert("L").resize((round(image.width * scale), round(image.height * scale)))
    pixels = np.array(small).astype(float)
    height, width = pixels.shape
    skin = np.percentile(pixels, 95)  # brightness of the skin. The frame is much darker

    # First try the middle of the photo, then the middle of the bright area
    bright_rows, bright_columns = np.where(pixels > DARK * skin)
    centers = [(height / 2, width / 2), (np.median(bright_rows), np.median(bright_columns))]

    for center_y, center_x in centers:
        # Smaller and smaller squares, until no corner is dark
        for part in [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25]:
            side = 128 * part
            top = min(max(center_y - side / 2, 0), height - side)
            left = min(max(center_x - side / 2, 0), width - side)
            square = pixels[round(top):round(top + side), round(left):round(left + side)]
            if has_dark_corner(square, skin):
                continue
            if part < 1:
                part = round(part - 0.05, 2)  # one step more, to remove the last dark pixels
                top += 128 * 0.05 / 2
                left += 128 * 0.05 / 2
            side = 128 * part
            box = [left / scale, top / scale, (left + side) / scale, (top + side) / scale]
            return tuple(round(value) for value in box), part

    # No good square, for example a very dark lesion that fills the photo: keep the middle
    left = (image.width - short_side) // 2
    top = (image.height - short_side) // 2
    return (left, top, left + short_side, top + short_side), 1.0


def process_image(job):
    """Check one image, save the small copy, and return its facts."""
    name_in_zip, output_folder = job
    file_name = os.path.basename(name_in_zip)
    folders = name_in_zip.split("/")
    facts = {
        "image_name": file_name,
        "zip_split": folders[-3],
        "zip_class": folders[-2],
        "is_broken": False,
    }
    try:
        data = opened_zip.read(name_in_zip)
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as error:
        facts["is_broken"] = True
        facts["error"] = str(error)
        return facts

    facts["width"] = image.width
    facts["height"] = image.height
    facts["file_code"] = hashlib.sha256(data).hexdigest()  # same code = exactly the same file
    facts["look_code"] = make_look_code(image)

    # Every saved photo has the same shape and size, so shape cannot reveal the hospital.
    box, part = find_square(image)
    facts["kept_part"] = part
    small = image.crop(box).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    gray = np.array(small.convert("L")).astype(float)
    facts["dark_corner"] = has_dark_corner(gray, np.percentile(gray, 95))
    small.save(os.path.join(output_folder, file_name), quality=95)
    return facts


def prepare(zip_path, metadata_path, image_folder, audit_path, workers=8):
    os.makedirs(image_folder, exist_ok=True)

    jobs = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                jobs.append((name, image_folder))
    print("images in the zip:", len(jobs))

    rows = []
    with Pool(workers, initializer=open_zip, initargs=(zip_path,)) as pool:
        for facts in pool.imap_unordered(process_image, jobs, chunksize=16):
            rows.append(facts)
            if len(rows) % 2000 == 0:
                print("done:", len(rows), flush=True)

    audit = pd.DataFrame(rows).sort_values("image_name").reset_index(drop=True)
    metadata = pd.read_csv(metadata_path, low_memory=False)

    # The zip and the metadata must describe the same images, with the same labels.
    if audit["image_name"].duplicated().any():
        raise ValueError("the same image name appears twice in the zip")
    if set(audit["image_name"]) != set(metadata["image_name"]):
        raise ValueError("the zip and the metadata list different images")
    both = audit.merge(metadata, on="image_name")
    wrong_labels = (both["zip_class"].str.lower() != both["class"].str.lower()).sum()

    print("photos with a black lens frame removed:", (audit["kept_part"] < 1).sum())
    print("photos that still have a dark corner:", audit["dark_corner"].sum())
    print("broken images:", audit["is_broken"].sum())
    print("folder label different from metadata label:", wrong_labels)
    print("exact copies:", audit["file_code"].dropna().duplicated().sum())
    if wrong_labels > 0:
        raise ValueError("labels do not agree")

    audit.to_csv(audit_path, index=False)
    print("saved", audit_path)
    return audit


if __name__ == "__main__":
    prepare(ZIP_PATH, METADATA_PATH, IMAGE_FOLDER, AUDIT_PATH)

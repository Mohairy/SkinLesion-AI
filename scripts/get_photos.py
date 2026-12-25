"""Put the shared photos in the right place.

python -m scripts.get_photos

If the zip is already in data/processed/, it is used. If not, it is downloaded from GitHub.
"""
import os
import urllib.request
import zipfile

FOLDER = "data/processed"
ZIP_PATH = FOLDER + "/SkinLesion_small_images.zip"
URL = "https://github.com/Mohairy/SkinLesion-AI/releases/download/data-v1/SkinLesion_small_images.zip"
NUMBER_OF_PHOTOS = 20000


def count_photos():
    if not os.path.exists(FOLDER + "/images"):
        return 0
    return len(os.listdir(FOLDER + "/images"))


def show_progress(blocks, block_size, total_size):
    percent = min(100, blocks * block_size * 100 // total_size)
    print(f"\rdownloading: {percent}%", end="")


def main():
    if count_photos() == NUMBER_OF_PHOTOS:
        print("The photos are already in the right place.")
        return

    os.makedirs(FOLDER, exist_ok=True)
    if not os.path.exists(ZIP_PATH):
        try:
            # Download under a temporary name, so a broken download is never used
            urllib.request.urlretrieve(URL, ZIP_PATH + ".part", show_progress)
        except OSError as error:
            raise SystemExit(f"\nDownload failed ({error}).\nPut the zip here yourself and run again: {ZIP_PATH}")
        os.replace(ZIP_PATH + ".part", ZIP_PATH)
        print()

    print("unzipping, please wait...")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(FOLDER)

    if count_photos() != NUMBER_OF_PHOTOS:
        raise SystemExit(f"Found {count_photos()} photos, expected {NUMBER_OF_PHOTOS}. Delete the zip and try again.")
    print("DONE: 20000 photos are ready in data/processed/images")


if __name__ == "__main__":
    main()

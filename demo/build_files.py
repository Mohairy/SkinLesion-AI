"""Make demo/model.pt, the small file that the demo needs. Run this once, after DermLIP E2 is trained.

python -m demo.build_files

It holds: the trained E2 layer, the features of some training photos, and two limits.
The demo uses the features to ask: "does this look like the photos the model learned from?"
"""
import torch

from src.data.dataset import load_manifest
from src.data.embeddings import get_features
from src.models.dermlip import load_dermlip
from src.utils.config import load_config

HEAD_PATH = "experiments/runs/dermlip_e2_seed42/head.pt"
OUTPUT_PATH = "demo/model.pt"
NUMBER_OF_PHOTOS = 3000
NEIGHBOURS = 5


def look_alike_score(features, reference):
    """Average similarity to the 5 most similar training photos."""
    return (features @ reference.T).topk(NEIGHBOURS, dim=1).values.mean(dim=1)


def main():
    config = load_config("configs/dermlip.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, transform, _ = load_dermlip(config["model"]["repo_id"], config["model"]["revision"], device)
    manifest = load_manifest(config["data"]["manifest"])
    train, _, _ = get_features(model, transform, manifest, "train", config, device)
    val, _, _ = get_features(model, transform, manifest, "val", config, device)

    chosen = torch.randperm(len(train), generator=torch.Generator().manual_seed(config["seed"]))[:NUMBER_OF_PHOTOS]
    reference = train[chosen.to(device)]
    scores = look_alike_score(val, reference)
    usual = torch.quantile(scores, 0.01).item()  # 99% of the validation photos are above this
    lowest = scores.min().item()                 # no validation photo is below this
    print(f"usual photo: above {usual:.3f}. Probably not a lesion photo: below {lowest:.3f}")

    torch.save({
        "head": torch.load(HEAD_PATH, map_location="cpu"),
        "reference": reference.half().cpu(),
        "usual": usual,
        "lowest": lowest,
    }, OUTPUT_PATH)
    print("saved", OUTPUT_PATH)


if __name__ == "__main__":
    main()

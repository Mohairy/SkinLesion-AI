"""Run the LGGC-Net experiments on the GPU.

python -m scripts.run_lggcnet --experiment e1                  # train, then score val
python -m scripts.run_lggcnet --experiment e2
python -m scripts.run_lggcnet --experiment e1 --split test     # only once, when E1 and E2 are both finished

E1 = the complete LGGC-Net. E2 = the same model without graph attention.
If training crashes, run the same command again: it continues after the last finished epoch.
"""
import argparse
import json
import os

import torch
from torch.utils.checkpoint import checkpoint

from src.data.dataset import load_manifest
from src.data.loaders import make_loader
from src.evaluation.metrics import compute_metrics, save_confusion_matrix, save_predictions
from src.models.lggcnet import LGGC_MEAN, LGGC_STD, LGGCAttention, build_lggcnet
from src.training.reproducibility import file_fingerprint, get_environment, set_seed
from src.training.trainer import fit, load_checkpoint, predict
from src.utils.config import load_config


def run_folder(experiment, config):
    return os.path.join(config["output_dir"], f"lggcnet_{experiment}_seed{config['seed']}")


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def get_settings(config):
    """Everything that can change the scores. It must stay the same from training to the final test."""
    return {
        "seed": config["seed"],
        "model": config["model"],
        "training": config["training"],
        "threshold": config["evaluation"]["threshold"],
        "manifest_fingerprint": file_fingerprint(config["data"]["manifest"]),
    }


def get_loader(split, config):
    return make_loader(split, config["training"]["batch_size"], LGGC_MEAN, LGGC_STD,
                       config["model"]["input_size"], config)


def use_less_memory(model):
    """Do not keep the inside of the attention blocks in memory; calculate it again when needed.

    The maths stays the same. It is a little slower, but it saves about 0.6 GB on a small GPU.
    """
    for module in model.modules():
        if isinstance(module, LGGCAttention):
            normal_forward = module.forward
            module.forward = lambda x, f=normal_forward: checkpoint(f, x, use_reentrant=False)


def score_split(model, split, experiment, config, device):
    """Score one split, and save the predictions, the metrics and the confusion matrix."""
    folder, threshold = run_folder(experiment, config), config["evaluation"]["threshold"]
    result = predict(model, get_loader(split, config), device)
    save_predictions(os.path.join(folder, f"predictions_{split}.csv"),
                     result["image_id"], result["label"], result["p_malignant"], threshold)
    metrics = compute_metrics(result["label"], result["p_malignant"], threshold)
    save_confusion_matrix(metrics, os.path.join(folder, f"confusion_{split}.png"),
                          f"LGGC-Net {experiment.upper()} ({split})")
    write_json(os.path.join(folder, f"metrics_{split}.json"), metrics)
    return metrics


def train(experiment, config, device):
    folder = run_folder(experiment, config)
    if os.path.exists(os.path.join(folder, "run.json")):
        raise SystemExit(f"{folder} is already finished. Use another seed for a new run.")

    set_seed(config["seed"])
    load_manifest(config["data"]["manifest"])  # stops if the split is not valid
    environment = get_environment()
    model = build_lggcnet(experiment, config["model"]["num_classes"]).to(device)
    use_less_memory(model)

    # Nothing is pretrained, so every layer uses the learning rate for new layers (head_lr)
    training = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["head_lr"],
                                  weight_decay=training["weight_decay"])

    torch.cuda.reset_peak_memory_stats()
    history = fit(model, get_loader("train", config), get_loader("val", config),
                  optimizer, config, folder, device)

    best = load_checkpoint(os.path.join(folder, "best.pt"), model)
    metrics = score_split(model, "val", experiment, config, device)
    write_json(os.path.join(folder, "run.json"), {
        "settings": get_settings(config),
        "experiment": experiment,
        "mode": "supervised, trained from scratch",
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "training_minutes": round(history["seconds"].sum() / 60, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "precision": "mixed (float16)",
        "num_workers": config["data"]["num_workers"],
        "environment": environment,
    })
    os.remove(os.path.join(folder, "last.pt"))  # only needed to continue after a crash
    return metrics


def check_final_test(experiment, split, config):
    """Test and external may be used only once, after BOTH experiments are finished."""
    for name in ["e1", "e2"]:
        path = os.path.join(run_folder(name, config), "run.json")
        if not os.path.exists(path):
            raise SystemExit(f"Finish {name} on val before using {split}.")
        if read_json(path)["settings"] != get_settings(config):
            raise SystemExit(f"The settings changed after {name} was trained. Do not score {split}.")
    if os.path.exists(os.path.join(run_folder(experiment, config), f"metrics_{split}.json")):
        raise SystemExit(f"{split} was already used for {experiment}. It may be used only once.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["e1", "e2"], required=True)
    parser.add_argument("--split", choices=["val", "test", "external"], default="val")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int, help="use 0 or 1 if the computer has little memory")
    arguments = parser.parse_args()

    config = load_config("configs/lggcnet.yaml")
    if arguments.seed is not None:
        config["seed"] = arguments.seed
    if arguments.num_workers is not None:
        config["data"]["num_workers"] = arguments.num_workers

    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA GPU found. Install the GPU version of PyTorch.")
    device = torch.device("cuda")
    print("Using", torch.cuda.get_device_name(0), flush=True)

    if arguments.split == "val":
        metrics = train(arguments.experiment, config, device)
    else:
        check_final_test(arguments.experiment, arguments.split, config)
        model = build_lggcnet(arguments.experiment, config["model"]["num_classes"]).to(device)
        load_checkpoint(os.path.join(run_folder(arguments.experiment, config), "best.pt"), model)
        metrics = score_split(model, arguments.split, arguments.experiment, config, device)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

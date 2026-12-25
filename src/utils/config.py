"""Read the settings files and check them before any experiment starts."""
import yaml


def read_yaml(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_config(model_config_path, base_config_path="configs/base.yaml"):
    """Join the shared settings (base.yaml) with one model's settings."""
    config = read_yaml(base_config_path)
    model_config = read_yaml(model_config_path)

    # A model file may only add its own "model" section.
    # This stops anybody from quietly changing the shared settings.
    if list(model_config.keys()) != ["model"]:
        raise ValueError(model_config_path + " must contain only a 'model' section")

    config["model"] = model_config["model"]
    check_config(config)
    return config


def check_config(config):
    """Stop with a clear message if a setting breaks the team protocol."""
    training = config["training"]

    if training["optimizer"] != "adamw":
        raise ValueError("optimizer must be adamw")
    if training["selection_metric"] != "macro_f1":
        raise ValueError("selection_metric must be macro_f1")

    for name in ["head_lr", "backbone_lr", "batch_size", "max_epochs", "patience"]:
        if training[name] <= 0:
            raise ValueError(name + " must be bigger than 0")

    threshold = config["evaluation"]["threshold"]
    if threshold <= 0 or threshold >= 1:
        raise ValueError("threshold must be between 0 and 1")

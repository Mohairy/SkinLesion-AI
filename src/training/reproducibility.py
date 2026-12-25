"""Make runs repeatable, and save what each run was made with."""
import hashlib
import platform
import random
import subprocess

import numpy as np
import open_clip
import torch


def set_seed(seed):
    """Same seed = same random numbers = same result."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_fingerprint(path):
    """A short code that changes if even one character of the file changes."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def run_git(arguments):
    result = subprocess.run(["git"] + arguments, capture_output=True, text=True)
    return result.stdout.strip()


def get_environment():
    gpu = "none"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)

    return {
        "git_commit": run_git(["rev-parse", "HEAD"]),
        "has_uncommitted_changes": run_git(["status", "--porcelain"]) != "",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "gpu": gpu,
    }

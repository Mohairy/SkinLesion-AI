"""Shared image preparation: every model that we train should use these."""
from torchvision import transforms

# Standard numbers for models pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224):
    """Training images: small random changes, so the model does not memorise photos."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_eval_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224):
    """Validation and test images: nothing random, always the same result."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

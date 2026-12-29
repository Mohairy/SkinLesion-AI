import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_cam(model, image, target_layer=None, class_idx=None):
    model.eval()
    device = next(model.parameters()).device
    x = image.unsqueeze(0).to(device)

    # Pick the last Conv2d layer if none is given
    if target_layer is None:
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                target_layer = module

    saved_features = None
    saved_grads = None

    def save_features(module, input, output):
        nonlocal saved_features
        saved_features = output

    def save_grads(module, grad_input, grad_output):
        nonlocal saved_grads
        saved_grads = grad_output[0]

    hook_fwd = target_layer.register_forward_hook(save_features)
    hook_bwd = target_layer.register_full_backward_hook(save_grads)

    # Step 1: Forward pass
    logits = model(x)
    if class_idx is None:
        class_idx = logits.argmax(dim=1).item()

    # Step 2: Backward pass from the chosen class score
    model.zero_grad()
    score = logits[0, class_idx]
    score.backward()

    hook_fwd.remove()
    hook_bwd.remove()

    # Step 3: Average each channel's gradient, then weight and sum the feature maps
    weights = saved_grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * saved_features).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    # Step 4: Resize to match the input image and scale to [0, 1]
    cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    return cam.detach().cpu().numpy()


def show_cam(image, cam, save_path=None):
    # PyTorch stores images as (C, H, W); matplotlib wants (H, W, C)
    img = image.detach().cpu().permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.axis("off")
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

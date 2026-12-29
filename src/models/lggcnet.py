"""LGGC-Net: a small CNN with Local, Global Graph and Color attention.

Paper: Sarker et al., Scientific Reports 16:17790 (2026), https://doi.org/10.1038/s41598-026-48724-8
Official Keras code: https://github.com/aminur-sarker6232/Skin-Lesion-Analysis-Using-CNNs

This is a PyTorch version of that Keras code. Things to know:
- The paper's text and Figure 2 show 3x3 convolutions in blocks 2-5, but the official code uses 1x1.
  Only 1x1 gives the paper's 0.812 million parameters, so we use 1x1.
- The paper has one sigmoid output. Our team contract asks for two raw scores [benign, malignant].
- BatchNorm uses the PyTorch momentum (0.1), not the slower Keras one, because we train at most 15 epochs.
- Images must be scaled to 0-1 only (mean 0, std 1), like in the paper.
"""
import torch
import torch.nn.functional as F
from torch import nn

# The paper scales pixels to 0-1 and does nothing else. Give these to make_loader.
LGGC_MEAN = [0.0, 0.0, 0.0]
LGGC_STD = [1.0, 1.0, 1.0]


class LocalAttention(nn.Module):
    """Small details: a 3x3 filter for each channel, then a 1x1 filter that mixes the channels."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ColorAttention(nn.Module):
    """Use the mean of every channel to make each channel stronger or weaker."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        return x * torch.sigmoid(self.conv(mean))


class ChannelAttention(nn.Module):
    """Use the mean AND the maximum of every channel to find the important channels."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // reduction, bias=False)
        self.expand = nn.Linear(channels // reduction, channels, bias=False)

    def weigh(self, pooled):
        return torch.sigmoid(self.expand(F.relu(self.reduce(pooled))))

    def forward(self, x):
        weights = self.weigh(x.mean(dim=(2, 3))) + self.weigh(x.amax(dim=(2, 3)))
        return x * weights[:, :, None, None]


class GraphAttention(nn.Module):
    """Every region (node) looks at every other region. Works on a 4x smaller map to save memory."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.reduction = reduction
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)

    def forward(self, x):
        batch, channels, height, width = x.shape
        small_size = (max(1, height // self.reduction), max(1, width // self.reduction))

        small = F.interpolate(x, size=small_size, mode="bilinear", align_corners=False)
        nodes = small.flatten(2).transpose(1, 2)  # [batch, number of nodes, channels]

        # softmax(Q K^T / sqrt(C)) V, computed by PyTorch in a way that saves memory
        # (the extra dimension is "1 head"; without it PyTorch cannot use its fast version)
        q, k, v = [layer(nodes).unsqueeze(1) for layer in (self.query, self.key, self.value)]
        nodes = F.scaled_dot_product_attention(q, k, v).squeeze(1)

        small = nodes.transpose(1, 2).reshape(batch, channels, *small_size)
        return F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)


class LGGCAttention(nn.Module):
    """The full attention block: local + channel(color) + graph, then one map that shows where to look."""

    graph: GraphAttention | None  # None in experiment E2

    def __init__(self, channels):
        super().__init__()
        self.local = LocalAttention(channels)
        self.color = ColorAttention(channels)
        self.channel = ChannelAttention(channels)
        self.graph = GraphAttention(channels)
        self.spatial = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        channel_features = self.channel(self.color(x))
        fused = self.local(x) + channel_features
        if self.graph is not None:
            fused = fused + self.graph(channel_features)
        return x * torch.sigmoid(self.spatial(fused))


def conv_block(in_channels, out_channels, kernel_size):
    """Conv -> BatchNorm -> LeakyReLU -> depthwise conv -> BatchNorm -> LeakyReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
        nn.BatchNorm2d(out_channels, eps=1e-3),
        nn.LeakyReLU(0.1),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels),
        nn.BatchNorm2d(out_channels, eps=1e-3),
        nn.LeakyReLU(0.1),
    )


class LGGCNet(nn.Module):
    """Five blocks (32, 64, 128, 256, 512 channels). Blocks 1-4 have attention and halve the image."""

    def __init__(self, num_classes=2, dropout=0.35):
        super().__init__()
        self.block1 = nn.Sequential(conv_block(3, 32, 3), LGGCAttention(32), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(conv_block(32, 64, 1), LGGCAttention(64), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(conv_block(64, 128, 1), LGGCAttention(128), nn.MaxPool2d(2))
        self.block4 = nn.Sequential(conv_block(128, 256, 1), LGGCAttention(256), nn.MaxPool2d(2))
        self.block5 = conv_block(256, 512, 1)
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.LeakyReLU(0.1), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LeakyReLU(0.1), nn.Dropout(dropout * 0.8),
            nn.Linear(128, num_classes),
        )
        self.apply(keras_start_weights)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.block5(x)
        return self.head(x.mean(dim=(2, 3)))  # global average pooling, then the dense layers


def keras_start_weights(layer):
    """Keras starts every layer with Glorot uniform weights and zero bias."""
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        weight = layer.weight
        if isinstance(layer, nn.Conv2d) and layer.groups > 1:
            # Keras counts the fan-in and fan-out of a depthwise filter differently from PyTorch
            area = weight.shape[2] * weight.shape[3]
            limit = (6 / (area * layer.in_channels + area)) ** 0.5
            nn.init.uniform_(weight, -limit, limit)
        else:
            nn.init.xavier_uniform_(weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def build_lggcnet(experiment, num_classes=2):
    """E1 = the complete LGGC-Net. E2 = the same model without graph attention.

    E2 is first built complete, then the graph parts are taken out. So with the same seed,
    all layers that E1 and E2 share start with exactly the same weights.
    """
    if experiment not in ["e1", "e2"]:
        raise ValueError("experiment must be e1 or e2")
    model = LGGCNet(num_classes)
    if experiment == "e2":
        for module in model.modules():
            if isinstance(module, LGGCAttention):
                module.graph = None
    return model

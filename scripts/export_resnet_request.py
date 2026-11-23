"""Export a complete torchvision ResNet-18 and prediction references."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

from export_partition_resnet18 import sha


def export(output, images):
    torch.set_num_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).eval()
    params = []

    def conv_norm(conv, norm):
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        params.extend((conv.weight.numpy().transpose(2, 3, 1, 0), scale.numpy(),
                       (norm.bias - norm.running_mean * scale).numpy()))

    with torch.inference_mode():
        conv_norm(model.conv1, model.bn1)
        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                conv_norm(block.conv1, block.bn1)
                conv_norm(block.conv2, block.bn2)
                if block.downsample is not None:
                    conv_norm(*block.downsample)
        params.extend((model.fc.weight.numpy().T, model.fc.bias.numpy()))
        transformed = []
        for image in images:
            with Image.open(image) as opened:
                transformed.append(weights.transforms()(opened.convert("RGB")))
        x = torch.stack(transformed)
        reference = model(x).numpy()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez(stream, input=x.numpy().transpose(0, 2, 3, 1), reference=reference,
                     **{f"p{i}": value for i, value in enumerate(params)})
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    metadata = {
        "model": "torchvision ResNet-18", "checkpoint_url": weights.url,
        "checkpoint_sha256": sha(checkpoint), "torchvision": torchvision.__version__,
        "images": [{"name": path.name, "sha256": sha(path)} for path in images],
        "fixture_sha256": sha(output),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    options = parser.parse_args()
    export(options.output, options.images)

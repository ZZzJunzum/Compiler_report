"""Save timed inputs, parameters, and PyTorch reference for torchvision ResNet-18."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def export(paths, layer, output):
    torch.set_num_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).eval()
    stage = dict(model.named_modules()).get(layer)
    if stage is None or stage.downsample is not None or stage.conv1.stride != (1, 1):
        raise ValueError("Select a stride-one BasicBlock with an identity shortcut")

    def norm(bn):
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return scale.numpy(), (bn.bias - bn.running_mean * scale).numpy()

    def capture(_stage, args, result):
        activations.extend((args[0].clone(), result.clone()))

    activations = []
    hook = stage.register_forward_hook(capture)
    with torch.inference_mode():
        images = torch.stack([weights.transforms()(Image.open(path).convert("RGB")) for path in paths])
        model(images)
        feature, reference = activations
        scale1, shift1 = norm(stage.bn1)
        scale2, shift2 = norm(stage.bn2)
        hook.remove()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file:
            np.savez(
                file, input=feature.numpy().transpose(0, 2, 3, 1),
                reference=reference.numpy().transpose(0, 2, 3, 1),
                weight1=stage.conv1.weight.numpy().transpose(2, 3, 1, 0),
                weight2=stage.conv2.weight.numpy().transpose(2, 3, 1, 0),
                scale1=scale1, shift1=shift1, scale2=scale2, shift2=shift2,
            )
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    provenance = {
        "checkpoint_url": weights.url, "checkpoint_sha256": sha(checkpoint),
        "torch": torch.__version__, "model": "torchvision ResNet-18", "block": layer,
        "images": [{"name": path.name, "sha256": sha(path)} for path in paths],
        "fixture_sha256": sha(output),
    }
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--block", choices=("layer1.0", "layer1.1", "layer2.1", "layer3.1", "layer4.1"),
                        default="layer1.0")
    args = parser.parse_args()
    export(args.images, args.block, args.output)

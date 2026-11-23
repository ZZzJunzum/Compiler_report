"""Export pretrained confirmation fixtures and PyTorch reference outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models import (
    ConvNeXt_Tiny_Weights, MobileNet_V3_Small_Weights, convnext_tiny, mobilenet_v3_small,
)
from export_partition_resnet18 import sha


def norm(bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return scale.numpy(), (bn.bias - bn.running_mean * scale).numpy()


def convnext_params(stage):
    weight, _, norm_layer, expand, _, project, _ = stage.block
    return {
        "depthwise": weight.weight.numpy().transpose(2, 3, 1, 0),
        "depthwise_bias": weight.bias.numpy(), "norm_scale": norm_layer.weight.numpy(),
        "norm_bias": norm_layer.bias.numpy(), "expand": expand.weight.numpy().T,
        "expand_bias": expand.bias.numpy(), "project": project.weight.numpy().T,
        "project_bias": project.bias.numpy(), "layer_scale": stage.layer_scale.numpy().reshape(-1),
    }


def mobile_params(stage):
    expand, depthwise, se, project = stage.block
    expand_scale, expand_bias = norm(expand[1])
    depthwise_scale, depthwise_bias = norm(depthwise[1])
    project_scale, project_bias = norm(project[1])
    return {
        "expand": expand[0].weight.numpy()[:, :, 0, 0].T,
        "expand_scale": expand_scale, "expand_bias": expand_bias,
        "depthwise": depthwise[0].weight.numpy().transpose(2, 3, 1, 0),
        "depthwise_scale": depthwise_scale, "depthwise_bias": depthwise_bias,
        "se_reduce": se.fc1.weight.numpy()[:, :, 0, 0].T, "se_reduce_bias": se.fc1.bias.numpy(),
        "se_expand": se.fc2.weight.numpy()[:, :, 0, 0].T, "se_expand_bias": se.fc2.bias.numpy(),
        "project": project[0].weight.numpy()[:, :, 0, 0].T,
        "project_scale": project_scale, "project_bias": project_bias,
    }


def export(model_name, layer, images, output):
    torch.set_num_threads(1)
    if model_name == "convnext":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = convnext_tiny(weights=weights).eval()
        stage = model.features[layer][0]
        params = convnext_params
    else:
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = mobilenet_v3_small(weights=weights).eval()
        stage = model.features[layer]
        params = mobile_params
    paired = []

    def capture(_module, args, y):
        paired.extend((args[0].clone(), y.clone()))

    hook = stage.register_forward_hook(capture)
    with torch.inference_mode():
        inputs = torch.stack([weights.transforms()(Image.open(path).convert("RGB")) for path in images])
        model(inputs)
        x, y = paired
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez(stream, input=x.numpy().transpose(0, 2, 3, 1),
                     reference=y.numpy().transpose(0, 2, 3, 1), **params(stage))
    hook.remove()
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    data = {
        "model": model_name, "layer": layer, "torch": torch.__version__, "checkpoint_url": weights.url,
        "checkpoint_sha256": sha(checkpoint), "fixture_sha256": sha(output),
        "images": [{"name": path.name, "sha256": sha(path)} for path in images],
    }
    output.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("convnext", "mobilenet"))
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    if args.layer not in ({"convnext": (1, 3, 5, 7), "mobilenet": (5, 6, 8, 10, 11)}[args.model]):
        parser.error("Select a two-site stride-one residual block")
    export(args.model, args.layer, args.images, args.output)

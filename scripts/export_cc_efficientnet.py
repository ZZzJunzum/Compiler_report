"""Export frozen EfficientNet-B0 weights, one input, and TorchVision logits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from fusionscope.cc2027.efficientnet_request import CASE


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(source, directory):
    path = directory / f"{CASE}.npz"
    if path.exists():
        raise FileExistsError(path)
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    torch.set_num_threads(1)
    model = efficientnet_b0(weights=weights, progress=False).eval()
    with np.load(source, allow_pickle=False) as arrays:
        image = arrays["inputs"][:1].copy()
    with torch.inference_mode():
        logits = model(torch.from_numpy(image).permute(0, 3, 1, 2)).numpy()
    params = {name: array.numpy() for name, array in model.state_dict().items()
              if not name.endswith("num_batches_tracked")}
    np.savez_compressed(path, image=image, logits=logits, **params)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    path.with_suffix(".json").write_text(json.dumps({
        "weights": weights.name, "checkpoint_url": weights.url, "checkpoint_sha256": digest(checkpoint),
        "input_index": 0, "source_fixture_sha256": digest(source), "fixture_sha256": digest(path),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export(args.source, args.directory)

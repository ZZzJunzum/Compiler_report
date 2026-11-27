"""Export fixed pretrained TorchVision models and independent source outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models import RegNet_X_400MF_Weights, ShuffleNet_V2_X0_5_Weights, regnet_x_400mf, shufflenet_v2_x0_5

from fusionscope.cc2027.vision_requests import TAPS

MODELS = {
    "shufflenetv2-x05": (shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1),
    "regnetx-400mf": (regnet_x_400mf, RegNet_X_400MF_Weights.IMAGENET1K_V1),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(case, source, root):
    constructor, weights = MODELS[case]
    torch.set_num_threads(1)
    model = constructor(weights=weights, progress=False).eval()
    with np.load(source, allow_pickle=False) as data:
        image = data["inputs"][:1].copy()
    sites = {}

    def capture(name):
        def hook(_, inputs, output):
            sites[name] = (output > 0).sum(dim=1).reshape(-1).numpy().astype(np.int32)
        return hook

    for name in TAPS[case]:
        model.get_submodule(name).register_forward_hook(capture(name))
    with torch.inference_mode():
        logits = model(torch.from_numpy(image).permute(0, 3, 1, 2)).numpy()
    arrays = {name: value.detach().numpy() for name, value in model.state_dict().items()
              if not name.endswith("num_batches_tracked")}
    counts = {f"count{i}": sites[name] for i, name in enumerate(TAPS[case])}
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{case}.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, image=image, logits=logits, **counts, **arrays)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    source_metadata = json.loads(source.with_suffix(".json").read_text())
    metadata = {"model": case, "taps": TAPS[case], "torch": torch.__version__,
                "torchvision": torchvision.__version__, "checkpoint_url": weights.url,
                "checkpoint_sha256": sha(checkpoint), "fixture_sha256": sha(path),
                "source_fixture_sha256": source_metadata["fixture_sha256"],
                "input_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "input": source_metadata["images"][0], "source_fixture_index": 0}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=MODELS)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.case, args.source, args.out)

"""Export pretrained weights, source references and fixed canary inputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import tarfile

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torchvision
from torchvision.models import (
    MobileNet_V2_Weights, SqueezeNet1_1_Weights, mobilenet_v2, squeezenet1_1,
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


MODELS = {
    "squeezenet11": (squeezenet1_1, SqueezeNet1_1_Weights.IMAGENET1K_V1),
    "mobilenetv2": (mobilenet_v2, MobileNet_V2_Weights.IMAGENET1K_V1),
}


def export(root, archive):
    torch.set_num_threads(1)
    images, sources = [], []
    rng = random.Random(24011)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:gz") as data:
        classes = {}
        for member in data.getmembers():
            parts = PurePosixPath(member.name).parts
            if member.isfile() and len(parts) == 4 and parts[1] == "val":
                classes.setdefault(parts[2], []).append(member)
        if len(classes) != 10:
            raise ValueError(f"Expected 10 classes, got {len(classes)}")
        for category, members in sorted(classes.items()):
            for index, member in enumerate(rng.sample(sorted(members, key=lambda m: m.name), 8)):
                raw = data.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as image:
                    images.append(image.convert("RGB"))
                sources.append({"path": member.name, "category": category, "calibration": index < 2,
                                "sha256": hashlib.sha256(raw).hexdigest()})

    for model_name, (constructor, weights) in MODELS.items():
        model = constructor(weights=weights).eval()
        transform = weights.transforms()
        x = torch.stack([transform(image) for image in images] +
                        [transform(ImageEnhance.Brightness(image).enhance(0.55)) for image in images])
        with torch.inference_mode():
            reference = torch.cat([model(chunk) for chunk in x.split(8)]).numpy()
        params = {name: value.detach().numpy() for name, value in model.state_dict().items()
                  if not name.endswith("num_batches_tracked")}
        output = root / f"{model_name}.npz"
        with output.open("xb") as stream:
            np.savez_compressed(stream, inputs=x.numpy().transpose(0, 2, 3, 1),
                                reference=reference, **params)
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        metadata = {"model": model_name, "torch": torch.__version__, "torchvision": torchvision.__version__,
                    "checkpoint_url": weights.url, "checkpoint_sha256": sha(checkpoint),
                    "source": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
                    "archive_sha256": sha(archive), "fixture_sha256": sha(output),
                    "images": sources, "low_light_brightness": 0.55}
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    export(args.out, args.archive)

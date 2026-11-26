"""Evaluate a frozen activation monitor on held-out brightness and real exposure pairs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import jax
import numpy as np
from PIL import Image

from fusionscope.ispass2027.telemetry import fixture, program

REPO = "23225114YKW/Low-light-image-enhancement-with-LoL-dataset"
HIGH = "a1c07fceec36787b8aa1c326fcfd0d01916f1f7a"
LOW = "5288986e851e6c7a13bf1fa3e10873421ce636eb"
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
LEVELS = (.80, .55, .30)
PAIRS = 15


def fetch(path, url):
    if not path.is_file():
        with urllib.request.urlopen(url, timeout=35) as source:
            data = source.read()
        path.write_bytes(data)
    return path.read_bytes()


def natural_pairs(cache):
    cache.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, tree in (("high", HIGH), ("low", LOW)):
        url = f"https://api.github.com/repos/{REPO}/git/trees/{tree}"
        entries[name] = {row["path"]: row["sha"] for row in json.loads(fetch(cache / f"{name}.json", url))["tree"]
                         if row["path"].lower().endswith(".png")}
    names = sorted(entries["high"].keys() & entries["low"].keys())[:PAIRS]
    if len(names) != PAIRS:
        raise ValueError(f"Expected {PAIRS} paired images")
    cohort = {}
    for mode in ("high", "low"):
        images = []
        for name in names:
            sha = entries[mode][name]
            path = cache / f"{mode}-{name}"
            url = f"https://raw.githubusercontent.com/{REPO}/HEAD/traindata/{mode}/{name}"
            raw = fetch(path, url)
            if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != sha:
                raise ValueError(f"Paired image hash differs for {mode}/{name}")
            with Image.open(io.BytesIO(raw)) as image:
                image = image.convert("RGB")
                width, height = image.size
                scale = 256 / min(width, height)
                image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.BILINEAR)
                x = round((image.width - 224) / 2)
                y = round((image.height - 224) / 2)
                image = image.crop((x, y, x + 224, y + 224))
                images.append((np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD)
        cohort[mode] = np.asarray(images)
    return cohort, {name: {mode: entries[mode][name] for mode in cohort} for name in names}


def compare(clean, altered, center, threshold):
    left, right = (np.mean(np.abs(x - center), axis=1) for x in (clean, altered))
    order = right[:, None] - left
    return {"pairs": len(left), "false_positives": int(sum(left > threshold)),
            "detections": int(sum(right > threshold)), "paired_increases": int(sum(right > left)),
            "median_delta": float(np.median(right - left)),
            "auc": float(np.mean((order > 0) + .5 * (order == 0)))}


def run(source, cache, with_natural):
    model = source.stem
    images, logits, params, metadata = fixture(source)
    count = len(metadata["images"])
    clean = images[:count]
    calibration = np.array([x["calibration"] for x in metadata["images"]])
    mask = ~calibration
    diagnostic = jax.jit(program(model, "diagnostic")).lower(clean[:1], params).compile()
    compact = jax.jit(program(model, "C")).lower(clean[:1], params).compile()
    _, sites = jax.device_get(diagnostic(clean[:1], params))
    widths = np.asarray([x.size for x in sites])

    def evaluate(rows, references=None):
        output = []
        for i, row in enumerate(rows):
            main, *totals = jax.device_get(compact(row[None], params))
            reference, evidence = jax.device_get(diagnostic(row[None], params))
            np.testing.assert_allclose(main, reference, atol=3e-4, rtol=3e-4)
            if references is not None:
                np.testing.assert_allclose(main[0], references[i], atol=3e-4, rtol=3e-4)
            np.testing.assert_array_equal(totals, [np.count_nonzero(x > 0) for x in evidence])
            output.append(np.asarray(totals) / widths)
        return np.asarray(output)

    values = evaluate(clean, logits[:count])
    center = np.median(values[calibration], axis=0)
    threshold = float(np.quantile(np.mean(np.abs(values[calibration] - center), axis=1), .95))
    pixels = np.clip(np.round((clean[mask] * STD + MEAN) * 255), 0, 255)
    tilted = {f"factor-{level:.2f}": evaluate((np.floor(pixels * level) / 255 - MEAN) / STD)
              for level in LEVELS}
    output = {"model": model, "jax": jax.__version__, "fixture_sha256": metadata["fixture_sha256"],
              "threshold": threshold, "clean_calibration": int(sum(calibration)),
              "input_change": "brightness applied to final 224x224 RGB crop",
              "comparisons": {name: compare(values[mask], altered, center, threshold)
                              for name, altered in tilted.items()}}
    if with_natural:
        pairs, ids = natural_pairs(cache)
        output["natural_exposure"] = compare(evaluate(pairs["high"]), evaluate(pairs["low"]), center, threshold)
        output["natural_pairs"] = ids
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--natural-cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.fixture, args.natural_cache, args.natural_cache is not None), indent=2, allow_nan=False))

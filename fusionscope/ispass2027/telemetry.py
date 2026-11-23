"""Full pretrained vision requests with exact per-location activation telemetry."""
from collections import defaultdict
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from fusionscope.ispass2027.grouped_counts import counts


MODELS = ("squeezenet11", "mobilenetv2")
VARIANTS = ("V0", "S", "J", "G")
SQUEEZE_TAPS = (3, 4, 9, 10)
MOBILE_TAPS = (5, 6, 15, 16)


def fixture(path):
    metadata = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != metadata["fixture_sha256"]:
        raise ValueError(f"Fixture hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        images, reference = data["inputs"], data["reference"]
        arrays = {key: data[key] for key in data.files if key not in ("inputs", "reference")}
    if images.shape != (160, 224, 224, 3) or reference.shape != (160, 1000):
        raise ValueError("Unexpected fixed input or logits shape")
    return images, reference, jax.device_put(arrays), metadata


def conv(x, params, prefix, stride=1, pad=0, groups=1):
    kernel = params[prefix + ".weight"].transpose(2, 3, 1, 0)
    y = jax.lax.conv_general_dilated(
        x, kernel, (stride, stride), ((pad, pad), (pad, pad)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"), feature_group_count=groups,
    )
    bias = params.get(prefix + ".bias")
    return y if bias is None else y + bias


def squeeze_net(x, params):
    x = jax.nn.relu(conv(x, params, "features.0", stride=2))
    sites = []
    for index in range(2, 13):
        if index in (2, 5, 8):
            # torchvision's ceil-mode pool can include a partial final window.
            padding = ((0, 0), (0, 1 - x.shape[1] % 2), (0, 1 - x.shape[2] % 2), (0, 0))
            x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 3, 3, 1),
                                      (1, 2, 2, 1), padding)
            continue
        prefix = f"features.{index}"
        squeezed = jax.nn.relu(conv(x, params, prefix + ".squeeze"))
        one = jax.nn.relu(conv(squeezed, params, prefix + ".expand1x1"))
        three = jax.nn.relu(conv(squeezed, params, prefix + ".expand3x3", pad=1))
        if index in SQUEEZE_TAPS:
            sites.extend((one, three))
        x = jnp.concatenate((one, three), axis=-1)
    logits = jnp.mean(jax.nn.relu(conv(x, params, "classifier.1")), axis=(1, 2))
    return logits, tuple(sites)


def batch_norm(x, params, prefix):
    mean, variance, scale, shift = (params[f"{prefix}.{key}"]
                                   for key in ("running_mean", "running_var", "weight", "bias"))
    return (x - mean) * jax.lax.rsqrt(variance + 1e-5) * scale + shift


def mobile_net(x, params):
    def relu6_conv(value, prefix, stride=1, pad=0, groups=1):
        value = conv(value, params, prefix + ".0", stride, pad, groups)
        return jnp.clip(batch_norm(value, params, prefix + ".1"), 0, 6)

    x = relu6_conv(x, "features.0", stride=2, pad=1)
    sites = []
    for index in range(1, 18):
        prefix = f"features.{index}.conv"
        stride = 2 if index in (2, 4, 7, 14) else 1
        expanded = x if index == 1 else relu6_conv(x, prefix + ".0")
        offset = int(index != 1)
        depthwise = relu6_conv(expanded, f"{prefix}.{offset}", stride, 1, expanded.shape[-1])
        if index in MOBILE_TAPS:
            sites.extend((expanded, depthwise))
        projected = conv(depthwise, params, f"{prefix}.{offset + 1}")
        projected = batch_norm(projected, params, f"{prefix}.{offset + 2}")
        x = x + projected if stride == 1 and x.shape == projected.shape else projected
    x = jnp.mean(relu6_conv(x, "features.18"), axis=(1, 2))
    logits = x @ params["classifier.1.weight"].T + params["classifier.1.bias"]
    return logits, tuple(sites)


def program(model, variant):
    model_fn = {"squeezenet11": squeeze_net, "mobilenetv2": mobile_net}[model]

    def request(image, params):
        logits, sites = model_fn(image, params)
        if variant == "V0":
            return (logits,)
        if variant == "diagnostic":
            return logits, sites
        if variant == "C":
            return logits, *(jnp.sum(value > 0, dtype=jnp.int32) for value in sites)
        groups = defaultdict(list)
        for index, value in enumerate(sites):
            groups[value.shape].append((index, value.reshape((-1, value.shape[-1]))))
        result = [None] * len(sites)
        for entries in groups.values():
            group_counts = counts(tuple(value for _, value in entries), variant)
            for (index, _), count in zip(entries, group_counts, strict=True):
                result[index] = count
        return logits, *result

    return request

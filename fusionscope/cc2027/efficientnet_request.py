"""Pretrained EfficientNet-B0 logits with a TorchVision reference fixture."""
import hashlib
import json


CASE = "efficientnet-b0-logits"
# TorchVision stage repetition, first stride, and depthwise kernel.
STAGES = ((1, 1, 3), (2, 2, 3), (2, 2, 5), (3, 2, 3),
          (3, 1, 5), (4, 2, 5), (1, 1, 3))


def forward(image, params, *, packed_classifier=False):
    import jax
    import jax.numpy as jnp

    from fusionscope.ispass2027.telemetry import batch_norm, conv

    def normalized(value, name, stride=1, pad=0, groups=1, activate=True):
        value = conv(value, params, name + ".0", stride, pad, groups)
        value = batch_norm(value, params, name + ".1")
        return jax.nn.silu(value) if activate else value

    value = normalized(image, "features.0", stride=2, pad=1)
    for stage, (depth, first_stride, kernel) in enumerate(STAGES, 1):
        for block in range(depth):
            prefix = f"features.{stage}.{block}.block"
            stride = first_stride if block == 0 else 1
            residual = value
            depthwise = int(stage != 1)
            if depthwise:
                value = normalized(value, prefix + ".0")
            value = normalized(value, f"{prefix}.{depthwise}", stride, kernel // 2, value.shape[-1])
            pooled = jnp.mean(value, axis=(1, 2), keepdims=True)
            excite = f"{prefix}.{depthwise + 1}"
            pooled = jax.nn.silu(conv(pooled, params, excite + ".fc1"))
            value = value * jax.nn.sigmoid(conv(pooled, params, excite + ".fc2"))
            value = normalized(value, f"{prefix}.{depthwise + 2}", activate=False)
            if stride == 1 and value.shape == residual.shape:
                value += residual
    value = jnp.mean(normalized(value, "features.8"), axis=(1, 2))
    weight = params["classifier.1.weight"]
    return (value @ (weight if packed_classifier else weight.T) + params["classifier.1.bias"],)


def request(assets):
    import jax
    import numpy as np

    path = assets / "vision-extension" / f"{CASE}.npz"
    manifest = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["fixture_sha256"]:
        raise ValueError("EfficientNet fixture digest differs")
    with np.load(path, allow_pickle=False) as arrays:
        reference = arrays["logits"]
        params = {key: arrays[key] for key in arrays.files if key not in ("image", "logits")}
        inputs = jax.device_put((arrays["image"], params))
    return {"file": path.name, "sha256": digest}, inputs, forward, (reference,)

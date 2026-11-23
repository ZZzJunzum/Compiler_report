"""Complete ResNet-18 inference with two per-location preactivation counts."""

import jax
import jax.numpy as jnp
import numpy as np


def fixture(path):
    with np.load(path, allow_pickle=False) as archive:
        inputs = archive["input"]
        reference = archive["reference"]
        weights = tuple(archive[f"p{i}"] for i in range(len(archive.files) - 2))
    if inputs.ndim != 4 or inputs.shape[-1] != 3 or reference.shape != (inputs.shape[0], 1000):
        raise ValueError("Expected NHWC images and ImageNet logits")
    return tuple(jax.device_put(array) for array in (inputs, *weights)), reference


def convolution(x, filter_, stride, pad):
    return jax.lax.conv_general_dilated(
        x, filter_, (stride, stride), ((pad, pad), (pad, pad)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def program(key):
    from fusionscope.cpu_cost.workloads import observe
    from fusionscope.partition.workloads import packed_counts
    from fusionscope.ispass2027.narrow_counts import narrow_counts

    def forward(x, *arguments):
        params = iter(arguments)

        def conv_norm(value, stride, pad):
            filter_, scale, shift = next(params), next(params), next(params)
            return convolution(value, filter_, stride, pad) * scale + shift

        y = jax.nn.relu(conv_norm(x, 2, 3))
        y = jax.lax.reduce_window(
            y, -jnp.inf, jax.lax.max, (1, 3, 3, 1), (1, 2, 2, 1),
            ((0, 0), (1, 1), (1, 1), (0, 0)),
        )
        for stage in range(4):
            for block in range(2):
                stride = 2 if stage > 0 and block == 0 else 1
                first = conv_norm(y, stride, 1)
                activated = jax.nn.relu(first)
                path = conv_norm(activated, 1, 1)
                shortcut = conv_norm(y, 2, 0) if stride == 2 else y
                second = path + shortcut
                y = jax.nn.relu(second)
                if stage == block == 0:
                    sites = (activated, y) if key == "R" else (first, second)
        logits = jnp.mean(y, axis=(1, 2)) @ next(params) + next(params)
        if key == "V0":
            return (logits,)
        if key == "diagnostic":
            return logits, sites
        rows = tuple(site.reshape((-1, site.shape[-1])) for site in sites)
        if key == "P":
            return logits, *packed_counts(*rows)
        if key == "N":
            return logits, *narrow_counts(rows)
        return logits, *observe(rows, "row", key in ("J", "R"))

    return forward

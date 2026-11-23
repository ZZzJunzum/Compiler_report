"""Two observation sites in a pretrained torchvision ResNet-18 basic block."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def convolution(x, weight, stride):
    return jax.lax.conv_general_dilated(
        x, weight, (stride, stride), ((1, 1), (1, 1)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def block(x, weight1, weight2, scale1, shift1, scale2, shift2):
    first = convolution(x, weight1, 1) * scale1 + shift1
    second = convolution(jax.nn.relu(first), weight2, 1) * scale2 + shift2 + x
    return jax.nn.relu(second), (first, second)


def fixture(path):
    with np.load(Path(path), allow_pickle=False) as data:
        arguments = tuple(np.asarray(data[name]) for name in (
            "input", "weight1", "weight2", "scale1", "shift1", "scale2", "shift2",
        ))
        reference = np.asarray(data["reference"])
    x, weight1, weight2, *batch_norm = arguments
    if (
        x.ndim != 4 or reference.shape != x.shape
        or weight1.shape != (3, 3, x.shape[-1], x.shape[-1])
        or weight2.shape != weight1.shape
        or any(p.shape != (x.shape[-1],) for p in batch_norm)
        or any(p.dtype != np.float32 or not np.isfinite(p).all() for p in (*arguments, reference))
    ):
        raise ValueError("Expected a finite float32 ResNet basic block fixture")
    return tuple(jax.device_put(p) for p in arguments), reference


def program(key):
    from fusionscope.cpu_cost.workloads import observe

    def forward(*args):
        main, sites = block(*args)
        if key == "V0":
            return (main,)
        if key == "diagnostic":
            return main, sites
        # Flatten only the independent sample/spatial axes. Each count is
        # over channels at one spatial position and retains its row order.
        sites = tuple(jnp.reshape(z, (-1, z.shape[-1])) for z in sites)
        return main, *observe(sites, "row", key == "J")

    return forward

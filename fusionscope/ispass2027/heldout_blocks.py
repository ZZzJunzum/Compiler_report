"""Pretrained ConvNeXt-Tiny and MobileNetV3-Small confirmation blocks."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


CONVNEXT = ("depthwise", "depthwise_bias", "norm_scale", "norm_bias",
            "expand", "expand_bias", "project", "project_bias", "layer_scale")
MOBILENET = ("expand", "expand_scale", "expand_bias", "depthwise", "depthwise_scale", "depthwise_bias",
             "se_reduce", "se_reduce_bias", "se_expand", "se_expand_bias", "project", "project_scale",
             "project_bias")


def fixture(path, names):
    with np.load(Path(path), allow_pickle=False) as arrays:
        x, reference = (np.asarray(arrays[key]) for key in ("input", "reference"))
        args = (x, *(np.asarray(arrays[key]) for key in names))
    if x.ndim != 4 or x.shape != reference.shape or not all(
        item.dtype == np.float32 and np.isfinite(item).all() for item in (*args, reference)
    ):
        raise ValueError("Expected finite NHWC features, matching output, and float32 weights")
    return tuple(jax.device_put(arg) for arg in args), reference


def depthwise(x, weight):
    pad = weight.shape[0] // 2
    return jax.lax.conv_general_dilated(
        x, weight, (1, 1), ((pad, pad), (pad, pad)),
        feature_group_count=x.shape[-1], dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def convnext(x, weight, bias, norm_scale, norm_bias, expand, expand_bias, project, project_bias, scale):
    first = depthwise(x, weight) + bias
    centered = first - jnp.mean(first, axis=-1, keepdims=True)
    inverse_std = jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-6)
    normalized = centered * inverse_std * norm_scale + norm_bias
    hidden = jax.nn.gelu(normalized @ expand + expand_bias, approximate=False)
    second = hidden @ project + project_bias
    return x + second * scale, (first, second)


def mobilenet(x, expand, expand_scale, expand_bias, weight, depthwise_scale, depthwise_bias,
              se_reduce, se_reduce_bias, se_expand, se_expand_bias, project, project_scale, project_bias):
    first = (x @ expand) * expand_scale + expand_bias
    second = depthwise(jax.nn.hard_swish(first), weight) * depthwise_scale + depthwise_bias
    features = jax.nn.hard_swish(second)
    pooled = jnp.mean(features, axis=(1, 2), keepdims=True)
    se = jax.nn.hard_sigmoid(jax.nn.relu(pooled @ se_reduce + se_reduce_bias) @ se_expand + se_expand_bias)
    return x + (features * se) @ project * project_scale + project_bias, (first, second)


def program(block, key):
    from fusionscope.cpu_cost.workloads import observe

    def forward(*args):
        y, sites = block(*args)
        if key == "V0":
            return (y,)
        if key == "diagnostic":
            return y, sites
        rows = tuple(site.reshape((-1, site.shape[-1])) for site in sites)
        return y, *observe(rows, "row", key == "J")

    return forward

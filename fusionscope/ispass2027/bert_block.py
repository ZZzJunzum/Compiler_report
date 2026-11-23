"""Two pretrained BERT encoder layers with per-token FFN activation counts."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


LINEARS = ("query", "key", "value", "attention", "expand", "project")
NORMS = ("attention_norm", "output_norm")
NAMES = tuple(
    f"{layer}_{name}_{parameter}"
    for layer in range(2) for name in (*LINEARS, *NORMS) for parameter in ("weight", "bias")
)


def fixture(path):
    with np.load(Path(path), allow_pickle=False) as data:
        x, mask, reference = (np.asarray(data[name]) for name in ("input", "mask", "reference"))
        parameters = tuple(np.asarray(data[name]) for name in NAMES)
    if x.ndim != 3 or x.shape[-1] != 128 or x.shape != reference.shape or mask.shape != x.shape[:2]:
        raise ValueError("Expected BERT-Tiny embeddings, matching mask and reference")
    if not mask.any(axis=1).all() or not all(
        p.dtype == np.float32 and np.isfinite(p).all() for p in (x, reference, *parameters)
    ):
        raise ValueError("Expected finite float32 encoder tensors and a nonempty mask")
    return tuple(jax.device_put(p) for p in (x, mask.astype(bool), *parameters)), reference


def layer(x, mask, params, *, observe_attention=False):
    def linear(z, index):
        return z @ params[2 * index] + params[2 * index + 1]

    def norm(z, index):
        centered = z - jnp.mean(z, axis=-1, keepdims=True)
        scale = jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-12)
        return centered * scale * params[2 * index] + params[2 * index + 1]

    def heads(z):
        return z.reshape((*z.shape[:2], 2, 64)).transpose(0, 2, 1, 3)

    projections = tuple(linear(x, i) for i in range(3))
    query, key, value = map(heads, projections)
    logits = jnp.einsum("bhtd,bhsd->bhts", query, key) * 0.125
    weights = jax.nn.softmax(jnp.where(mask[:, None, None, :], logits, -jnp.inf), axis=-1)
    context = jnp.einsum("bhts,bhsd->bhtd", weights, value).transpose(0, 2, 1, 3).reshape(x.shape)
    projected = linear(context, 3)
    attention = norm(x + projected, 6)
    expanded = linear(attention, 4)
    y = norm(attention + linear(jax.nn.gelu(expanded, approximate=False), 5), 7)
    return y, (*projections, projected) if observe_attention else expanded


def program(key):
    from fusionscope.cpu_cost.workloads import observe

    def forward(x, mask, *params):
        z, first = layer(x, mask, params[:16])
        y, second = layer(z, mask, params[16:])
        if key == "V0":
            return (y,)
        if key == "diagnostic":
            return y, (first, second)
        rows = [z.reshape((-1, z.shape[-1])) for z in (first, second)]
        return y, *observe(rows, "row", key == "J")

    return forward

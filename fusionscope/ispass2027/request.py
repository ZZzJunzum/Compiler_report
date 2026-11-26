"""Complete BERT-Tiny token requests with exact per-token activation telemetry."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fusionscope.ispass2027.bert_block import NAMES, layer


EMBEDDINGS = ("word_table", "position_table", "type_table", "embedding_scale", "embedding_bias")


def fixture(path):
    with np.load(Path(path), allow_pickle=False) as data:
        inputs = tuple(data[key] for key in ("token_ids", "token_types", "mask"))
        weights = tuple(data[key] for key in (*EMBEDDINGS, *NAMES))
        reference = data["reference"]
    tokens, types, mask = inputs
    if tokens.ndim != 2 or types.shape != tokens.shape or mask.shape != tokens.shape:
        raise ValueError("Token IDs, types and attention mask need the same rank-two shape")
    if not mask.any(axis=1).all() or reference.shape != (*tokens.shape, 128):
        raise ValueError("Invalid attention mask or reference output")
    arrays = (tokens.astype(np.int32), types.astype(np.int32), mask.astype(bool), *weights)
    return tuple(jax.device_put(array) for array in arrays), reference


def program(key, *, observe_attention=False):
    from fusionscope.cpu_cost.workloads import observe
    from fusionscope.partition.workloads import packed_counts
    from fusionscope.ispass2027.narrow_counts import narrow_counts
    from fusionscope.ispass2027.grouped_counts import counts

    def forward(tokens, types, mask, word, position, token_type, scale, bias, *params):
        x = word[tokens] + token_type[types] + position[:tokens.shape[1]]
        centered = x - jnp.mean(x, axis=-1, keepdims=True)
        normalized = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-12)
        hidden, first = layer(normalized * scale + bias, mask, params[:16], observe_attention=observe_attention)
        result, second = layer(hidden, mask, params[16:], observe_attention=observe_attention)
        if key == "V0":
            return (result,)
        sites = (*first, *second) if observe_attention else (first, second)
        if key == "diagnostic":
            return result, sites
        rows = tuple(site.reshape((-1, site.shape[-1])) for site in sites)
        if key == "C":
            return result, *(jnp.sum(row > 0, dtype=jnp.int32) for row in rows)
        if observe_attention:
            return result, *counts(rows, key)
        if key == "P":
            return result, *packed_counts(*rows)
        if key == "N":
            return result, *narrow_counts(rows)
        return result, *observe(rows, "row", key == "J")

    return forward

"""Exact observer schedules that expose different grouping and tiling choices."""

import jax
import jax.numpy as jnp


def _reduce(rows, tile=None):
    masks = tuple((row > 0).astype(jnp.int32) for row in rows)
    if tile is not None:
        width = masks[0].shape[-1]
        padding = (-width) % tile
        masks = tuple(jnp.pad(mask, ((0, 0), (0, padding))).reshape(mask.shape[0], -1, tile)
                      for mask in masks)

    if len(masks) == 1:
        counts = (jnp.sum(masks[0], axis=-1, dtype=jnp.int32),)
    else:
        def combine(left, right):
            return tuple(a + b for a, b in zip(left, right, strict=True))

        counts = jax.lax.reduce(masks, (jnp.int32(0),) * len(masks), combine,
                                (masks[0].ndim - 1,))
    return counts if tile is None else tuple(jnp.sum(x, axis=-1, dtype=jnp.int32) for x in counts)


def counts(rows, schedule):
    """Keep one exact int32 output vector per input and preserve site order."""
    if not rows or any(row.ndim != 2 or row.shape != rows[0].shape for row in rows):
        raise ValueError("Expected nonempty row matrices with a common shape")
    if not 0 < rows[0].shape[1] <= 2**31 - 1:
        raise ValueError("Row count must fit in signed int32")
    if schedule == "S":
        return tuple(_reduce((row,))[0] for row in rows)
    if schedule == "J":
        return _reduce(rows)
    if schedule == "G":
        return tuple(result for offset in range(0, len(rows), 2)
                     for result in _reduce(rows[offset:offset + 2]))
    if schedule == "T":
        return _reduce(rows, tile=32)
    raise ValueError(f"Unknown schedule: {schedule}")

"""Use unsigned 16-bit intermediates when the row length bounds both counts."""

import jax
import jax.numpy as jnp


def narrow_counts(rows):
    left, right = rows
    if left.shape != right.shape or left.shape[-1] > 65535:
        raise ValueError("The narrow exact-count contract requires equal widths up to 65535")
    values = tuple((row > 0).astype(jnp.uint16) for row in rows)
    zero = jnp.uint16(0)

    def combine(a, b):
        return a[0] + b[0], a[1] + b[1]

    return tuple(x.astype(jnp.int32) for x in jax.lax.reduce(values, (zero, zero), combine, (1,)))

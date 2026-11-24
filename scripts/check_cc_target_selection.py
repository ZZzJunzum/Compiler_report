"""Exercise the selector on compiled HLO for unsupported target shapes."""
from ast import literal_eval

import jax
import jax.numpy as jnp

from fusionscope.cc2027.partition_probe import select_target


def shared(x):
    value = jnp.max(jnp.abs(x * 1.125 + 0.125), axis=1)
    return jnp.square(value), value


def ambiguous(x, y):
    return (x + 1, jnp.max(jnp.abs(x * 1.125 + 0.125), axis=1),
            jnp.max(jnp.abs(y * 1.125 + 0.125), axis=1))


def unrelated(x):
    return jnp.square(x), x + 1


def main():
    x = jnp.ones((288, 160), dtype=jnp.float32)
    y = jnp.ones((512, 384), dtype=jnp.float32)
    for function, args in ((shared, (x,)), (ambiguous, (x, y)), (unrelated, (x,))):
        hlo = jax.jit(function).lower(*args).compile().as_text()
        try:
            select_target(hlo)
        except ValueError as error:
            prefix = "Expected one auxiliary-only reduction fusion, found "
            if not str(error).startswith(prefix):
                raise
            candidates = literal_eval(str(error)[len(prefix):])
            expected = 2 if function is ambiguous else 0
            if len(candidates) != expected:
                raise ValueError(f"Expected {expected} compiled candidates") from error
            print(function.__name__, str(error))
        else:
            raise ValueError(f"An ineligible {function.__name__} program was accepted")


if __name__ == "__main__":
    main()

"""Additional pretrained vision requests for the CPU diagnostic benchmark."""
import hashlib
import json

MODELS = ("shufflenetv2-x05", "regnetx-400mf")
TAPS = {
    "shufflenetv2-x05": ("stage2.0.branch2", "stage2.3.branch2",
                         "stage3.0.branch2", "stage3.7.branch2"),
    "regnetx-400mf": ("trunk_output.block2.block2-0.f.b", "trunk_output.block2.block2-1.f.b",
                      "trunk_output.block3.block3-0.f.b", "trunk_output.block3.block3-1.f.b"),
}


def program(model, diagnostic=False, *, packed_classifier=False):
    import jax
    import jax.numpy as jnp

    from fusionscope.ispass2027.grouped_counts import counts
    from fusionscope.ispass2027.telemetry import batch_norm, conv

    def normalized(x, params, prefix, stride=1, pad=0, groups=1):
        return batch_norm(conv(x, params, prefix + ".0", stride, pad, groups), params, prefix + ".1")

    def shuffle(x, params):
        x = jax.nn.relu(normalized(x, params, "conv1", 2, 1))
        x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 3, 3, 1), (1, 2, 2, 1),
                                  ((0, 0), (1, 1), (1, 1), (0, 0)))
        taps = {}
        for stage, depth in ((2, 4), (3, 8), (4, 4)):
            for index in range(depth):
                block = f"stage{stage}.{index}"
                stride = 1 if index else 2
                if stride == 1:
                    left, right = jnp.split(x, 2, axis=-1)
                else:
                    branch = block + ".branch1"
                    left = normalized(x, params, branch, stride, 1, x.shape[-1])
                    left = jax.nn.relu(batch_norm(conv(left, params, branch + ".2"),
                                                  params, branch + ".3"))
                    right = x
                branch = block + ".branch2"
                right = jax.nn.relu(normalized(right, params, branch))
                right = batch_norm(conv(right, params, branch + ".3", stride, 1, right.shape[-1]),
                                   params, branch + ".4")
                right = jax.nn.relu(batch_norm(conv(right, params, branch + ".5"), params, branch + ".6"))
                if branch in TAPS[model]:
                    taps[branch] = right
                x = jnp.concatenate((left, right), axis=-1)
                x = x.reshape((*x.shape[:-1], 2, x.shape[-1] // 2)).swapaxes(-1, -2).reshape(x.shape)
        x = jax.nn.relu(normalized(x, params, "conv5"))
        return x, taps

    def regnet(x, params):
        x = jax.nn.relu(normalized(x, params, "stem", 2, 1))
        taps = {}
        blocks = tuple(sorted(
            (key.removesuffix(".f.a.0.weight") for key in params if key.endswith(".f.a.0.weight")),
            key=lambda name: (name.split(".")[1], int(name.split("-")[-1])),
        ))
        for block in blocks:
            stride = 2 if block.endswith("-0") else 1
            value = jax.nn.relu(normalized(x, params, block + ".f.a"))
            name = block + ".f.b"
            groups = value.shape[-1] // params[name + ".0.weight"].shape[1]
            value = jax.nn.relu(normalized(value, params, name, stride, 1, groups))
            if name in TAPS[model]:
                taps[name] = value
            value = normalized(value, params, block + ".f.c")
            skip = normalized(x, params, block + ".proj", stride) if block + ".proj.0.weight" in params else x
            x = jax.nn.relu(value + skip)
        return x, taps

    forward = {"shufflenetv2-x05": shuffle, "regnetx-400mf": regnet}[model]

    def request(image, params):
        x, taps = forward(image, params)
        x = jnp.mean(x, axis=(1, 2))
        weight = params["fc.weight"]
        logits = x @ (weight if packed_classifier else weight.T) + params["fc.bias"]
        values = tuple(taps[name] for name in TAPS[model])
        if diagnostic:
            return logits, values
        rows = tuple(value.reshape((-1, value.shape[-1])) for value in values)
        return logits, *counts(rows[:2], "J"), *counts(rows[2:], "J")

    return request


def request(model, assets):
    import jax
    import numpy as np

    path = assets / "vision-extension" / f"{model}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != metadata["fixture_sha256"] or tuple(metadata["taps"]) != TAPS[model]:
        raise ValueError(f"Unexpected fixture provenance for {model}")
    with np.load(path, allow_pickle=False) as data:
        image, logits = data["image"], data["logits"]
        source_counts = tuple(data[f"count{i}"] for i in range(len(TAPS[model])))
        params = {key: data[key] for key in data.files if key not in
                  {"image", "logits", *(f"count{i}" for i in range(len(TAPS[model])))}}
    inputs = jax.device_put((image, params))
    main, sites = jax.device_get(jax.jit(program(model, diagnostic=True))(*inputs))
    np.testing.assert_allclose(main, logits, rtol=3e-4, atol=3e-4)
    reference_counts = tuple(np.count_nonzero(value > 0, axis=-1).reshape(-1).astype(np.int32)
                             for value in sites)
    provenance = {"file": path.name, "sha256": digest, "source_logits_max_abs_error": float(np.max(abs(main - logits))),
                  "source_count_mismatched_locations": [int(np.count_nonzero(a != b))
                                                        for a, b in zip(source_counts, reference_counts, strict=True)]}
    return provenance, inputs, program(model), (main, *reference_counts)

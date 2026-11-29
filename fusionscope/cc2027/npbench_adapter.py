"""Load unchanged, revision-pinned NPBench JAX kernels and NumPy references."""
import hashlib
import importlib.util
import json
from pathlib import Path

REVISION = "f2d7f27d87ba4881991e62c18a607aa6ba52b260"
NAMES = ("softmax", "compute", "arc_distance", "go_fast", "atax", "bicg", "mvt",
         "gesummv", "gemm", "k2mm", "k3mm", "doitgen", "hdiff", "covariance",
         "correlation", "jacobi_2d")
LARGE_NAMES = ("softmax", "hdiff", "covariance", "correlation")
LARGE_CASES = tuple(f"npbench-{name}-M" for name in LARGE_NAMES)
CASES = tuple(f"npbench-{name}-S" for name in NAMES)
EXTENDED_NAMES = (
    'adi', 'azimint_hist', 'azimint_naive', 'cavity_flow', 'channel_flow',
    'cholesky', 'cholesky2', 'contour_integral', 'conv2d_bias', 'crc16',
    'deriche', 'durbin', 'fdtd_2d', 'floyd_warshall', 'gemver', 'gramschmidt',
    'heat_3d', 'jacobi_1d', 'lenet', 'lu', 'ludcmp', 'mandelbrot1',
    'mandelbrot2', 'mlp', 'nbody', 'nussinov', 'resnet',
    'scattering_self_energies', 'seidel_2d', 'spmv', 'stockham_fft', 'symm',
    'syr2k', 'syrk', 'trisolv', 'trmm', 'vadv',
)
EXTENDED_CASES = tuple(f'npbench-{name}-S' for name in EXTENDED_NAMES)
DYNAMIC_SCALARS = {
    'mandelbrot1': ('xmin', 'xmax', 'ymin', 'ymax', 'horizon'),
    'mandelbrot2': ('xmin', 'xmax', 'ymin', 'ymax', 'horizon'),
    'nbody': ('dt', 'G', 'softening'),
    'softmax': (),  # Identical-policy control, not an additional algorithm.
}
DYNAMIC_CASES = tuple(f'npbench-{name}-S-dynamic' for name in DYNAMIC_SCALARS)


def module(path):
    spec = importlib.util.spec_from_file_location("npbench_" + path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def request(case, assets):
    import jax
    import numpy as np

    if case not in (*CASES, *LARGE_CASES, *EXTENDED_CASES, *DYNAMIC_CASES):
        raise ValueError(f"Unfrozen public case: {case}")
    jax.config.update("jax_enable_x64", True)
    dynamic_policy = case.endswith('-dynamic')
    name, preset = case.removesuffix('-dynamic').removeprefix("npbench-").rsplit("-", 1)
    root = assets / "npbench"
    revision = (root / "REVISION").read_text().strip()
    if revision != REVISION:
        raise ValueError("NPBench revision differs from the frozen source")
    config_path = root / "bench_info" / f"{name}.json"
    config = json.loads(config_path.read_text())["benchmark"]
    directory = root / "npbench/benchmarks" / config["relative_path"]
    paths = [config_path, directory / f'{config["module_name"]}.py',
             directory / f'{config["module_name"]}_numpy.py',
             directory / f'{config["module_name"]}_jax.py']
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    parameters = config["parameters"][preset]
    init = config.get("init")
    if init is None:
        values = dict(parameters)
    else:
        legacy_rng = np.random.get_state() if name == 'mlp' else None
        try:
            # Upstream MLP alone also uses the unseeded legacy RNG for its
            # input. Seed that initializer call without changing its kernel.
            if legacy_rng is not None:
                np.random.seed(23717)
            initialized = getattr(module(paths[1]), init["func_name"])(*(parameters[key] for key in init["input_args"]))
        finally:
            if legacy_rng is not None:
                np.random.set_state(legacy_rng)
        initialized = (initialized,) if len(init["output_args"]) == 1 else initialized
        values = {**parameters, **dict(zip(init["output_args"], initialized, strict=True))}
    names = config["input_args"]
    # Preset parameters stay static, including physical/region constants.
    # Initialized NumPy arrays and NumPy scalar coefficients are dynamic.
    dynamic = [key for key in names if isinstance(values[key], (np.ndarray, np.generic))]
    if dynamic_policy:
        dynamic = [key for key in names if key in dynamic or key in DYNAMIC_SCALARS[name]]
    input_arrays = tuple(np.asarray(values[key]) for key in dynamic)
    input_hash = hashlib.sha256()
    for key, array in zip(dynamic, input_arrays, strict=True):
        input_hash.update(key.encode())
        input_hash.update(str((array.shape, str(array.dtype))).encode())
        input_hash.update(np.ascontiguousarray(array).tobytes())
    reference_values = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in values.items()}
    reference_fn = getattr(module(paths[2]), config["func_name"])
    reference = reference_fn(*(reference_values[key] for key in names))
    output_override = {
        'doitgen': ['A'], 'gemver': ['A', 'x', 'w'], 'trisolv': ['x'],
        'fdtd_2d': ['ex', 'ey', 'hz', '_fict_'],
        'scattering_self_energies': ['Sigma'],
    }.get(name)
    if reference is None:
        # Align named NumPy mutations with the unchanged JAX return contract.
        output_names = output_override or config["output_args"]
        if not output_names:
            raise ValueError("NumPy reference has no declared or known in-place outputs")
        reference = tuple(reference_values[key] for key in output_names)
    elif not isinstance(reference, tuple):
        reference = (reference,)
    reference = tuple(np.asarray(value) for value in reference)
    kernel = getattr(module(paths[3]), config["func_name"])

    def forward(*args):
        data = {**values, **dict(zip(dynamic, args, strict=True))}
        result = kernel(*(data[key] for key in names))
        return result if isinstance(result, tuple) else (result,)

    provenance = {
        "file": f"NPBench/{name}/{preset}", "sha256": input_hash.hexdigest(),
        "upstream_revision": revision, "source_hashes": hashes, "preset": preset,
        "parameters": parameters,
        "inputs": {key: {"shape": list(a.shape), "dtype": str(a.dtype)}
                   for key, a in zip(dynamic, input_arrays, strict=True)},
        "reference_output_override": output_override,
        # vadv returns three scratch arrays plus its specified observable.
        # Preserve all four runtime outputs; validate the defined observable.
        "reference_output_indices": [3] if name == 'vadv' else None,
        "initializer_legacy_seed": 23717 if name == 'mlp' else None,
    }
    if dynamic_policy:
        provenance['dynamic_preset_scalars'] = list(DYNAMIC_SCALARS[name])
    return provenance, jax.device_put(input_arrays), forward, reference

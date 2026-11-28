"""Export a fixed multi-input source reference for classifier prepacking."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models import efficientnet_b0, shufflenet_v2_x0_5

from fusionscope.cc2027.vision_requests import TAPS


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export(assets, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    source = assets / 'telemetry/squeezenet11.npz'
    metadata = json.loads(source.with_suffix('.json').read_text())
    if digest(source) != metadata['fixture_sha256']:
        raise ValueError('Source image fixture changed')
    natural = [2 + 8 * k for k in range(10)]
    indices = [*natural, *(i + 80 for i in natural)]
    if any(metadata['images'][i]['calibration'] for i in natural):
        raise ValueError('Expected non-calibration source images')
    if len({metadata['images'][i]['category'] for i in natural}) != 10:
        raise ValueError('Expected one natural input from each class')
    with np.load(source, allow_pickle=False) as data:
        images = data['inputs'][indices].copy()
    np.savez_compressed(out / 'inputs.npz', images=images)
    records = {}
    for name, constructor in (('shufflenetv2-x05', shufflenet_v2_x0_5),
                              ('efficientnet-b0-logits', efficientnet_b0)):
        fixture = assets / 'vision-extension' / (name + '.npz')
        original = json.loads(fixture.with_suffix('.json').read_text())
        if digest(fixture) != original['fixture_sha256']:
            raise ValueError('Source parameter fixture changed')
        model = constructor(weights=None).eval()
        state = model.state_dict()
        with np.load(fixture, allow_pickle=False) as data:
            keys = {k for k in state if not k.endswith('num_batches_tracked')}
            if not keys <= set(data.files):
                raise ValueError('Incomplete source checkpoint')
            for key in keys:
                state[key] = torch.from_numpy(data[key].copy())
            original_image, original_logits = data['image'], data['logits']
        model.load_state_dict(state, strict=True)
        with torch.inference_mode():
            checked = model(torch.from_numpy(original_image).permute(0, 3, 1, 2)).numpy()
        np.testing.assert_allclose(checked, original_logits, rtol=1e-5, atol=1e-5)
        captured = {}
        handles = []
        if name == 'shufflenetv2-x05':
            def capture(key):
                def hook(module, args, output):
                    captured[key] = (output > 0).sum(dim=1).flatten(1).numpy().astype(np.int32)
                return hook
            for key in TAPS[name]:
                handles.append(model.get_submodule(key).register_forward_hook(capture(key)))
        logits, counts = [], {key: [] for key in captured}
        if handles:
            counts = {key: [] for key in TAPS[name]}
        for image in images:
            with torch.inference_mode():
                logits.append(model(torch.from_numpy(image[None]).permute(0, 3, 1, 2)).numpy()[0])
            for key in counts:
                counts[key].append(captured[key][0])
        for handle in handles:
            handle.remove()
        target = out / (name + '.npz')
        np.savez_compressed(target, logits=np.stack(logits),
                            **{f'count{i}': np.stack(counts[key]) for i, key in enumerate(counts)})
        records[name] = {'parameter_fixture_sha256': digest(fixture),
                         'source_checkpoint_sha256': original['checkpoint_sha256'],
                         'reference_sha256': digest(target)}
    (out / 'manifest.json').write_text(json.dumps({
        'experiment': 'CC-PART-20', 'torch': torch.__version__,
        'torchvision': torchvision.__version__, 'source_fixture_sha256': digest(source),
        'inputs_sha256': digest(out / 'inputs.npz'), 'models': records,
        'indices': indices, 'natural_count': 10, 'brightness': 0.55,
        'input_sha256': [hashlib.sha256(image.tobytes()).hexdigest() for image in images],
        'sources': [metadata['images'][i] for i in natural],
    }, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('assets', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    export(a.assets, a.out)

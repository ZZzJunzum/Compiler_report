# Replay the inference monitoring panel

Use Python 3.12 on Linux. Install a CPU PyTorch export environment and a separate JAX runtime. Example commands run from the repository root.

```bash
python3.12 -m venv .venv/telemetry-export
.venv/telemetry-export/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.9.1+cpu torchvision==0.24.1+cpu
.venv/telemetry-export/bin/python -m pip install pillow==13.0.0 numpy==2.3.5
python3.12 -m venv .venv/telemetry-replay
.venv/telemetry-replay/bin/python -m pip install jax==0.9.0.1 jaxlib==0.9.0.1 numpy==2.3.5
mkdir -p reproduction/telemetry-source
curl -fL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz \
    -o reproduction/telemetry-source/imagenette2-160.tgz
printf '%s  %s\n' 64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5 \
    reproduction/telemetry-source/imagenette2-160.tgz | sha256sum --check
CUDA_VISIBLE_DEVICES="" TORCH_HOME="$PWD/reproduction/telemetry-source/torch" \
    .venv/telemetry-export/bin/python scripts/export_telemetry.py \
    reproduction/telemetry-fixtures reproduction/telemetry-source/imagenette2-160.tgz
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=.venv/telemetry-replay/bin/python
"$python" -B -m fusionscope.ispass2027.telemetry_benchmark --assets reproduction/telemetry-fixtures \
    --backend cpu --model squeezenet11 --compact --smoke --out reproduction/telemetry-verify
```

Check both generated fixture metadata files against the [archived model manifests](../../results/ispass2027/telemetry/). Repeated exports may have different reference logits due to framework builds. To check the actual runtime inputs, sort the archive keys excluding `reference`. For each key append its UTF-8 bytes, one zero byte and the contiguous C-order array bytes to a SHA-256 digest. SqueezeNet 1.1 yields `459478a92c4ad50d67080caff30ce4e0685c665cd2c6826e619c3f1ffee96583`. MobileNetV2 yields `075e22b30b560bc4070cc1b42cf95e054724dfb46ce83f88951efe19f8a5aa0b`. The timed request reads resident, fixed-size images and model weights. Only telemetry results are transferred to the host in the host-consumer lanes.

Run the two models in three fresh processes each. Set `cores` to four available physical cores on a single socket. Device timing includes dispatch and synchronization. CUDA runs use the same commands with a supported JAX CUDA environment, one allocated visible GPU, `JAX_PLATFORMS=cuda` and `--backend gpu`.

```bash
cores=20-23
out=reproduction/telemetry-replay
for model in squeezenet11 mobilenetv2; do
    for process in 0 1 2; do
        taskset -c "$cores" "$python" -B -m fusionscope.ispass2027.telemetry_benchmark \
            --assets reproduction/telemetry-fixtures --backend cpu --model "$model" \
            --compact --process "$process" --out "$out/$model/p$process"
    done
done
"$python" -B -m fusionscope.ispass2027.telemetry_benchmark --out "$out" --summarize 3
```

Omit `--compact` for the original map-only panel. The runner records timing arrays, randomized orders, compiler artifacts, checks and scenario metrics. No model images or checkpoints are distributed in the artifact. The exporter retrieves standard pretrained checkpoints from torchvision and the explicitly downloaded data archive.

The anonymous monitoring artifact stores raw sequence timings and validation records under `raw/panel-*`, with host labels replaced. For example, recompute panel 1 with `python -m fusionscope.ispass2027.telemetry_benchmark --out raw/panel-1 --summarize 3`. The server retains HLO and complete environment snapshots, including emitter paths for internal audit.

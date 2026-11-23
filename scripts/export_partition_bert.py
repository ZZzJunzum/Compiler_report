"""Export BERT-Tiny encoder inputs and independent Transformers reference outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(model_dir, texts, length, output, full_request=False):
    torch.set_num_threads(1)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                      use_safetensors=True, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    lines = [line.strip() for line in texts.read_text(encoding="utf8").splitlines() if line.strip()]
    if not lines:
        raise ValueError("Provide at least one nonempty text line")
    inputs = tokenizer(lines, padding="max_length", truncation=True, max_length=length, return_tensors="pt")
    config = model.config
    if (config.hidden_size, config.num_hidden_layers, config.num_attention_heads, config.hidden_act) != (
        128, 2, 2, "gelu"
    ) or config.layer_norm_eps != 1e-12:
        raise ValueError("Unexpected BERT-Tiny encoder configuration")
    with torch.inference_mode():
        features = model.embeddings(input_ids=inputs["input_ids"], token_type_ids=inputs["token_type_ids"])
        reference = model(**inputs).last_hidden_state
        arrays = {
            "input": features.numpy(), "mask": inputs["attention_mask"].numpy(),
            "reference": reference.numpy(),
        }
        if full_request:
            embeddings = model.embeddings
            arrays.update(
                token_ids=inputs["input_ids"].numpy().astype(np.int32),
                token_types=inputs["token_type_ids"].numpy().astype(np.int32),
                word_table=embeddings.word_embeddings.weight.numpy(),
                position_table=embeddings.position_embeddings.weight.numpy(),
                type_table=embeddings.token_type_embeddings.weight.numpy(),
                embedding_scale=embeddings.LayerNorm.weight.numpy(),
                embedding_bias=embeddings.LayerNorm.bias.numpy(),
            )
        for idx, layer in enumerate(model.encoder.layer):
            modules = {
                "query": layer.attention.self.query, "key": layer.attention.self.key,
                "value": layer.attention.self.value, "attention": layer.attention.output.dense,
                "expand": layer.intermediate.dense, "project": layer.output.dense,
                "attention_norm": layer.attention.output.LayerNorm, "output_norm": layer.output.LayerNorm,
            }
            for label, module in modules.items():
                arrays[f"{idx}_{label}_weight"] = module.weight.numpy().T
                arrays[f"{idx}_{label}_bias"] = module.bias.numpy()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file:
            np.savez(file, **arrays)
    metadata = {
        "model": "google/bert_uncased_L-2_H-128_A-2", "torch": torch.__version__,
        "full_request": full_request, "length": length, "examples": len(lines), "texts_sha256": sha(texts),
        "sources": {name: sha(model_dir / name) for name in ("config.json", "vocab.txt", "model.safetensors")},
        "fixture_sha256": sha(output),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("texts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--full-request", action="store_true")
    args = parser.parse_args()
    export(args.model, args.texts, args.length, args.output, args.full_request)

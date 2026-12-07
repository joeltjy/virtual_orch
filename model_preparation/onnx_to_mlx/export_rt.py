# export_rt.py developed by Bob Tianqi Wei
"""Prepare persistent MLX weights for the verified Hybrid v1.1 and v1.6 models."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import mlx.core as mx
import onnx
from onnx.numpy_helper import to_array


def export(source):
    stat = source.stat()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    harmony = digest == "775e9646019ac92418011590ba8c7ef759ec24557e4430793aa3e9d5975c8213"
    if not harmony and digest not in {
        "1ffbb2c272e1cd67873d7f0441058d034b0dcae495b89ec5e4f19fe05bc714c6",
        "b2ffb315e32d368f0db16743b55e8f813a261f891714c2abcd8944acb3a244e6",
        "5db4f0c017d47febcff5e134e4186f026da402a52008f321a1e9550814c478c7",
    }:
        raise ValueError("Unsupported RT graph. Validate its architecture before exporting.")
    graph = onnx.load(source).graph
    if harmony:
        weights = {t.name: mx.array(to_array(t)).astype(mx.float16)
                   for t in graph.initializer if t.name.startswith("m.")}
        embedding = mx.concatenate([weights.pop("m.lm.wte.weight"), weights.pop("m.new.weight")])
        weights["m.lm.wte.weight"] = embedding
        weights["lm_head"] = embedding.T
    else:
        head = next(n.input[1] for n in graph.node if n.name == "/model/lm_head/MatMul")
        weights = {("lm_head" if t.name == head else t.name): mx.array(to_array(t)).astype(mx.float16)
                   for t in graph.initializer if t.name.startswith("model.transformer.") or t.name == head}
    target = source.with_suffix(".mlx.safetensors")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        mx.save_safetensors(str(output), weights, {"format": "harmony-v16" if harmony else "hybrid-fast-v1",
                            "mtime_ns": str(stat.st_mtime_ns), "size": str(stat.st_size)})
        output.replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    export(parser.parse_args().model)

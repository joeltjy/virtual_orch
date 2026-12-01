# trim_decoder.py developed by Bob Tianqi Wei
"""Remove masked trailing notes from the verified ot_robust decoder."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper


def convert(source, destination):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "65cccccbe2d77bebc7b76e22e78fd249eb696e8c7a7717e4bf79ec13612ff758":
            raise ValueError("Unsupported decoder revision")
    model = onnx.load(source)
    graph = model.graph
    nodes = []
    for name, value in (("start", 0), ("axis", 1), ("tokens", 3), ("steps", 5)):
        graph.initializer.append(helper.make_tensor("trim_" + name, TensorProto.INT64, [1], [value]))
    nodes.append(helper.make_node("ReduceSum", ["note_valid", "trim_axis"], ["notes"], keepdims=0))
    for factor in ("tokens", "steps"):
        nodes.append(helper.make_node("Mul", ["notes", "trim_" + factor], [factor + "_length"]))
    for name in ("hidden", "combo_in", "note_valid"):
        end = "tokens_length" if name == "hidden" else "notes"
        nodes.append(helper.make_node("Slice", [name, "trim_start", end, "trim_axis"], ["trimmed_" + name]))
    replace = {name: "trimmed_" + name for name in ("hidden", "combo_in", "note_valid")}
    for node in graph.node:
        if node.op_type == "Constant" and "_attn/" in node.name:
            value = numpy_helper.to_array(node.attribute[0].t)
            if value.shape == (1,) and value[0] in (128, 640):
                replace[node.output[0]] = "notes" if value[0] == 128 else "steps_length"
                continue
        for i, name in enumerate(node.input):
            node.input[i] = replace.get(name, name)
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    helper.set_model_props(model, {"source_stamp": f"{source.stat().st_size}:{source.stat().st_mtime_ns}"})
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        onnx.save(model, temporary)
        temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)

from pathlib import Path

import numpy as np

from .router import digest

MODEL_SHA = "9177a9146cf32ee0cc8152276ef95116f312018d316be37ccf57f7efea81fc1a"
TOKENS_SHA = "450e56bd2f036fe5b6aa821865838cc5aa9d8b0106134ce9a9ba0664abe6cd10"
LAYER = "/layers.16/norm_out/LayerNormalization_output_0"
BLANK = 1024
WIDTH = 512


def check(folder):
    for name, value in [("model.int8.onnx", MODEL_SHA), ("tokens.txt", TOKENS_SHA)]:
        if digest(folder / name) != value:
            raise ValueError(f"Unsupported Parakeet file: {folder / name}")


def graph(folder):
    import onnx

    check(folder)
    model = onnx.load(folder / "model.int8.onnx")
    if model.graph.node[-1].op_type != "LogSoftmax" or not any(
        LAYER in node.output for node in model.graph.node
    ):
        raise ValueError("Unexpected Parakeet graph")
    return model


def expose(folder, path):
    import onnx

    model = graph(folder)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(
            LAYER, onnx.TensorProto.FLOAT, [None, None, WIDTH]
        )
    )
    onnx.save(model, path)


def adapt(folder: Path, state: Path, dest: Path, *, short_only=False):
    import onnx
    from onnx import helper, numpy_helper

    model = graph(folder)
    with np.load(state, allow_pickle=False) as spec:
        if str(spec["base"]) != MODEL_SHA:
            raise ValueError("Adapter is for a different base model")
        for key, shape in (("down", (WIDTH, 32)), ("up", (32, BLANK + 1))):
            a = spec[key]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid adapter parameter {key}")
            model.graph.initializer.append(numpy_helper.from_array(a, "adapt_" + key))
    last = model.graph.node.pop()
    for op, inputs, output in [
        ("MatMul", [LAYER, "adapt_down"], "projection"),
        ("Tanh", ["projection"], "hidden"),
        ("MatMul", ["hidden", "adapt_up"], "residual"),
        ("Add", [last.input[0], "residual"], "adjusted"),
    ]:
        model.graph.node.append(
            helper.make_node(op, inputs, [output], name="adapt_" + output)
        )
    if short_only:
        for name, value in [("time_index", 1), ("max_steps", 20)]:
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(value, dtype=np.int64), name)
            )
        for kind, args, label in [
            ("Shape", [LAYER], "encoder_shape"),
            ("Gather", ["encoder_shape", "time_index"], "steps"),
            ("LessOrEqual", ["steps", "max_steps"], "is_short"),
            ("Where", ["is_short", "adjusted", last.input[0]], "selected_logits"),
        ]:
            model.graph.node.append(
                helper.make_node(kind, args, [label], name="gate_" + label)
            )
    last.input[0] = "selected_logits" if short_only else "adjusted"
    model.graph.node.append(last)
    onnx.checker.check_model(model)
    if dest.exists() or dest.resolve() == (folder / "model.int8.onnx").resolve():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(model.SerializeToString())

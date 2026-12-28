import hashlib
import shutil

import numpy as np
import torch

from .common import save_json
from .features import WIDTH
from .network import AcousticNet
from .offline import session


def export(run, models):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.set_num_threads(1)
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if (
        state["echo"]
        != hashlib.sha256(
            np.load(models / "frontend.npz", allow_pickle=False)["echo"].tobytes()
        ).hexdigest()
    ):
        raise ValueError("Incompatible echo model")
    hidden = state["config"]["hidden"]
    net = AcousticNet(hidden, torch.zeros(WIDTH), torch.ones(WIDTH))
    net.load_state_dict(state["model"])
    net.eval()
    h = torch.zeros(1, 1, hidden)
    x = torch.zeros(1, 1, WIDTH)
    fp = run / "acoustic.onnx"
    quant = run / "acoustic.int8.onnx"
    torch.onnx.export(
        net,
        (x, h),
        str(fp),
        input_names=["features", "memory"],
        output_names=["logits", "next_memory"],
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(fp),
        str(quant),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    seq = (
        torch.randn((1, 256, WIDTH), generator=torch.Generator().manual_seed(51))
        * net.scale
        + net.center
    )
    with torch.inference_mode():
        expected = net(seq)[0].numpy()
    errors = {}
    for path in (fp, quant):
        ort = session(path, 1)
        mem = h.numpy()
        results = []
        for frame in seq.numpy()[0]:
            logits, mem = ort.run(None, {"features": frame[None, None], "memory": mem})
            results.append(logits)
        diff = np.abs(np.concatenate(results, axis=1) - expected)
        errors[path.name] = {"max": float(diff.max()), "mae": float(diff.mean())}
        if not np.all(np.isfinite(diff)) or diff.max() > (
            0.6 if path == quant else 0.001
        ):
            raise ValueError(errors)
    meta = {
        "hidden": hidden,
        "echo": state["echo"],
        "metrics": state["metrics"],
        "errors": errors,
        "data": state["config"]["data"],
        "hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (fp, quant)
        },
    }
    save_json(run / "acoustic.json", meta)
    if run.resolve() != models.resolve():
        for path in (fp, quant, run / "acoustic.json"):
            target = models / path.name
            temp = target.with_suffix(".tmp")
            shutil.copyfile(path, temp)
            temp.replace(target)
    print("Export", errors, flush=True)

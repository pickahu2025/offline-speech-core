"""Prepare immutable inputs on a connected machine. The runtime never imports this module."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from speechlab.models import ModelError, ModelRegistry
from speechlab.models.registry import digest

ROOT = Path(__file__).resolve().parents[1]
HOSTS = {"github.com", "huggingface.co", "raw.githubusercontent.com"}


def obtain(
    url: str, destination: Path, checksum: str, cache: Path | None, offline: bool
) -> Path:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in HOSTS:
        raise ModelError(f"Unexpected model host: {parsed.hostname}")
    if cache is not None:
        original = cache / destination.name
        if (
            original.is_file()
            and not original.is_symlink()
            and digest(original) == checksum
        ):
            return original
    if offline:
        raise ModelError(f"Missing verified cache file for {destination.name}")
    print(f"Downloading {destination.name}", flush=True)
    with (
        urllib.request.urlopen(url, timeout=180) as response,
        destination.open("xb") as out,
    ):
        shutil.copyfileobj(response, out, 1024 * 1024)
    if digest(destination) != checksum:
        raise ModelError(f"Invalid download: {destination.name}")
    return destination


def expose(source: Path, target: Path, recipe: dict[str, Any]) -> None:
    import onnx

    graph = onnx.load(source, load_external_data=False)
    outputs = {name for node in graph.graph.node for name in node.output}
    for index in recipe["layers"]:
        name = f"/encoder/layers.{index}/norm_out/LayerNormalization_output_0"
        if name not in outputs:
            raise ModelError(f"Missing encoder output: {name}")
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, ["batch_size", "seq_len", None]
            )
        )
    onnx.save(graph, target)


def adapt(source: Path, adapter: Path, target: Path, recipe: dict[str, Any]) -> None:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    graph = onnx.load(source, load_external_data=False)
    layer = recipe["layer"]
    last = graph.graph.node.pop()
    if last.op_type != "LogSoftmax" or not any(
        layer in n.output for n in graph.graph.node
    ):
        raise ModelError("Unexpected CTC graph")
    with np.load(adapter, allow_pickle=False) as spec:
        if str(spec["base"]) != digest(source):
            raise ModelError("Incompatible English adapter")
        for key, shape in [
            ("down", (recipe["width"], recipe["rank"])),
            ("up", (recipe["rank"], recipe["classes"])),
        ]:
            w = spec[key]
            if w.shape != shape or w.dtype != np.float32 or not np.isfinite(w).all():
                raise ModelError(f"Invalid adapter parameter: {key}")
            graph.graph.initializer.append(numpy_helper.from_array(w, "adapt_" + key))
    for op, inputs, output in [
        ("MatMul", [layer, "adapt_down"], "projection"),
        ("Tanh", ["projection"], "hidden"),
        ("MatMul", ["hidden", "adapt_up"], "residual"),
        ("Add", [last.input[0], "residual"], "adjusted"),
    ]:
        graph.graph.node.append(
            helper.make_node(op, inputs, [output], name="adapt_" + output)
        )
    last.input[0] = "adjusted"
    graph.graph.node.append(last)
    onnx.checker.check_model(graph)
    target.write_bytes(graph.SerializeToString())


class Preparation:
    def __init__(
        self, registry: ModelRegistry, work: Path, cache: Path | None, offline: bool
    ):
        self.registry = registry
        self.work = work
        self.cache = cache
        self.offline = offline
        self.pending: set[str] = set()

    def install(self, model_id: str, source: Path) -> None:
        record = self.registry.models[model_id]
        if (
            source.stat().st_size != record["size"]
            or digest(source) != record["sha256"]
        ):
            raise ModelError(f"Incorrect prepared weights: {model_id}")
        target = self.registry.location(model_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.parent != self.work:
            staged = self.work / model_id
            shutil.copyfile(source, staged)
            source = staged
        source.replace(target)

    def archive(self, url: str, checksum: str) -> None:
        chosen = {
            m["preparation"]["member"]: k
            for k, m in self.registry.models.items()
            if m["source"] == url and m["preparation"]["method"] == "extract"
        }
        path = self.work / Path(urlsplit(url).path).name
        package = obtain(url, path, checksum, self.cache, self.offline)
        found = set()
        with tarfile.open(package, "r|bz2") as tar:
            for item in tar:
                name = Path(item.name).name
                if name not in chosen:
                    continue
                key = chosen[name]
                if (
                    name in found
                    or not item.isfile()
                    or item.size != self.registry.models[key]["size"]
                ):
                    raise ModelError(f"Unexpected archive entry: {name}")
                src = tar.extractfile(item)
                if src is None:
                    raise ModelError(f"Cannot read archive entry: {name}")
                with src, (self.work / key).open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                found.add(name)
        if found != chosen.keys():
            raise ModelError(f"Incomplete archive: {path.name}")
        for key in chosen.values():
            self.install(key, self.work / key)

    def prepare(self, key: str) -> Path:
        dest = self.registry.location(key)
        if dest.exists():
            return self.registry.resolve(key)
        if key in self.pending:
            raise ModelError(f"Circular preparation dependency: {key}")
        self.pending.add(key)
        record = self.registry.models[key]
        recipe = record["preparation"]
        method = recipe["method"]
        out = self.work / dest.name
        if method == "download":
            local = obtain(
                record["source"], out, record["sha256"], self.cache, self.offline
            )
            self.install(key, local)
        elif method == "extract":
            self.archive(record["source"], recipe["archive_sha256"])
        elif method in ("expose", "adapt"):
            deps = [self.prepare(m) for m in recipe["dependencies"]]
            if method == "expose":
                expose(deps[0], out, recipe)
            else:
                adapt(deps[0], deps[1], out, recipe)
            self.install(key, out)
        elif method == "bundled":
            raise ModelError(f"Restore missing repository file: {dest}")
        else:
            raise ModelError(f"Unknown preparation method: {method}")
        self.pending.remove(key)
        return self.registry.resolve(key)


def prepare(
    models: Path, profile: str, cache: Path | None = None, offline: bool = False
) -> None:
    registry = ModelRegistry(models)
    with tempfile.TemporaryDirectory(dir=models, prefix=".prepare-") as temp:
        job = Preparation(registry, Path(temp), cache, offline)
        for key in registry.required_models(profile):
            job.prepare(key)
    registry.verify(profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--profile",
        default="default",
        choices=("asr", "tts", "dev", "default", "raspberry_pi"),
    )
    parser.add_argument(
        "--cache", type=Path, help="Read-only collection of original downloads"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require existing models or a complete local cache",
    )
    args = parser.parse_args()
    try:
        prepare(args.models, args.profile, args.cache, args.offline)
    except (ModelError, OSError, ImportError, tarfile.TarError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")
    print(f"Verified {args.profile} at {args.models}")


if __name__ == "__main__":
    main()

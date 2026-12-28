import argparse
from pathlib import Path

from speechlab.offline import isolate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/rtx3080ti.yaml"))
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--run", type=Path, default=Path("runs/main"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    isolate()
    import yaml

    from speechlab.dataset import prepare

    cfg = yaml.safe_load(args.config.read_text())
    cache = args.cache or args.run / "cache"
    if (args.run / "last.pt").exists() and not (args.resume or args.export_only):
        parser.error("Use --resume or choose a fresh --run")
    if not (args.export_only or args.reuse_cache or args.resume):
        prepare(args.task, args.models, cache, cfg["data"])
    if not args.export_only:
        from speechlab.fit import fit

        fit(cache, args.models, args.run, cfg, args.resume)
    from speechlab.deploy import export

    export(args.run, args.models)


if __name__ == "__main__":
    main()

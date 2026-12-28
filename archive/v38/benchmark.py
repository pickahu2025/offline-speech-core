import argparse
import tempfile
from pathlib import Path

from speechlab.offline import isolate


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--context20", choices=("off", "adaptive", "silence", "ambient"), default="off"
    )
    parser.add_argument(
        "--opening22", choices=("off", "spatial", "dual"), default="off"
    )
    parser.add_argument("--task", type=Path, default=Path("speechlab-speech-test"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--wiener", type=Path)
    parser.add_argument("--exact-output", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/bench"))
    parser.add_argument(
        "--profile",
        choices=["balanced", "quality", "fast", "legacy"],
        default="balanced",
    )
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument(
        "--recovery",
        choices=("off", "agreement", "verified", "supported"),
        default="off",
    )
    parser.add_argument("--nearfield", action="store_true")
    parser.add_argument(
        "--prefill", choices=("off", "deferred", "early", "guarded"), default="off"
    )
    parser.add_argument("--fast-route", action="store_true")
    parser.add_argument("--consensus-pulse", action="store_true")
    parser.add_argument("--pulse", action="store_true")
    parser.add_argument("--multi-direct", action="store_true")
    parser.add_argument("--scene", default="off")
    parser.add_argument(
        "--enhance19", choices=("off", "linear", "neural", "mask"), default="off"
    )
    parser.add_argument(
        "--rescue18", choices=("off", "safe", "full", "echo"), default="off"
    )
    parser.add_argument("--focus", default="off")
    parser.add_argument("--release-model", type=Path)
    parser.add_argument(
        "--release-policy", choices=("safe", "rapid", "guarded"), default="safe"
    )
    parser.add_argument("--cleanup", choices=("off", "segment", "prior"), default="off")
    parser.add_argument("--residual-echo", action="store_true")
    parser.add_argument("--sentence-echo", action="store_true")
    parser.add_argument("--short-language", action="store_true")
    parser.add_argument("--english-model", type=Path)
    parser.add_argument("--intent-model", type=Path)
    parser.add_argument("--english-large", type=Path)
    parser.add_argument("--boundary-model", type=Path)
    parser.add_argument("--address-gate", action="store_true")
    parser.add_argument("--playback-guard", action="store_true")
    parser.add_argument("--presence-model", type=Path)
    parser.add_argument(
        "--presence-mode",
        choices=["peak", "soft", "joint", "strict", "compact", "density", "steady"],
        default="joint",
    )
    parser.add_argument("--ru-adapter", type=Path)
    parser.add_argument(
        "--ru-mode",
        choices=["adapt", "checked", "penalty", "boost", "guarded", "beam"],
        default="adapt",
    )
    parser.add_argument("--preview-model", type=Path)
    parser.add_argument(
        "--preview-mode",
        choices=[
            "assist",
            "route",
            "cascade",
            "stream",
            "stream_brief",
            "quick",
            "compact",
            "swift",
        ],
        default="route",
    )
    parser.add_argument("--duplex-model", type=Path)
    parser.add_argument(
        "--duplex-mode",
        choices=(
            "mask",
            "joint",
            "focus",
            "rescue",
            "fast",
            "beam",
            "beam_all",
            "reference",
            "array",
        ),
        default="joint",
    )
    parser.add_argument(
        "--timing", choices=["fixed", "brief", "adaptive", "joint"], default="fixed"
    )
    parser.add_argument(
        "--interrupt", choices=("off", "shadow", "active", "isolated"), default="off"
    )
    parser.add_argument("--early-check", action="store_true")
    parser.add_argument("--sentence-models", type=Path)
    parser.add_argument("--short-model", type=Path)
    parser.add_argument("--language-head", type=Path)
    parser.add_argument(
        "--en-context",
        choices=("original", "pad", "trim", "guarded"),
        default="original",
    )
    parser.add_argument("--sensitive", action="store_true")
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--endpoint-ms", type=int, default=280)
    return parser.parse_args(argv)


def build_pipeline(args):
    from speechlab.pipeline import Pipeline

    return Pipeline(
        args.models,
        profile=args.profile,
        quantized=args.int8,
        adaptive=args.adaptive,
        recovery=args.recovery,
        cleanup=args.cleanup,
        fast_route=args.fast_route,
        prefill=args.prefill,
        nearfield=args.nearfield,
        pulse=args.pulse,
        consensus_pulse=args.consensus_pulse,
        scene=args.scene,
        enhance19=args.enhance19,
        context20=args.context20,
        opening22=args.opening22,
        rescue18=args.rescue18,
        focus=args.focus,
        release_model=args.release_model,
        release_policy=args.release_policy,
        residual_echo=args.residual_echo,
        sentence_echo=args.sentence_echo,
        short_language=args.short_language,
        english_model=args.english_model,
        intent_model=args.intent_model,
        english_large=args.english_large,
        boundary_model=args.boundary_model,
        gate=args.address_gate,
        playback_guard=args.playback_guard,
        ru_adapter=args.ru_adapter,
        ru_mode=args.ru_mode,
        presence_model=args.presence_model,
        presence_mode=args.presence_mode,
        preview_model=args.preview_model,
        preview_mode=args.preview_mode,
        duplex_model=args.duplex_model,
        duplex_mode=args.duplex_mode,
        timing=args.timing,
        early_check=args.early_check,
        interrupt=args.interrupt,
        sentence_models=args.sentence_models,
        short_model=args.short_model,
        language_head=args.language_head,
        en_context=args.en_context,
        sensitive=args.sensitive,
        aligned=args.aligned,
        endpoint_ms=args.endpoint_ms,
    )


def main():
    args = parse_args()
    isolate()
    from speechlab.common import PREDICTIONS, limit_cpu, read_rows, save_json, write_rows
    from speechlab.comparison import partition_id
    from speechlab.dataset import split
    from speechlab.diagnostics import summarize_events, timing_groups
    from speechlab.evaluation import breakdown
    from speechlab.pipeline import prediction
    from speechlab.scoring import official
    from speechlab.splits import training_rows

    limit_cpu()
    task = args.task.resolve()
    folder = task / "data/dev"
    name = (
        args.profile
        + ("-scene-" + args.scene if args.scene != "off" else "")
        + ("-opening22-" + args.opening22 if args.opening22 != "off" else "")
        + ("-context20-" + args.context20 if args.context20 != "off" else "")
        + ("-enhance19-" + args.enhance19 if args.enhance19 != "off" else "")
        + ("-rescue18-" + args.rescue18 if args.rescue18 != "off" else "")
        + ("-focus-" + args.focus if args.focus != "off" else "")
        + ("-pulse" if args.pulse else "")
        + ("-consensus" if args.consensus_pulse else "")
        + ("-nearfield" if args.nearfield else "")
        + ("-prefill-" + args.prefill if args.prefill != "off" else "")
        + ("-fast-route" if args.fast_route else "")
        + ("-release-" + args.release_policy if args.release_model else "")
        + ("-recover-" + args.recovery if args.recovery != "off" else "")
        + ("-clean-" + args.cleanup if args.cleanup != "off" else "")
        + ("-" + args.timing if args.boundary_model else "")
        + ("-gate" if args.address_gate else "")
        + ("-playback" if args.playback_guard else "")
        + ("-ru-" + args.ru_mode if args.ru_adapter else "")
        + ("-presence-" + args.presence_mode if args.presence_model else "")
        + ("-preview-" + args.preview_mode if args.preview_model else "")
        + ("-duplex-" + args.duplex_mode if args.duplex_model else "")
        + ("-large" if args.english_large else "")
        + ("-intent" if args.intent_model else "")
        + ("-int8" if args.int8 else "")
        + ("-gated" if args.short_language else "")
        + ("-sent-echo" if args.sentence_echo else "")
        + ("-ctc" if args.english_model else "")
        + ("-echo" if args.residual_echo else "")
        + ("-adaptive" if args.adaptive else "")
        + ("-kws-" + args.interrupt if args.interrupt != "off" else "")
        + ("-early" if args.early_check else "")
        + ("-dual" if args.sentence_models else "")
        + ("-sensitive" if args.sensitive else "")
        + ("-aligned" if args.aligned else "")
        + ("-" + args.en_context if args.en_context != "original" else "")
        + ("-lid" if args.language_head else "")
        + ("-short" if args.short_model else "")
        + (f"-{args.endpoint_ms}" if args.endpoint_ms != 280 else "")
    )
    out = args.out.resolve() if args.exact_output else args.out.resolve() / name
    out.mkdir(parents=True, exist_ok=True)
    pipe = build_pipeline(args)
    extra = {}
    if args.multi_direct:
        if not args.exact_output or not getattr(pipe.asr, "multilingual", False):
            raise ValueError("Direct routing requires the dev-only v3 model")
        pipe.asr.multi_direct = True
        extra["multi_direct"] = True
    if args.wiener is not None:
        from speechlab.router import digest
        from speechlab.wiener import attach

        if not args.exact_output or any(out.iterdir()):
            raise ValueError("Use an empty --exact-output directory with Wiener")
        attach(pipe, args.wiener)
        extra["wiener"] = digest(args.wiener)
    data = pipe.detector.data if pipe.detector else {"seed": 51, "validation": 0.15}
    _, rows = split(
        training_rows(folder, args.models / "speechocean_train.txt"),
        data["seed"],
        data["validation"],
    )

    traces = {}

    def forecasts():
        for i, row in enumerate(rows):
            key = row["id"]
            turns = pipe.process(folder / "mic" / (key + ".wav"))
            traces[key] = pipe.trace
            yield prediction(key, turns, address=bool(pipe.boundary), gate=pipe.gate)
            if (i + 1) % 10 == 0:
                print(i + 1, len(rows), flush=True)

    pred = out / "predictions.csv"
    write_rows(pred, PREDICTIONS, forecasts())
    save_json(
        out / "profile.json",
        {**pipe.stats(), **extra, "split_sha256": partition_id(rows)},
    )
    save_json(out / "events.json", traces)
    predictions = read_rows(pred)
    diagnostics = summarize_events(rows, predictions, traces)
    diagnostics["timing_groups"] = timing_groups(rows, predictions)
    diagnostics["word_errors"] = breakdown(task, rows, predictions)
    save_json(out / "diagnostics.json", diagnostics)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        labels = Path(temp) / "labels.csv"
        write_rows(labels, list(rows[0]), rows)
        stats = official(
            task, "metrics.py", labels, pred, "--json", out / "metrics.json"
        )
        (out / "metrics.txt").write_text(stats, encoding="utf-8")
        print(stats)


if __name__ == "__main__":
    main()

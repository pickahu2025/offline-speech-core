from pathlib import Path

from speechcore.recognition import english
from speechcore.recognition.bilingual import BilingualRecognizer
from speechcore.recognition.commands import IntentHead
from speechcore.recognition.fusion import ShortClassifier
from speechcore.recognition.language import LanguageHead
from speechcore.recognition.preview import Preview
from speechcore.recognition.router import GRAPH, digest
from speechcore.recognition.russian import RussianAdapter


def build_recognizer(root: Path) -> BilingualRecognizer:
    """Construct the original research profile from a trusted local model store."""
    root = Path(root)
    if not (root / "router.npz").is_file():
        raise FileNotFoundError("The research profile requires separately trained checkpoints")
    asr = BilingualRecognizer(
        root, "balanced", english_model=root / "english_v8.onnx"
    )
    asr.router.intents = IntentHead(root / "intents.npz")
    asr.large = english.recognizer(root / english.NAME)
    asr.large_calls = 0
    asr.en_context = "guarded"
    asr.router.language_head = LanguageHead(root / "lid_06.npz")
    asr.router.short_language = True
    asr.router.short = ShortClassifier(root / "commands.npz")
    asr.router.adapter = RussianAdapter(root / "russian.npz", digest(root / GRAPH))
    asr.router.ru_mode = "boost"
    asr.track_presence = True
    asr.preview = Preview(root, root / "preview.npz")
    asr.preview_mode = "cascade"
    asr.reset()
    return asr

import numpy as np

from speechlab.core.config import Config, validate_config
from speechlab.detection.activity import Detector as SpatialActivity
from speechlab.detection.boundary import Boundary
from speechlab.detection.duplex import Duplex
from speechlab.detection.presence import Presence
from speechlab.detection.vad import Detector
from speechlab.frontend.scene import Scene
from speechlab.models import ModelRegistry
from speechlab.recognition import english
from speechlab.recognition.bilingual import BilingualRecognizer
from speechlab.recognition.commands import IntentHead
from speechlab.recognition.fusion import ShortClassifier
from speechlab.recognition.language import LanguageHead
from speechlab.recognition.preview import Preview
from speechlab.recognition.router import GRAPH, digest
from speechlab.recognition.russian import RussianAdapter
from speechlab.streaming.context_buffer import Selector


def build_recognizer(config: Config) -> BilingualRecognizer:
    root = config.models
    options = config.recognition
    asr = BilingualRecognizer(
        root, options.profile, english_model=root / "english_v8.onnx"
    )
    asr.router.intents = IntentHead(root / "intents.npz")
    asr.large = english.recognizer(root / english.NAME)
    asr.large_calls = 0
    asr.en_context = options.english_context
    asr.router.language_head = LanguageHead(root / "lid_06.npz")
    asr.router.short_language = options.short_language
    asr.router.short = ShortClassifier(root / "commands.npz")
    asr.router.adapter = RussianAdapter(root / "russian.npz", digest(root / GRAPH))
    asr.router.ru_mode = options.russian_mode
    asr.track_presence = True
    asr.preview = Preview(root, root / "preview.npz")
    asr.preview_mode = options.preview_mode
    return asr


class PipelineFactory:
    trace: list[dict]

    def __init__(self, config: Config):
        validate_config(config)
        self.config = config
        models = config.models
        ModelRegistry(models).verify("asr")
        with np.load(models / "frontend.npz", allow_pickle=False) as data:
            weights = data["echo"]
        self.boundary = Boundary(models / "boundary_12.onnx")
        self.duplex = Duplex(models / "duplex.onnx")
        self.spatial = np.load(models / "spatial.npy", allow_pickle=False)
        self.detector = Detector(models, weights, config.frontend.quantized)
        self.asr = build_recognizer(config)
        self.sentence = Detector(
            models / "sentence", weights, config.frontend.quantized
        )
        if any(
            self.sentence.data[k] != self.detector.data[k]
            for k in ("seed", "validation")
        ):
            raise ValueError("Detectors trained on different splits")
        self.presence = Presence(models / "silero_vad.onnx")
        self.release = Boundary(models / "release.onnx")
        self.context = Selector(
            models / "context20.npz", config.segmentation.context_mode
        )
        self.scene = Scene(models / "scene.npz", config.frontend.scene)
        self.activity = SpatialActivity(models / "rescue18.npz", self.scene.echo)

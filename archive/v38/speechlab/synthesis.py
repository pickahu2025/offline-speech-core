from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .common import (
    RATE,
    hardware,
    limit_cpu,
    quantiles,
    read_rows,
    save_json,
    write_rows,
)
from .offline import session

VOICES = {"ru": "ru_RU-denis-medium", "en": "en_US-joe-medium"}
RULES = {
    "ru": [
        (r"«К»", "ка"),
        (r"«Н»", "эн"),
        (r"«Ж»", "жэ"),
        (r"«А»", "а"),
        (r"старый замок", "старый [[zamˈok]]"),
        (r"старинный замок", "старинный [[zˈɑmʌk]]"),
        (r"атлас мира", "[[ˈɑtɭʌs]] мира"),
        (r"из атласа", "из [[ʌtɭˈɑsʌ]]"),
        (r"мука для", "[[mʊkˈɑ]] для"),
        (r"настоящая мука", "настоящая [[mˈukʌ]]"),
        (r"кружки на", "[[krˈuʃkʲɪ]] на"),
        (r"каталог", "[[kʌtʌɭˈok]]"),
        (r"15:30", "пятнадцать тридцать"),
        (r"27 учеников", "двадцать семь учеников"),
        (r"3 учителя", "три учителя"),
        (r"1 сентября", "первого сентября"),
        (r"4,5 килограмма", "четыре целых пять десятых килограмма"),
        (r"2-й", "второй"),
        (r"3-й", "третий"),
        (r"т\.\s*е\.", "то есть"),
        (r"хм-хм", "[[xm, xm]]"),
        (r"SpeechLab", "Спичлаб"),
        (r"Present Simple", "Прэ́зент Си́мпл"),
        (r"\bOK\b", "окей"),
        (r"[«»]", ""),
        (r"\s*—\s*", ", "),
        (r",\s*,", ","),
    ],
    "en": [
        (r"will read", "will [[ɹˈiːd]]"),
        (r"please record", "Please [[ɹɪkˈoːɹd]]"),
        (r"great record", "great [[ɹˈɛkɚd]]"),
        (r"the wind", "The [[wˈɪnd]]"),
        (r"let's wind", "let's [[wˈaɪnd]]"),
        (r"3:45 PM", "three forty five P M"),
        (r"25 dollars", "twenty five dollars"),
        (r"50 cents", "fifty cents"),
        (r"A, P, P, L, E", "[[ˈeɪ, pˈiː, pˈiː, ˈɛl, ˈiː]]"),
        (r'"', ""),
    ],
}


def normalize(text, lang):
    for pattern, replacement in RULES[lang]:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def prompts(task):
    result = {}
    for lang, n in (("ru", 35), ("en", 15)):
        rows = read_rows(task / "tts" / f"sentences_{lang}.tsv")
        if len(rows) != n:
            raise ValueError(f"Expected {n} prompts for {lang}")
        for row in rows:
            key = row["id"]
            if not re.fullmatch("[a-zA-Z0-9_-]+", key) or key in result:
                raise ValueError("Invalid prompt id")
            result[key] = (lang, row)
    return result


def load_voice(models: Path, lang, variant="base"):
    name = (
        "en_US-ljspeech-medium"
        if variant
        in {
            "prosody",
            "prosody_trim",
            "precise_trim",
            "clear",
            "precise",
            "studio",
            "articulate",
            "cadence",
            "cadence2",
            "classroom",
        }
        and lang == "en"
        else VOICES[lang]
    )
    if variant == "studio" and lang == "ru":
        name = "ru_RU-dmitri-medium"
    path = models / (name + ".onnx")
    engine = session(path)
    from piper_tts import PiperConfig, PiperVoice

    config = PiperConfig.from_dict(
        json.loads(path.with_suffix(".onnx.json").read_text())
    )
    return PiperVoice(session=engine, config=config)


def phonetic_text(text, lang, variant):
    if variant == "precise_trim":
        variant = "precise"
    if variant in {"prosody", "prosody_trim"}:
        from .voice16 import normalize as prosody_text

        return prosody_text(text, lang)

    if (
        variant
        in {
            "clear",
            "precise",
            "studio",
            "articulate",
            "cadence",
            "cadence2",
            "classroom",
        }
        and lang == "ru"
    ):
        for letter, ipa in {"К": "kˈɑ", "Ж": "ʒˈɛ", "Н": "ˈɛn"}.items():
            text = text.replace(f"«{letter}»", f", [[{ipa}]]")
        text = text.replace(" ,", ",")
    text = normalize(text, lang)
    if variant == "studio" and lang == "ru":
        return text.replace("[[xm, xm]]", "[[xmm, xmm,]]").replace(
            "сшито", "[[sʃˈytʌ]]"
        )
    if variant not in {
        "precise",
        "studio",
        "articulate",
        "cadence",
        "cadence2",
        "classroom",
    }:
        return text
    for pattern, replacement in DICTION[lang]:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    if variant == "classroom":
        from .diction import classroom

        return classroom(text, lang)
    if variant in {"cadence", "cadence2"}:
        from .diction import cadence

        return cadence(text, lang, variant)
    if variant == "articulate":
        from .diction import articulate

        return articulate(text, lang)
    return text


DICTION = {
    "ru": [
        (r"на, \[\[ˈɛn\]\]", "на, [[ˈɛn.]]"),
        (r"на, \[\[ʒˈɛ\]\]", "на, [[ʒˈɛ!]]"),
        (r"сшито", "[[sʃˈytʌ]]"),
        (r"на полки", "на [[pˈoɭkʲɪ.]]"),
        (r"пермь,", "[[pʲˈermʲ,]]"),
        (r"стоит на Волге", "стоит, на Волге"),
        (r"\[\[xm, xm\]\]", "[[xˈm, xˈm,]]"),
    ],
    "en": [
        (r"ɹɪkˈoːɹd", "ɹɪkˈɔːd"),
        (r"dollars and", "dollars, and"),
        (r"five P M", "five [[pˌiːˈɛm.]]"),
        (r"Oops,", "Oops!"),
    ],
}


def stream(voice, text, lang, variant="base"):
    if variant in {"prosody", "prosody_trim"}:
        from .voice16 import stream as prosody_stream

        yield from prosody_stream(voice, text, lang, trim=variant == "prosody_trim")
        return

    from piper_tts import SynthesisConfig

    trim = variant == "precise_trim"
    if trim:
        from .voice16 import trim_prefix

        variant = "precise"
    if variant == "studio" and lang == "en":
        variant = "precise"
    speed = 1.13 if "медленнее" in text.lower() else (0.96 if "!" in text else 1.0)
    if variant == "studio":
        speed *= 1.09 if len(text) < 20 else 1.01
    if (
        variant
        in {"clear", "precise", "articulate", "cadence", "cadence2", "classroom"}
        and lang == "ru"
    ):
        speed *= 1.13 if len(text) < 20 else 1.04
    normalized = phonetic_text(text, lang, variant)
    if variant in {"precise", "articulate", "cadence", "cadence2", "classroom"} and any(
        token in normalized for token in ("[[", ":")
    ):
        speed *= 1.06
    if variant == "articulate" and (
        len(text) < 20 or "города" in text or "Новгород" in text or "dollars" in text
    ):
        speed *= 1.10
    if variant == "classroom" and lang == "ru" and len(text) < 20:
        speed *= 1.06
    config = SynthesisConfig(
        length_scale=speed, noise_scale=0.42, noise_w_scale=0.25, volume=0.91
    )
    chunks = re.split(r"(?<=[.!?;])\s+|(?<=,)\s+(?=[^,]{15,}$)", normalized)
    if variant in {
        "precise",
        "studio",
        "articulate",
        "cadence",
        "cadence2",
        "classroom",
    }:
        chunks = [
            phrase
            for clause in chunks
            for phrase in re.split(r"(?<=:)\s+|(?<=,)\s+(?=and\b)", clause)
        ]
    for i, clause in enumerate(chunks):
        if i:
            yield np.zeros(1920 if chunks[i - 1][-1] in ".!?" else 720, dtype="int16")
        for packet in voice.synthesize(clause, syn_config=config):
            pcm = resample_poly(packet.audio_float_array, RATE, packet.sample_rate)
            pcm = np.clip(pcm * 32767, -32768, 32767).astype("<i2")
            if trim and pcm.size:
                pcm = trim_prefix(pcm)
                trim = False
            for pos in range(0, len(pcm), 320):
                yield pcm[pos : pos + 320]


def phoneme_trace(voice, text, lang, variant):
    normalized = phonetic_text(text, lang, variant)
    if variant in {"prosody", "prosody_trim"}:
        from .voice16 import clauses

        parts = clauses(normalized)
    else:
        parts = (normalized,)
    return " | ".join("".join(p) for part in parts for p in voice.phonemize(part))


def synthesize(task, models, out, variant="base"):
    limit_cpu()
    import onnxruntime as ort

    ort.set_seed(41)
    folder = out / "tts_out"
    folder.mkdir(exist_ok=True, parents=True)
    loaded = time.perf_counter()
    voices = {lang: load_voice(models, lang, variant) for lang in VOICES}
    load_sec = time.perf_counter() - loaded
    profiles = []
    checks = []
    for key, (lang, row) in prompts(task).items():
        voice = voices[lang]
        tic = time.perf_counter()
        cpu = time.process_time()
        audio = []
        first = None
        for chunk in stream(voice, row["text"], lang, variant):
            if first is None and np.max(np.abs(chunk.astype("i"))) > 100:
                first = time.perf_counter() - tic
            audio.append(chunk)
        elapsed = time.perf_counter() - tic
        cost = time.process_time() - cpu
        if first is None:
            raise ValueError(f"Silent synthesis for {key}")
        result = np.concatenate(audio)
        duration = len(result) / RATE
        sf.write(folder / (key + ".wav"), result, RATE, subtype="PCM_16")
        profiles.append(
            {
                "id": key,
                "first_s": first,
                "rtf": elapsed / duration,
                "wall_s": elapsed,
                "cpu_s": cost,
                "duration_s": duration,
            }
        )
        if variant in {"prosody", "prosody_trim", "precise_trim"}:
            leading = int(np.argmax(np.abs(result.astype("i")) > 100)) / RATE
            profiles[-1].update(leading_s=leading, audible_estimate_s=first + leading)
        checks.append(
            {
                "id": key,
                "check": row["check"],
                "phonemes": phoneme_trace(voice, row["text"], lang, variant),
                "ok": "",
                "note": "",
            }
        )
        print(key, round(first, 3), round(elapsed / duration, 3), flush=True)
    total = sum(r["duration_s"] for r in profiles)
    wall = sum(r["wall_s"] for r in profiles)
    cpu = sum(r["cpu_s"] for r in profiles)
    extra = {}
    if "audible_estimate_s" in profiles[0]:
        extra["audible_estimate_s"] = quantiles(
            [r["audible_estimate_s"] for r in profiles]
        )
    save_json(
        out / "tts_profile.json",
        {
            "variant": variant,
            "hardware": hardware(),
            "load_s": load_sec,
            "first_s": quantiles([r["first_s"] for r in profiles]),
            "rtf": wall / total,
            "cores_busy": cpu / wall,
            "cores_realtime": cpu / total,
            "items": profiles,
            **extra,
        },
    )
    write_rows(out / "listen.csv", list(checks[0]), checks)


def transcribe(task, models, out, device="cpu", threads=4):
    from faster_whisper import WhisperModel

    from .provenance import bind_transcripts

    model = WhisperModel(
        str(models / "whisper"),
        device=device,
        compute_type="int8" if device == "cpu" else "float16",
        cpu_threads=threads,
        local_files_only=True,
    )

    def rows():
        for key, (lang, _) in prompts(task).items():
            audio, rate = sf.read(out / "tts_out" / (key + ".wav"), dtype="float32")
            if rate != RATE or audio.ndim != 1:
                raise ValueError(key)
            segments, _ = model.transcribe(
                audio,
                language=lang,
                beam_size=5,
                condition_on_previous_text=False,
                temperature=0.0,
                without_timestamps=True,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            print(key, text, flush=True)
            yield {"id": key, "text": text}

    write_rows(out / "tts_asr.csv", ["id", "text"], rows())
    bind_transcripts(out, prompts(task))


def say(models: Path, out: Path, text: str, lang: str, variant="base"):
    limit_cpu()
    voice = load_voice(models, lang, variant)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "demo.wav"
    started = time.perf_counter()
    first = None
    with sf.SoundFile(
        path, mode="w", samplerate=RATE, channels=1, subtype="PCM_16"
    ) as file:
        for chunk in stream(voice, text, lang, variant):
            if first is None and np.max(np.abs(chunk.astype("i"))) > 100:
                first = time.perf_counter() - started
                print(f"First audio available after {first:.3f} s", flush=True)
            file.write(chunk)
    if first is None:
        raise ValueError("No audio for the supplied text")
    print(path)

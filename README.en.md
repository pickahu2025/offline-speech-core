# Offline Speech Core

[Русская инструкция](README.md) · **English** · [Benchmark details in Russian](docs/metrics.md) · [Design](DESIGN.md)

Offline Russian and English speech recognition, synthesis and acoustic echo suppression. The original robot prototype had to hear a person interrupt a spoken response while the microphones picked up motor noise, speech and room reflections.

**Research archive** · [System map](archive/README.md) · [v39 runtime](archive/v39/src/speechlab) · [Training scripts from v38](archive/v38/README.md) · [Evaluation](archive/v39/evaluation)

The archive covers six-channel streaming, interrupt detection, training, evaluation and ARM packaging. Its full configuration requires private parameters. The quick start below works independently with public models.

## Quick start

Tested on Linux x86-64 with Python 3.12. On Windows use Ubuntu in WSL2. The initial download needs an internet connection. Recognition and synthesis run locally on CPU.

```bash
git clone https://github.com/pickahu2025/offline-speech-core.git
cd offline-speech-core
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-speech.txt
python -m speechcore.assets fetch
python -m speechcore.assets verify
python -m speechcore say --lang en --text "The blue bicycle is waiting near the station." --output en.wav
python -m speechcore transcribe en.wav --lang auto
python -m speechcore say --lang ru --text "Добрый день, сегодня мы проверяем качество звука." --output ru.wav
python -m speechcore transcribe ru.wav --lang auto
```

Use a fresh output filename each time. For your own audio, supply mono PCM16 WAV at 16 kHz. The JSON contains the chosen language, text, stop words and candidates. Auto mode compares two Vosk hypotheses for a single utterance. Use `--lang ru` or `--lang en` if the language is known. To fetch a subset use `python -m speechcore.assets fetch --group asr --lang en`. Pass the same filters to verify. Use `--models DIR` to change the model location consistently.

## Public integration check

```bash
python -m speechcore.roundtrip
SPEECHCORE_INTEGRATION=1 python -m unittest discover -s tests -v
```

One run on 16 new synthetic sentences gave 15/16 correct language decisions, 9/16 exact transcripts and 8 errors over 86 words (9.30% WER). The Russian stop command was transcribed as English. Output may vary. This checks Piper and Vosk together under clean synthetic conditions.

## Research results

The historical v39 system used trained routing and command models. Its [ASR source](speechcore/recognition/factory.py) is available. To transcribe one utterance with a compatible private model store, install `requirements-research.txt` and run `python -m speechcore transcribe en.wav --backend v39 --models ~/models-v39`. The public downloader does not supply these checkpoints.

| Measure | Target | Full v39 on dev |
|---|---:|---:|
| Russian WER | ≤ 10% | 13.41% |
| Russian teen WER | ≤ 15% | 10.11% |
| Accented English WER | ≤ 25% | 30.94% |
| English child WER | ≤ 20% | 35.19% |
| Stop recall at 80% playback volume | ≥ 90% | 7/7 |
| False stops per 100 negatives | ≤ 1 | 0 |
| Addressed speech F1 | ≥ 0.90 | 0.9547 |
| Language accuracy | ≥ 95% | 95.34% |
| Premature cuts | ≤ 5% | 3.11% |
| End decision p90 | ≤ 600 ms | 780 ms |
| Time to text p90 | ≤ 400 ms | 1,240 ms |

These figures describe repeated development checks on 214 recordings on x86-64. They do not establish performance for the default public models or Raspberry Pi 5. Two research TTS runs measured 220 and 355 ms to the first significant PCM block at p90. The target was 300 ms to audible playback. No final v39 test or live run is available.

## Audio processing without speech models

```bash
python -m pip install -r requirements.txt
python -m speechcore demo
python -m unittest discover -s tests -v
```

The demonstration generates four seconds of noise in memory. For the first half, the simulated microphone receives delayed playback and a low noise floor. A second independent noise source joins halfway through. This lets us measure echo reduction and preservation of the local signal separately.

## Reproduce the delay sweep

```bash
python -m speechcore demo --delay-ms 20
python -m speechcore demo --delay-ms 30
python -m speechcore demo --delay-ms 40
python -m speechcore demo --delay-ms 80
```

Measured with seed 42 and strength 1.0. Values are in dB, higher is better.

| Playback delay | Echo-only reduction | Overlap input SNR | Overlap output SNR |
|---:|---:|---:|---:|
| 20 ms | 19.02 | −4.49 | 3.46 |
| 30 ms | 5.57 | −4.48 | −0.26 |
| 40 ms | 19.19 | −4.48 | 3.54 |
| 80 ms | 0.00 | −4.47 | −4.47 |

The filter compares the signal against one- and two-hop playback delays. At 16 kHz a 320-sample hop spans 20 ms. A delay of 30 ms lies between the candidates. At 80 ms this test shows no measurable benefit. Try `--strength 0` for an unchanged baseline or `--seed 11` to vary the noise.

These are synthetic engineering checks. They do not establish speech recognition accuracy, performance in a physical room or device latency.

## Optional delay alignment

The correlation estimator searches delays from 0 to 100 ms. A small logistic model trained entirely on generated noise rejects unreliable candidates. Its [six parameters](speechcore/delay_gate.json) are included. On 400 new synthetic examples the gate accepted 195/200 usable and 1/200 unusable shifts. With more strongly correlated noise these figures fell to 148/183 usable and rose to 14/217 unusable. [Training and limitations](docs/models.md).

```bash
python -m speechcore demo --delay-ms 80 --auto-align
python -m speechcore.train_delay
```

| Delay | Baseline reduction | With alignment |
|---:|---:|---:|
| 20 ms | 19.02 dB | 19.02 dB |
| 30 ms | 5.57 dB | 19.35 dB |
| 40 ms | 19.19 dB | 19.19 dB |
| 80 ms | 0.00 dB | 19.19 dB |

Results use the same seed and signal as the sweep above. The gain comes from correcting the lag. The learned gate decides when to trust that correction.

## Process a local file

```bash
python -m speechcore clean input.wav output.wav --strength 0.8
```

Use a six-channel 16 kHz PCM16 WAV you have permission to process. Channel indices start at zero. The CLI uses channel 0 as the microphone mix and channel 5 as the synchronized playback reference. Channels 1–4 are available to the spatial library. Output is mono PCM16. Choose a new output path, existing files are protected.

The file command processes a complete clip in memory. The separate streaming classes support block-level experimentation. Only explicit download commands require network access.

## Optional voice activity detection

To score the mono output, install ONNX Runtime and fetch [Silero VAD](https://github.com/snakers4/silero-vad) once. The downloader verifies size and SHA-256 before writing. Scoring runs offline and prints a JSON record per frame.

```bash
python -m pip install onnxruntime==1.22.1
python -m speechcore.vad fetch
python -m speechcore.vad score output.wav
```

## Scope

- [Design and module guide](DESIGN.md) explains the spectral estimator, streaming state and decoder interfaces.
- [Tests](tests/test_pipeline.py) use generated signals, temporary wave files and constructed score matrices.
- [Speech models and terms](docs/speech.md) cover Vosk, the separately installed Piper CLI, and the two external voices. Check voice terms separately before commercial use.

## Distribution

The repository includes the synthetic delay gate and an archived copy of Silero VAD under the [Silero Team MIT license](archive/v39/models/Silero-LICENSE.txt). Recordings, restricted checkpoints, external voices and datasets are excluded. Install [NumPy](https://numpy.org/doc/stable/license.html) and [SciPy](https://github.com/scipy/scipy/blob/v1.17.0/LICENSE.txt) separately under their respective terms. No open-source license is granted for this snapshot.

Development included AI-assisted coding and testing.

# Offline Speech Core

Offline speech processing components for acoustic echo suppression, multichannel audio and streaming speech systems.

[Инструкция на русском](docs/usage.md) · [Задача и данные](docs/task.md) · [История v3–v39](docs/history.md) · [Модели](docs/models.md) · [Module guide](DESIGN.md)

## The engineering problem

A robot is speaking when a person interrupts it. The microphones pick up both voices, room reflections and motor noise. The original Russian–English prototype explored how to isolate the person, catch interruptions and avoid cutting off a turn under a CPU budget. Its historical results are documented separately from the runnable experiments here.

This repository extracts reusable components from a larger offline speech pipeline. It includes a working residual echo suppressor, multichannel feature extraction, turn segmentation and CTC decoding utilities. Run the synthetic experiment without downloading recordings or model weights.

## Quick start

Tested with Python 3.12 on Linux. Skip the first two commands if you are already in the repository root.

```bash
git clone https://github.com/pickahu2025/offline-speech-core.git
cd offline-speech-core
python3 -m venv .venv
source .venv/bin/activate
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

The file command processes a complete clip in memory. The separate streaming classes support block-level experimentation. Neither the CLI nor the tests make network requests.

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
- The speech encoder, private checkpoint files, synthesis engine and datasets are outside this edition. Transcribing arbitrary speech requires a compatible encoder supplied by the caller.

## Distribution

Only the synthetic delay gate ships with the source. Recorded samples, third-party models, datasets and dependency binaries are excluded. Silero VAD is available separately under its own MIT license. Install [NumPy](https://numpy.org/doc/stable/license.html) and [SciPy](https://github.com/scipy/scipy/blob/v1.17.0/LICENSE.txt) separately under their respective terms. No open-source license is granted for this snapshot.

Development included AI-assisted coding and testing.

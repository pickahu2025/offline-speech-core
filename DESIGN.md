# Design notes

## Batch path

```mermaid
flowchart LR
    M[Microphone mix] --> F[Windowed FFT]
    R[Playback reference] --> D[Delayed spectra]
    F --> C[Cross-spectral estimate]
    D --> C
    C --> G[Suppression mask]
    F --> G
    G --> W[Overlap-add correction]
    M --> O[Subtract correction]
    W --> O
```

[The CLI](speechcore/__main__.py) runs a deterministic synthetic experiment or reads a local file. [The source adapters](speechcore/source.py) validate PCM framing and preserve the valid sample count of a partial block. The file command removes right padding before processing and quantizes the output only once.

[Residual suppression](speechcore/residual.py) estimates transfer coefficients on alternating groups of frames. Agreement between groups raises confidence. The estimator selects a delay for each spectral bin and attenuates components aligned with the echo estimate. A second estimate uses the correlation between smoothed log energy envelopes. A zero-strength setting, a weak reference or a clip shorter than 15 hops bypasses the filter. The routine uses future samples and is intended for offline processing.

The demo computes 10 log10 of the ratio between input and output energies during the first half. During overlap, it compares each signal to the known local waveform. SNR is 10 log10 of local energy divided by squared error summed across samples. Scoring excludes the first five hops, one hop on both sides of the transition and the final hop. The estimator receives only microphone and playback signals. It never receives the isolated local waveform.

## Streaming components

These are independent building blocks. The clean command returns a mono file for the transcribe command.

| Module | Interface and responsibilities |
|---|---|
| [common](speechcore/common.py), [constants](speechcore/constants.py) | Frame timing, sine window, equalization and spectral history length. |
| [features](speechcore/features.py) | Sliding FFT windows and 32-band log-energy contrasts. SpatialFilter takes one 320 × 6 block and caller-supplied complex weights shaped 321 × 8. |
| [spatial](speechcore/spatial.py) | Frequency-domain cancellation using four microphones, the playback signal and four previous playback spectra. |
| [beam](speechcore/beam.py) | Generalized eigendecomposition of supplied covariance matrices followed by soft weighting across noise levels. |
| [echo](speechcore/echo.py) | Stateful residual filters and a playback activity guard. Create fresh instances per stream. |
| [context](speechcore/context.py) | Summarizes history and lookahead around a candidate start. Requires 16 future blocks and cannot operate at zero lookahead. |
| [segment](speechcore/segment.py) | Turns caller-supplied activity scores into speech segments, keeping a short pre-roll. Start a new instance after a completed turn. |
| [boundary](speechcore/boundary.py), [duplex](speechcore/duplex.py) | Combine spatial features and externally supplied scores to reason about silence and concurrent playback. |
| [ctc](speechcore/ctc.py) | Builds log-mel inputs for a compatible Russian encoder. The standalone decoder merges adjacent equal indices before dropping blanks. |
| [loopback](speechcore/loopback.py) | Compares token sequences against a playback transcript while preserving interruption words. ReferenceStream expects a caller-supplied streaming recognizer. |
| [alignment](speechcore/alignment.py) | Counts substitutions, deletions and insertions with a two-row edit-distance calculation. |

## Example with constructed encoder scores

```python
import numpy as np

from speechcore.ctc import ALPHABET, RussianCTC

blank = len(ALPHABET)
token = ALPHABET.index("ю")
scores = np.eye(blank + 1)[[token, token, blank, token]]
text, score = RussianCTC.decode(scores)
assert text == "юю"
```

The last column is blank. The returned score averages retained frame maxima and is not a calibrated probability. For inference, the caller must provide a model with a run method that accepts feature and length tensors and returns batched frame scores. The [research loader](speechcore/recognition/ctc.py) binds this API to ONNX Runtime.

## Optional models

[Delay alignment](speechcore/delay.py) uses normalized correlation and a small logistic gate. Passing `--auto-align` to either command adjusts the reference before residual suppression. The default path keeps its original input. [Training](speechcore/train_delay.py) synthesizes input pairs locally. [The model report](docs/models.md) covers acceptance errors, signal quality and limits.

[The optional VAD utility](speechcore/vad.py) fetches a pinned Silero graph only on explicit request. Its local scoring path uses 512 samples per step and carries a 64-sample context. This model detects speech activity and is independent of the CTC interface.

## Speech modules

- [Assets](speechcore/assets.py) checks the sizes and SHA-256 digests of the downloaded assets. The model directories are local to the installation.
- [Local recognition](speechcore/recognition/local.py) feeds 100 ms PCM16 blocks to one or two Vosk decoders. The final ranking weights confidence by duration and discounts incomplete coverage. It selects a single language per clip.
- [Research recognition](speechcore/recognition/factory.py) combines a Zipformer preview, Russian CTC features, learned command and language heads and two English decoders. It requires separately prepared checkpoints. The file interface supplies one complete utterance without external acoustic votes.
- [Synthesis](speechcore/synthesis/engine.py) starts the installed Piper executable per clause. The engine resamples audio and yields up to 320 samples per block once the clause has been rendered. Call cancel from a control thread and close a partially consumed iterator.
- [Round trip](speechcore/roundtrip.py) measures the whole public path with temporary files. The score includes synthesis mistakes, language selection and recognition errors.

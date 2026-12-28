from dataclasses import dataclass

import numpy as np

from speechlab.detection.speech_onset import Opening
from speechlab.detection.vad import Frame
from speechlab.frontend.echo import PlaybackGuard, ResidualEcho
from speechlab.frontend.features import BANDS
from speechlab.frontend.spatial import suppress


@dataclass(slots=True)
class Observation:
    primary: Frame
    secondary: Frame
    boundary: tuple
    release: tuple
    scores: np.ndarray
    playback: bool


class AudioFrontend:
    def __init__(self, models):
        self.primary = models.detector.stream(models.config.frontend.adaptive)
        self.secondary = models.sentence.stream()
        self.boundary = models.boundary.stream()
        self.release = models.release.stream()
        self.duplex = models.duplex.stream()
        self.guard = PlaybackGuard()
        self.activity = Opening(models.activity, models.presence.engine)
        self.spatial = models.spatial
        self.echo = ResidualEcho()
        self.scene = models.scene.stream()

    def analyse(self, x: np.ndarray, turn) -> Observation:
        front = self.primary.front
        history = front.history
        features, residual = front.analyse(x)
        spectrum = front.spectra[0]
        self.guard.update(spectrum)
        boundary = self.boundary.push(features, spectrum)
        release = self.release.push(features, spectrum)
        scores, active = self.duplex.push(features, spectrum)
        spatial = suppress(spectrum, history, self.spatial) if active else None
        frame = self.primary.advance(features, residual, None)
        if spatial is not None:
            residual = 0.5 * (spatial + residual)
        residual = self.echo.filter(residual, front.history[-1])
        residual = self.scene.push(spectrum, residual)
        secondary = self.secondary.advance(features, residual)
        seg = turn.segment
        if (
            active
            and scores[BANDS] > 0.82
            and self.activity.can_extend_duplex()
            and seg.active
            and seg.last - seg.start >= 1.12
        ):
            secondary.human = max(secondary.human, float(scores[BANDS]))
        if turn.held_at is not None:
            turn.recent_raw.append(x[:, 1:].copy())
        turn.buffer.capture(x, seg.active)
        probability = turn.buffer.observe(
            secondary, frame.human, seg.active, seg.last - seg.start
        )
        frame.human = self.activity.step(x, spectrum, probability, seg)
        return Observation(frame, secondary, boundary, release, scores, active)

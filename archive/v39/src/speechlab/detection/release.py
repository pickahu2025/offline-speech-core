from __future__ import annotations

import math


class Release:
    def __init__(self, mode):
        if mode not in ("safe", "rapid", "guarded"):
            raise ValueError("Invalid release strategy")
        self.rapid = mode == "rapid"
        self.guarded = mode == "guarded"
        self.run = 0

    def observe(self, active, speech, ended):
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (speech, ended)):
            raise ValueError("Invalid release score")
        threshold, maximum = (0.65, 0.30) if self.rapid else (0.85, 0.15)
        if active and ended >= threshold and speech <= maximum:
            self.run += 1
        else:
            self.run = 0

    def close(self, seg, now, turn, duplex):
        if not seg.active or turn.present < 5 or now - seg.start < 0.36:
            return False
        if self.guarded and (duplex.playback or duplex.stop >= 0.3):
            return False
        elapsed = now - seg.last
        if self.rapid:
            return (
                self.run >= 2
                and elapsed >= 0.04 - 1e-6
                and max(turn.quiet, duplex.silence) >= 1
            )
        return (
            self.run >= 3
            and min(turn.quiet, duplex.silence) >= 2
            and elapsed >= 0.08 - 1e-6
        )

from __future__ import annotations


def unsettled(segment, now, boundary, duplex, evidence):
    if not segment.active or segment.last - segment.start < 1.65:
        return False
    if evidence.accepted or evidence.neural or evidence.partial:
        return False
    if now - segment.last >= segment.pause + 0.10 - 1e-6:
        return False
    return min(boundary.quiet, duplex.silence) < 2


def confirmed_audio(audio, held_frames, segment, held_at, evidence):
    from speechlab.core.common import HOP

    if (
        held_at is None
        or segment.last > held_at
        or evidence.neural
        or evidence.accepted
        or evidence.partial
    ):
        return audio
    extra = (len(segment.frames) - held_frames) * HOP
    if not 0 < extra < len(audio):
        return audio
    return audio[:-extra]

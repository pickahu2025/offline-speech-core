"""Disable extended endpoint confirmation in fast exchanges."""


def allow_extension(previous_end, start):
    return previous_end is None or start - previous_end >= 1.0 - 1e-6


def retain(segment, buffer, omitted_samples):
    from speechlab.core.common import HOP

    if omitted_samples % HOP or not 0 <= omitted_samples <= 5 * HOP:
        raise ValueError("Invalid pause carry")
    n = omitted_samples // HOP
    if not n:
        return (), ()
    if len(segment.history) < n or len(buffer.frames) < n:
        raise ValueError("Incomplete paired history")
    return tuple(segment.history)[-n:], tuple(buffer.frames)[-n:]


def adjust_pause(segment, previous_end):
    if segment.active and not allow_extension(previous_end, segment.start):
        segment.pause = min(segment.pause, 0.16)

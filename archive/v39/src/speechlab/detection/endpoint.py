from speechlab.detection.boundary import endpoint
from speechlab.detection.release import Release
from speechlab.frontend.features import BANDS
from speechlab.recognition.ctc import stops
from speechlab.streaming.pause_confirmation import unsettled
from speechlab.streaming.turn_context import allow_extension


class EndpointDetector:
    def __init__(self, config, metrics):
        self.settings = config.segmentation
        self.release = Release(self.settings.release_policy)
        self.metrics = metrics

    def observe(self, state, x, obs):
        t = state.turn
        seg = t.segment
        new = seg.feed(obs.primary.audio, obs.primary.human, state.now)
        t.reference.observe(x[:, 5], seg.active)
        if seg.active:
            t.consensus.observe(obs.scores, obs.playback)
            t.agreement.observe(obs.boundary[0], float(obs.scores[BANDS]))
            t.boundary.update(*obs.boundary)
        t.draft.observe(seg, t.boundary, t.consensus)
        t.endpoint = endpoint(
            seg, state.now, t.boundary, self.settings.timing, t.consensus, False
        )
        self.release.observe(seg.active, *obs.release)
        e = t.evidence
        if not (
            t.endpoint or e.neural or e.partial or e.accepted or obs.primary.keyword
        ) and self.release.close(seg, state.now, t.boundary, t.consensus):
            t.endpoint = "release"
        return new

    def decide(self, state, obs, new, asr, clock):
        t = state.turn
        seg = t.segment
        hold = (
            self.settings.hold
            and t.endpoint == "pause"
            and (
                not self.settings.pace or allow_extension(state.previous_end, seg.start)
            )
            and not obs.primary.keyword
            and unsettled(seg, state.now, t.boundary, t.consensus, t.evidence)
        )
        issued = clock() if t.endpoint else None
        partial = []
        if new is not None:
            asr.observe(obs.primary.votes)
            t.buffer.votes += obs.secondary.votes
            if t.buffer.confirmed:
                t.buffer.primary_votes += obs.primary.votes
            partial = stops(asr.push(new) or "")
        if hold:
            if partial:
                issued = clock()
            else:
                t.endpoint = ""
                if t.held_at is None:
                    t.held_at = state.now
                    t.held_frames = len(seg.frames)
        if t.endpoint:
            self.metrics.release_counts[t.endpoint] += 1
            self.release = Release(self.settings.release_policy)
        return issued, partial

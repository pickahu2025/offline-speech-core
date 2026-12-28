from collections import Counter, deque

from speechlab.core.common import hardware, quantiles


class Telemetry:
    def __init__(self):
        self.release_counts = Counter()
        self.prefill_counts = Counter()
        self.presence_counts = Counter()
        self.recovery_counts = Counter()
        self.reference_changes = self.echo_rejections = 0
        self.total = self.wall = self.cpu = self.front_cpu = 0.0
        self.blocks = self.over = 0
        self.front = deque(maxlen=65536)
        self.delay = deque(maxlen=65536)
        self.backlog = deque(maxlen=65536)

    def record(self, front, delay, backlog):
        self.blocks += 1
        self.over += int(front + delay > 50)
        self.front.append(front)
        self.delay.append(front + delay)
        self.backlog.append(backlog)

    def report(self):
        return dict(
            hardware=hardware(),
            blocks=self.blocks,
            over_50ms=self.over,
            front_ms=quantiles(self.front) if self.front else {},
            front_with_queue_ms=quantiles(self.delay) if self.delay else {},
            ready_after_input_s=quantiles(self.backlog) if self.backlog else {},
            wall_s=self.wall,
            cpu_s=self.cpu,
            audio_s=self.total,
            rtf=self.wall / self.total if self.total else None,
            cores_realtime=self.cpu / self.total if self.total else None,
            cores_busy=self.cpu / self.wall if self.wall else None,
            front_cores=self.front_cpu / self.total if self.total else None,
            release_counts=dict(self.release_counts),
            prefill_counts=dict(self.prefill_counts),
            presence_counts=dict(self.presence_counts),
            recovery_counts=dict(self.recovery_counts),
            reference_changes=self.reference_changes,
            echo_rejections=self.echo_rejections,
        )

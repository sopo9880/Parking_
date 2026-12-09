"""Apply the frozen anonymous 0ce0608 veto to already assigned moving episodes."""
from collections import deque
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "study-motion-association"))
from association import independently_stationary

MEMORY_S = 4.0


class StationaryVeto:
    def __init__(self):
        self.snapshots = deque()
        self.rejected = []

    def expire(self, t):
        while self.snapshots and self.snapshots[0][0] < t - MEMORY_S:
            self.snapshots.popleft()

    def observe(self, t, boxes):
        self.expire(t)
        self.snapshots.append((t, boxes[:, :4].copy()))

    def filter(self, t, episodes, boxes, assignment):
        self.expire(t)
        kept = {}
        cutoff = t - MEMORY_S
        for i, j in assignment.items():
            episode = episodes[i]
            recent = {}
            for when, previous in reversed(episode.path):
                if when < cutoff:
                    break
                recent[when] = previous
            if independently_stationary(boxes[j], self.snapshots, recent, episode.path[0][0]):
                self.rejected.append({"time_s": t, "track": episode.number, "box": boxes[j, :4].tolist()})
            else:
                kept[i] = j
        return kept

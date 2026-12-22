"""Hold the transport's original frames until the turn's final verdict."""
from __future__ import annotations


class FrameGate:
    def __init__(self):
        self._frames = []
        self._closed = False

    def push_frame(self, frame) -> None:
        if self._closed:
            raise ValueError("frames require an open turn gate")
        self._frames.append(frame)

    def close(self, allow: bool) -> list:
        """Return the held frames in order, or drop them if the turn is not allowed."""
        self._closed = True
        if not allow:
            self._frames.clear()
        return self._frames

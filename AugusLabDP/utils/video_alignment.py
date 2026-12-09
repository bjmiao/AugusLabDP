"""Face-video <-> recording time alignment for the syncope sessions.

All times are "camera time": seconds from the first camera TTL pulse, the clock of ``load_dataset``'s
``spike_matrix`` and ``experimental_label_tag``.  GLX (NIDQ) seconds = camera time + ``camera_start_s``.

Why: the face video has fewer or more frames than there are camera TTL pulses, and the old
``load_dataset`` stretched it linearly to fit (up to 12 s wrong).  The settled alignment instead
anchors the video to the laser flashes the face camera sees (plus a few cross-correlation shifts
for trains it does not see).  It is built in the analysis project (``syncope/syncope_alignment.py``,
``refine_alignment.py``) and shipped here as ``alignment_data/syncope_alignment.json``; ``load_dataset`` uses it
automatically for syncope sessions (``video_alignment='auto'``).

Library use::

    from AugusLabDP.utils.video_alignment import load_syncope_alignment

    al = load_syncope_alignment("57L_mPFC_Insular_D1_g0")   # None for sessions without an entry
    t = al.frame_times()                  # camera time of every face frame
    m = al.resample(raw_face_motion, 0.1) # raw per-frame array -> 100 ms bins
    al.quality                            # "anchored" | "partly anchored" | "unverified" | "no video"

Give it the *raw* arrays of ``face_motion.npy`` / ``face_motSVD.npy`` / ``pupil.csv``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["Alignment", "load_syncope_alignment", "ALIGNMENT_FILE"]

ALIGNMENT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alignment_data", "syncope_alignment.json")
_CACHE: dict = {}


@dataclass
class Alignment:
    """Frame <-> camera-time mapping of one session's face video (piecewise linear between anchors)."""

    session: str
    anchor_frames: np.ndarray
    anchor_times: np.ndarray
    n_frames: int
    fps: float
    duration_s: float
    camera_start_s: float
    quality: str
    trains: list

    def frame_times(self, n_frames: Optional[int] = None) -> np.ndarray:
        """Camera time (s) of each frame."""
        if self.n_frames == 0:
            raise ValueError(f"{self.session} has no face video")
        frames = np.arange(self.n_frames if n_frames is None else n_frames, dtype=float)
        t = np.interp(frames, self.anchor_frames, self.anchor_times)
        beyond = frames > self.anchor_frames[-1]
        t[beyond] = self.anchor_times[-1] + (frames[beyond] - self.anchor_frames[-1]) / self.fps
        return t

    def time_to_frame(self, t) -> np.ndarray:
        return np.interp(t, self.frame_times(), np.arange(self.n_frames))

    def resample(self, signal: np.ndarray, bin_s: float = 0.1, n_bins: Optional[int] = None) -> np.ndarray:
        """Put a per-frame signal (frames,) or (frames, k) on regular camera-time bins (bin centres)."""
        signal = np.asarray(signal, dtype=float)
        t = self.frame_times(len(signal))
        n_bins = int(self.duration_s / bin_s) if n_bins is None else n_bins
        centres = (np.arange(n_bins) + 0.5) * bin_s
        if signal.ndim == 1:
            return np.interp(centres, t, signal)
        return np.column_stack([np.interp(centres, t, signal[:, i]) for i in range(signal.shape[1])])

    def glx_to_camera(self, glx_s):
        return np.asarray(glx_s) - self.camera_start_s


def load_syncope_alignment(session: str, settled: bool = True, path: str = ALIGNMENT_FILE) -> Optional[Alignment]:
    """Alignment of one syncope session, or None when the session has no entry (other datasets).

    settled=True  flash anchors plus the cross-correlation shifts (default).
    settled=False flash anchors only.
    """
    if path not in _CACHE:
        _CACHE[path] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    d = _CACHE[path].get(session)
    if d is None:
        return None
    key = "" if settled else "flash_"
    return Alignment(session=session, anchor_frames=np.array(d[f"{key}anchor_frames"], float),
                     anchor_times=np.array(d[f"{key}anchor_times"], float), n_frames=d["n_frames"], fps=d["fps"],
                     duration_s=d["duration_s"], camera_start_s=d["camera_start_s"],
                     quality=d["quality"], trains=d["trains"])

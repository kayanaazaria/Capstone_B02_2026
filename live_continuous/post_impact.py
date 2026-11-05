"""Post-impact verification gate for fall alarms.

A real fall shows an impact burst followed by a quiet "lying still" phase. Standing up
or walking shows the opposite (quiet -> burst, or sustained activity). The gate holds a
candidate alarm until ``post_end_sec`` after the impact and only confirms it
if the window energy afterwards drops to a quiet level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ConfirmedAlarm:
    t_peak: float        # time (s) of the highest-probability window of the candidate
    peak_prob: float
    post_min_std: float  # minimum window energy during the verification period
    t_confirmed: float   # time (s) at which the alarm was confirmed


@dataclass
class VerificationStep:
    status: str          # "NONE", "CANDIDATE", "OBSERVING", "CONFIRMED", "REJECTED"
    alarm: Optional[ConfirmedAlarm] = None
    t_sec: float = 0.0
    prob: float = 0.0
    post_min_std: float = 0.0
    message: str = ""


class PostImpactVerifier:
    """Verifikasi dua tahap berbasis sinyal diam pasca-jatuh."""

    def __init__(self, threshold: float = 0.50, still_std: float = 1.40,
                 post_start_sec: float = 0.5, post_end_sec: float = 1.5,
                 cooldown_sec: float = 4.0):
        self.threshold = threshold
        self.still_std = still_std
        self.post_start = post_start_sec
        self.post_end = post_end_sec
        self.cooldown = cooldown_sec
        self._hist: list[tuple[float, float, float]] = []  # (t_start, t_end, std)
        self._cand_last_end: float | None = None
        self._cand_peak: tuple[float, float] | None = None  # (prob, t)
        self._cand_first_t: float | None = None
        self._last_alarm_t: float | None = None
        self.rejected: list[tuple[float, float, float]] = []

    def push(self, t_start: float, t_end: float, prob: float, tot_std: float) -> VerificationStep:
        self._hist.append((t_start, t_end, tot_std))
        new_candidate = False

        if prob >= self.threshold:
            if self._cand_last_end is None:
                new_candidate = True
                self._cand_first_t = t_end
            self._cand_last_end = t_end
            if self._cand_peak is None or prob > self._cand_peak[0]:
                self._cand_peak = (prob, t_end)

        # Masih dalam rentang observasi pasca-impak
        if self._cand_last_end is not None and t_end < (self._cand_last_end + self.post_end):
            if new_candidate:
                return VerificationStep(
                    status="CANDIDATE",
                    t_sec=t_end,
                    prob=prob,
                    message=f"Kandidat benturan jatuh terdeteksi (Prob: {prob:.3f}). Mengamati sinyal diam selama {self.post_end:.1f}s..."
                )
            return VerificationStep(status="OBSERVING", t_sec=t_end, prob=prob)

        # Tidak ada kandidat aktif
        if self._cand_last_end is None:
            return VerificationStep(status="NONE")

        # Periode observasi pasca-impak selesai!
        t_last, (peak_p, peak_t) = self._cand_last_end, self._cand_peak
        post = [s for (a, b, s) in self._hist if a >= t_last + self.post_start and b <= t_last + self.post_end]
        post_min = min(post) if post else 0.85

        self._cand_last_end = None
        self._cand_peak = None
        self._cand_first_t = None
        self._hist = [h for h in self._hist if h[1] >= t_end - 10.0]

        in_cooldown = self._last_alarm_t is not None and (peak_t - self._last_alarm_t) < self.cooldown
        if post_min <= self.still_std and not in_cooldown:
            self._last_alarm_t = peak_t
            confirmed = ConfirmedAlarm(peak_t, peak_p, post_min, t_end)
            return VerificationStep(
                status="CONFIRMED",
                alarm=confirmed,
                t_sec=peak_t,
                prob=peak_p,
                post_min_std=post_min,
                message=f"ALARM TERVERIFIKASI! Sinyal diam terbukti (std min={post_min:.2f} <= {self.still_std:.2f})"
            )
        else:
            self.rejected.append((peak_t, peak_p, post_min))
            reason = "dalam cooldown" if in_cooldown else f"gerakan berlanjut (std min={post_min:.2f} > {self.still_std:.2f})"
            return VerificationStep(
                status="REJECTED",
                t_sec=peak_t,
                prob=peak_p,
                post_min_std=post_min,
                message=f"False alarm digugurkan! ({reason})"
            )

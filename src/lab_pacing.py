"""Pace only the observer viewport. No changes to simulation or sensor clocks."""

from pathlib import Path


def quiet_profile():
    try:
        profile = Path("/sys/firmware/acpi/platform_profile").read_text().strip()
        return profile in ("low-power", "quiet", "cool")
    except OSError:
        return False


class FramePacer:
    def __init__(self):
        self.divisor = 1
        self.spent = 0.0
        self.next_check = self.next_change = 0.0
        self.skip = 0
        self.saver = False

        self.profile_job = None
        self.overloaded_since = None

    def poll_profile(self, now, worker):
        # Firmware reads can block. The viewport only consumes a ready result.
        if self.profile_job is not None:
            if not self.profile_job.done():
                return
            self.saver = self.profile_job.result()
            self.profile_job = None
        if now >= self.next_check:
            self.next_check = now + 5
            self.profile_job = worker.submit(quiet_profile)

    def due(self, now, fps, mode, load):
        # On quiet profiles keep more headroom but allow full rate when
        # the worker is easily meeting deadlines. Only explicit saver caps.
        saving = mode == "Power saver"
        budget = 0.64 if mode == "Automatic" and self.saver else 0.75
        # Integer cadence avoids alternating short/long intervals on a
        # periodic Qt timer. Keep a margin for input and sensor callbacks.
        floor = max(1, (fps + 29) // 30) if saving else 1
        if mode == "Fixed":
            self.divisor = 1
            self.overloaded_since = None
        elif now >= self.next_change:
            pressure = self.spent * fps / self.divisor
            if pressure > budget or (load > 0.85 and self.divisor == 1):
                # An isolated stall must not halve the frame rate for
                # several seconds after the machine has recovered.
                if self.overloaded_since is None:
                    self.overloaded_since = now
                elif now - self.overloaded_since >= 0.2:
                    self.divisor = min(max(1, fps // 10), self.divisor + 1)
                    self.next_change = now + 0.6
                    self.overloaded_since = None
            else:
                self.overloaded_since = None
                if pressure < 0.28 and load < 0.55 and self.divisor > floor:
                    self.divisor -= 1
                    self.next_change = now + 2
        self.divisor = max(self.divisor, floor)
        if 0 < self.skip < self.divisor:
            self.skip -= 1
            return False
        self.skip = self.divisor - 1
        return True

    def sample(self, seconds):
        # Avoid a single GL context warmup stalling subsequent frames.
        self.spent += 0.12 * (min(seconds, 0.12) - self.spent)

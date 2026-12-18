"""Pace only the observer viewport. No changes to simulation or sensor clocks."""

from pathlib import Path


class FramePacer:
    def __init__(self):
        self.divisor = 1
        self.spent = 0.0
        self.next_check = self.next_change = 0.0
        self.skip = 0
        self.saver = False

    def due(self, now, fps, mode, load):
        if mode == "Automatic" and now >= self.next_check:
            self.next_check = now + 5
            try:
                profile = (
                    Path("/sys/firmware/acpi/platform_profile").read_text().strip()
                )
                self.saver = profile in ("low-power", "quiet", "cool")
            except OSError:
                self.saver = False
        saving = mode == "Power saver" or (mode == "Automatic" and self.saver)
        # Integer cadence avoids alternating short/long intervals on a
        # periodic Qt timer. Keep a margin for input and sensor callbacks.
        floor = max(1, (fps + 29) // 30) if saving else 1
        if mode == "Fixed":
            self.divisor = 1
        elif now >= self.next_change:
            pressure = self.spent * fps / self.divisor
            if pressure > 0.75 or (load > 0.85 and self.divisor == 1):
                self.divisor = min(max(1, fps // 10), self.divisor + 1)
                self.next_change = now + 0.6
            elif pressure < 0.28 and load < 0.55 and self.divisor > floor:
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

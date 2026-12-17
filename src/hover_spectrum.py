"""Compare short, quantized SDK hover traces on the same frequency grid."""

import numpy as np


def spectrum(values, dt):
    """Return frequencies and combined, one-sided power per bin across axes."""
    x = np.asarray(values, dtype=float)
    window = np.hanning(len(x))
    centered = x - np.average(x, axis=0, weights=window)
    bins = np.fft.rfft(centered * window[:, None], axis=0)
    power = np.sum(abs(bins) ** 2, axis=1) / (len(x) * (window @ window))
    power[1 : (len(x) + 1) // 2] *= 2
    return np.fft.rfftfreq(len(x), dt)[1:], power[1:]


def describe(freq, power):
    if power.sum() < 1e-12:
        return "no resolved variation"
    return (
        f"RMS {np.sqrt(power.sum()):.2f}, strongest bin {freq[power.argmax()]:.2f} Hz"
    )


def compare(hover, telemetry):
    t = hover["t_s"] - hover["t_s"][0] if len(hover) else []
    sim_t = np.array([row[0]["t_s"] for row in telemetry])
    sim_t -= sim_t[0]
    if len(t) < 8 or np.any(np.diff(t) <= 0) or t[-1] > sim_t[-1]:
        print("No comparable hover window")
        return
    grid, dt = np.linspace(0, t[-1], len(t), retstep=True)
    print(
        f"Windowed hover spectra, {1 / (dt * len(t)):.2f} Hz bins. Short logs cannot establish periodic motion."
    )
    for keys, unit in [(("pitch", "roll"), "deg"), (("vgx", "vgy"), "cm/s")]:
        x = np.column_stack([np.interp(grid, t, hover[k]) for k in keys])
        freq, observed = spectrum(x, dt)
        simulated = []
        for i in range(len(telemetry[0])):
            y = np.column_stack(
                [np.interp(grid, sim_t, [row[i][k] for row in telemetry]) for k in keys]
            )
            simulated.append(spectrum(y, dt)[1])
        print(
            f"  {'/'.join(keys)} ({unit}) physical {describe(freq, observed)} | simulated fleet {describe(freq, np.mean(simulated, axis=0))}"
        )

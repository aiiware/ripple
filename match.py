"""Coincidence, time-shift background, plots, audio and answer.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, hilbert, spectrogram

FS, T, WIN = 2048, 3600, 0.015
W, L = np.load("trig_washington.npy"), np.load("trig_louisiana.npy")
bank = np.load("bank.npy")

# every same-template pair that falls in the window at some whole-second shift k (k=0: real data)
pairs = {}
for ti in range(len(bank)):
    a, b = W[W[:, 0] == ti], L[L[:, 0] == ti]
    if not len(a) or not len(b):
        continue
    d = (b[:, 1][None, :] - a[:, 1][:, None]) % T
    k = np.round(d)
    for i, j in zip(*np.nonzero(np.abs(d - k) <= WIN)):
        shift = int(k[i, j]) % T
        delay = d[i, j] - k[i, j]
        pairs.setdefault(shift, []).append(
            (np.hypot(a[i, 4], b[j, 4]), a[i, 1], b[j, 1], a[i, 2], b[j, 2], a[i, 3], b[j, 3], delay, ti))


def cluster(rows):
    """Loudest pair per moment (1 s at either site)."""
    kept = []
    for r in sorted(rows, reverse=True):
        if all(abs(r[1] - s[1]) > 1 and abs(r[2] - s[2]) > 1 for s in kept):
            kept.append(r)
    return kept


fg = cluster(pairs.get(0, []))
bg = np.array([r[0] for k, rows in pairs.items() if k for r in cluster(rows)])
nshift = T - 1
print(f"zero-lag candidates {len(fg)}; shifts {nshift}; background pairs {len(bg)}; loudest background {bg.max():.2f}")
table = []
for r in fg[:6]:
    stat, tw, tl, sw, sl, cw, cl, delay, ti = r
    n = int((bg >= stat).sum())
    far = (n + 1) / (nshift + 1)  # chance of a false pair this strong in one hour
    table.append(r)
    print(f"stat {stat:6.2f} W {tw:10.4f} L {tl:10.4f} snr {sw:5.2f}/{sl:5.2f} chi2r {cw:4.2f}/{cl:4.2f} "
          f"delay {delay * 1000:+5.1f} ms  false pairs {n}  p {far:.5f}  m {bank[int(ti)][0]:.1f}+{bank[int(ti)][1]:.1f}")

white = {s: np.load(f"white_{s}.npy") for s in ("washington", "louisiana")}
sos = butter(4, [35, 350], "bandpass", fs=FS, output="sos")
band = {s: sosfiltfilt(sos, x) for s, x in white.items()}


def cut(site, t, before=1.5, after=0.5):
    i = int(round(t * FS))
    return band[site][i - int(before * FS): i + int(after * FS)]


def save(name, x):
    fade = np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / (0.05 * FS))
    x = x * fade[:, None]
    wavfile.write(name, FS, (x / np.abs(x).max() * 30000).astype(np.int16))


for n, r in enumerate(table[:3], 1):
    tw, tl = r[1], r[2]
    both = np.stack([cut("washington", tw), cut("louisiana", tw)], 1)  # same time span: delay preserved
    save(f"candidate{n}_original.wav", both)
    up = np.stack([np.real(hilbert(x) * np.exp(2j * np.pi * 400 * np.arange(len(x)) / FS)) for x in both.T], 1)
    save(f"candidate{n}_shifted_up400Hz.wav", up)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for col, (site, t) in enumerate((("washington", tw), ("louisiana", tl))):
        x = cut(site, t, 0.4, 0.1)
        ax[0, col].plot(np.arange(len(x)) / FS - 0.4, x, lw=0.7)
        ax[0, col].set(title=f"{site}: {t:.4f} s", ylabel="whitened (sigma)")
        x = cut(site, t, 1.5, 0.5)
        f, tt, p = spectrogram(x, FS, nperseg=256, noverlap=240)
        ax[1, col].pcolormesh(tt - 1.5, f, p, shading="auto", vmax=np.quantile(p, 0.995))
        ax[1, col].set(ylim=(30, 360), xlabel="seconds from trigger", ylabel="Hz")
    fig.suptitle(f"candidate {n}: combined statistic {r[0]:.2f}, delay {r[7] * 1000:+.1f} ms")
    fig.tight_layout()
    fig.savefig(f"candidate{n}.png", dpi=110)
    plt.close(fig)
    if n == 1:
        save("sound.wav", both)
        json.dump({"washington_s": round(float(tw), 4), "louisiana_s": round(float(tl), 4)}, open("answer.json", "w"))

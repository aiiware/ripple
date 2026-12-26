"""Single-site matched filter. `python3 search.py bank` then `python3 search.py washington|louisiana`.

Templates: non-spinning, IMRPhenomA amplitude (Ajith et al.) with 2PN TaylorF2 phase,
continued linearly above the merger frequency. Original .npy files are only read.
"""
import sys
import numpy as np
from scipy.signal import welch

FS, FS2, LO, HI = 4096, 2048, 35.0, 350.0
MSUN = 4.925491e-6
SEG, EDGE = 256, 16
THRESH, NBINS = 5.0, 16
SITES = ("washington", "louisiana")


def waveform(f, m1, m2):
    M = (m1 + m2) * MSUN
    eta = m1 * m2 / (m1 + m2) ** 2
    fm, fr, sg, fc = [(a * eta**2 + b * eta + c) / (np.pi * M) for a, b, c in (
        (0.29740, 0.044810, 0.095560), (0.59411, 0.089794, 0.19111),
        (0.50801, 0.077515, 0.022369), (0.84845, 0.12848, 0.27299))]

    def psi(x):
        v = (np.pi * M * x) ** (1 / 3)
        return 3 / (128 * eta * v**5) * (
            1 + (3715 / 756 + 55 / 9 * eta) * v**2 - 16 * np.pi * v**3
            + (15293365 / 508032 + 27145 / 504 * eta + 3085 / 72 * eta**2) * v**4)

    h = np.zeros(len(f), complex)
    ok = (f >= LO) & (f <= min(HI, fc))
    x = f[ok]
    w = np.pi * sg / 2 * (fr / fm) ** (-2 / 3)
    amp = np.where(x < fm, (x / fm) ** (-7 / 6),
                   np.where(x < fr, (x / fm) ** (-2 / 3),
                            w * sg / (2 * np.pi) / ((x - fr) ** 2 + sg**2 / 4)))
    slope = (psi(fm + 0.01) - psi(fm - 0.01)) / 0.02
    phase = np.where(x < fm, psi(np.minimum(x, fm)), psi(fm) + slope * (x - fm))
    h[ok] = amp * np.exp(-1j * phase)
    return h


def spectrum(x):
    return welch(x, FS, nperseg=4 * FS, average="median")


def make_bank():
    """Greedy bank: add a point unless an existing template already matches it to 0.97."""
    f = np.arange(0, FS2 / 2 + 1 / 8, 1 / 8)
    S = 0
    for s in SITES:
        fp, p = spectrum(np.load(s + ".npy"))
        S = S + np.interp(f, fp, p) / 2
    band = (f >= LO) & (f <= HI)
    bank, vecs = [], np.empty((0, band.sum()), complex)
    for M in np.geomspace(12, 160, 300):
        for q in (1, 1.5, 2, 3, 4):
            m1, m2 = M * q / (1 + q), M / (1 + q)
            if m2 < 5:
                continue
            v = waveform(f, m1, m2)[band] / np.sqrt(S[band])
            v /= np.linalg.norm(v)
            if len(bank):
                full = np.zeros((len(bank), 8192), complex)
                full[:, np.where(band)[0]] = vecs.conj() * v
                if np.abs(np.fft.ifft(full, axis=1)).max() * 8192 >= 0.97:
                    continue
            bank.append((m1, m2))
            vecs = np.vstack([vecs, v])
    np.save("bank.npy", np.array(bank))
    print("templates:", len(bank))


def search(site):
    x = np.load(site + ".npy").astype(float)
    print("samples", len(x), "duration_s", len(x) / FS, "nan", np.isnan(x).sum(),
          "inf", np.isinf(x).sum(), "zeros", (x == 0).sum(), "std", x.std())
    flat = np.diff(np.flatnonzero(np.r_[True, np.diff(x) != 0, True])).max()
    print("longest run of identical samples:", flat)

    fp, S = spectrum(x)
    print("ASD at 50/100/200/300 Hz:", [float(np.sqrt(np.interp(v, fp, S))) for v in (50, 100, 200, 300)])
    f = np.fft.rfftfreq(len(x), 1 / FS)
    X = np.fft.rfft(x) / np.sqrt(np.interp(f, fp, S))
    X[(f < LO) | (f > HI)] = 0
    n2 = len(x) // 2
    w = np.fft.irfft(X[: n2 // 2 + 1], n2)
    w /= 1.4826 * np.median(np.abs(w))
    np.save(f"white_{site}.npy", w)

    # loudest moments, listed before anything is removed (nothing is removed here)
    a, loud = np.abs(w).copy(), []
    for _ in range(20):
        i = int(a.argmax())
        loud.append((i / FS2, a[i]))
        a[max(0, i - FS2): i + FS2] = 0
    print("loudest moments (s from start, whitened sigma):")
    for t, v in loud:
        print(f"  {t:10.3f}  {v:6.2f}")

    n, step = SEG * FS2, (SEG - 2 * EDGE) * FS2
    nseg = int(np.ceil(len(w) / step))
    pad = np.zeros(nseg * step + n)
    pad[EDGE * FS2: EDGE * FS2 + len(w)] = w
    pad *= np.sqrt((HI - LO) / (FS2 / 2))  # unit noise density inside the band
    D = [np.fft.rfft(pad[k * step: k * step + n]) for k in range(nseg)]
    fs = np.fft.rfftfreq(n, 1 / FS2)
    Sseg = np.interp(fs, fp, S)
    band = np.flatnonzero((fs >= LO) & (fs <= HI))
    bank = np.load("bank.npy")
    out = []
    for ti, (m1, m2) in enumerate(bank):
        H = waveform(fs, m1, m2)[band] / np.sqrt(Sseg[band])
        power = np.abs(H) ** 2
        cum = np.cumsum(power) / power.sum()
        edges = np.r_[0, np.searchsorted(cum, np.arange(1, NBINS) / NBINS), len(band)]
        full = np.zeros(n, complex)
        full[band] = H.conj()
        cand = []
        for k in range(nseg):
            prod = np.zeros(n, complex)
            prod[band] = D[k][band] * full[band]
            z = np.fft.ifft(prod) * n * np.sqrt(2 / (n * power.sum()))
            rho = np.abs(z[EDGE * FS2: n - EDGE * FS2])
            hot = np.flatnonzero(rho >= THRESH)
            while len(hot):  # cluster: loudest sample within 0.5 s
                group = hot[hot < hot[0] + FS2 // 2]
                j = group[rho[group].argmax()]
                cand.append((k, j, rho[j]))
                hot = hot[hot > max(j + FS2 // 4, group[-1])]
        for k, j, r in cand:
            t = (k * step + j) / FS2
            if t < 8 or t > len(w) / FS2 - 8:
                continue
            s = j + EDGE * FS2
            terms = D[k][band] * H.conj() * np.exp(2j * np.pi * band * s / n)
            parts = np.array([terms[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
            parts *= np.sqrt(2 / (n * power.sum()))
            chi = NBINS * np.sum(np.abs(parts - parts.sum() / NBINS) ** 2) / (2 * NBINS - 2)
            new = r / ((1 + chi**3) / 2) ** (1 / 6) if chi > 1 else r
            out.append((ti, t, r, chi, new))
        if ti % 25 == 0:
            print("template", ti, "of", len(bank), "triggers", len(out), flush=True)
    out = np.array(out)
    np.save(f"trig_{site}.npy", out)
    print("triggers:", len(out), "-> trig_%s.npy" % site)
    print("top 10 by reweighted SNR (time, snr, chi2r, newsnr, m1, m2):")
    seen = []
    for i in np.argsort(-out[:, 4]):
        ti, t, r, chi, new = out[i]
        if all(abs(t - u) > 1 for u in seen):
            seen.append(t)
            print(f"  {t:10.4f} {r:6.2f} {chi:5.2f} {new:6.2f} {bank[int(ti)][0]:.1f} {bank[int(ti)][1]:.1f}")
        if len(seen) == 10:
            break


if __name__ == "__main__":
    make_bank() if sys.argv[1] == "bank" else search(sys.argv[1])

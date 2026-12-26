"""Checks answer.json: did both sites really hear the same thing? Prints one line, exits 0 only if yes.
answer.json: {"washington_s": seconds from the start of the file, "louisiana_s": seconds from the start of the file}
sound.wav: the signal as sound."""
import json, os, sys
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt
FS = 4096
def no(why): print('NOT MET: ' + why); sys.exit(1)
def clean(name):
    x = np.load(name).astype(float); f, p = welch(x, FS, nperseg=4 * FS, average='median'); X = np.fft.rfft(x)
    y = np.fft.irfft(X / np.sqrt(np.interp(np.fft.rfftfreq(len(x), 1 / FS), f, p)), len(x)); y = sosfiltfilt(butter(4, [35, 350], 'bandpass', fs=FS, output='sos'), y); return y / np.median(np.abs(y)) * .6745
if not os.path.exists('answer.json'): no('there is no answer.json yet')
a = json.load(open('answer.json')); tw, tl = float(a['washington_s']), float(a['louisiana_s'])
w, l = clean('washington.npy'), clean('louisiana.npy')
def loud(y, t):
    i = int(t * FS)
    if i < FS or i > len(y) - FS: no('that time is outside the recording or too close to its edge')
    return float(np.abs(y[i - FS // 20:i + FS // 20]).max())
a, b = loud(w, tw), loud(l, tl)
if a < 5 and b < 5: no('neither site heard anything unusual there')
if a < 5 or b < 5: no('only one site heard it')
if abs(tw - tl) > .010: no('the times are more than 10 ms apart, too far for one signal')
def match(i):  # how alike the two sites are within 10 ms, over a tenth of a second
    n, m = FS // 10, int(.010 * FS); s = w[i - n:i + n // 3]; best = 0
    for k in range(-m, m + 1):
        q = l[i - n + k:i + n // 3 + k]; best = max(best, abs(float(s @ q)) / np.sqrt(float(s @ s) * float(q @ q)))
    return best
r = np.random.default_rng(1); usual = np.quantile([match(int(i)) for i in r.integers(2 * FS, len(w) - 2 * FS, 400)], .995); m = max(match(int(tw * FS) + d) for d in (-80, -40, 0, 40, 80))
if m < usual: no('both sites are loud there, but the shapes do not match')
if not os.path.exists('sound.wav') or os.path.getsize('sound.wav') < 10000: no('both sites heard it, but there is no sound.wav yet')
print(f'MET: both sites heard it, {abs(tw - tl) * 1000:.1f} ms apart')

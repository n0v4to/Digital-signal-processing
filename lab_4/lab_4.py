# pylint: disable=invalid-name,missing-docstring,too-few-public-methods

import unittest
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft
from scipy.signal import stft
from scipy.io import wavfile
from scipy.signal import find_peaks


def dft(x: np.ndarray) -> np.ndarray:
    N = len(x)
    X = np.zeros(N, dtype=np.complex128)
    
    for m in range(N):
        for n in range(N):
            X[m] += x[n] * np.exp(-1j * 2 * np.pi * m * n / N)
    
    return X


def real_stft(x: np.ndarray, segment: int, overlap: int) -> np.ndarray:
    n = x.shape[0]
    assert len(x.shape) == 1
    assert segment < n
    assert overlap < segment
    
    step = segment - overlap
    num_segments = (n - segment) // step + 1
    freq_bins = segment // 2 + 1
    
    spectrum = np.zeros((freq_bins, num_segments), dtype=np.complex128)
    window = np.ones(segment)
    
    for k in range(num_segments):
        start = k * step
        segment_data = x[start:start + segment] * window
        full_fft = dft(segment_data)
        spectrum[:, k] = full_fft[:freq_bins]
    
    return spectrum


class Test(unittest.TestCase):
    class Params:
        def __init__(self, n: int, segment: int, overlap: int) -> None:
            self.n = n
            self.segment = segment
            self.overlap = overlap

        def __str__(self) -> str:
            return f"n={self.n} segment={self.segment} overlap={self.overlap}"

    def test_dft(self) -> None:
        for n in (10, 11, 12, 13, 14, 15, 16):
            with self.subTest(n=n):
                np.random.seed(0)
                x = np.random.rand(n) + 1j * np.random.rand(n)
                actual = dft(x)
                expected = fft(x)
                self.assertTrue(np.allclose(actual, expected))

    def test_stft(self) -> None:
        params_list = (
            Test.Params(50, 10, 5),
            Test.Params(50, 10, 6),
            Test.Params(50, 10, 7),
            Test.Params(50, 10, 8),
            Test.Params(50, 10, 9),
            Test.Params(101, 15, 7),
            Test.Params(101, 15, 8),
        )

        for params in params_list:
            with self.subTest(params=str(params)):
                np.random.seed(0)
                x = np.random.rand(params.n)
                actual = real_stft(x, params.segment, params.overlap)
                _, _, expected = stft(
                    x,
                    boundary=None,
                    nperseg=params.segment,
                    noverlap=params.overlap,
                    padded=False,
                    window="boxcar",
                )
                assert isinstance(expected, np.ndarray)
                self.assertTrue(np.allclose(actual, params.segment * expected))


def plot_spectrogram_simple(x, fs, title="Spectrogram"):
    nperseg = min(4096, len(x) // 4)
    noverlap = nperseg // 2
    f, t, Zxx = stft(x, fs, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    power = np.abs(Zxx) ** 2
    
    plt.figure(figsize=(14, 8))
    
    plt.pcolormesh(t, f, 10 * np.log10(power + 1e-10), 
                   shading='gouraud', cmap='inferno')
    
    plt.colorbar(label='Power [dB]')
    plt.xlabel('Time [sec]')
    plt.ylabel('Frequency [Hz]')
    plt.title(title)
    plt.ylim(0, 2000)
    plt.tight_layout()
    
    plt.savefig('spectrogram.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return f, t, power


def main():

    print("\nТесты")
    unittest.main(argv=[''], exit=False)
    
    music_file = "6413-14.wav"
    
    fs, data = wavfile.read(music_file)
    print(f"\nЗагружен файл: {music_file}")
    print(f"  Частота дискретизации: {fs} Гц")
    print(f"  Длительность: {len(data)/fs:.2f} с")
    
    if len(data.shape) > 1:
        data = data[:, 0]
    
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    else:
        x = data.astype(np.float32)
    
    f, t, power = plot_spectrogram_simple(x, fs, title=f"Spectrogram: {music_file}")
    
    mean_power = np.mean(power, axis=1)
    
    peaks_idx, _ = find_peaks(mean_power, height=np.max(mean_power) * 0.3)
    peak_freqs = f[peaks_idx]
    
    print(f"\nДоминирующие частоты: {peak_freqs}")
    
    note_freqs = {
        261.63: "C4", 277.18: "C#4", 293.66: "D4", 311.13: "D#4",
        329.63: "E4", 349.23: "F4", 369.99: "F#4", 392.00: "G4",
        415.30: "G#4", 440.00: "A4", 466.16: "A#4", 493.88: "B4",
        523.25: "C5", 554.37: "C#5", 587.33: "D5", 622.25: "D#5",
        659.25: "E5", 698.46: "F5", 739.99: "F#5", 783.99: "G5",
        830.61: "G#5", 880.00: "A5", 932.33: "A#5", 987.77: "B5"
    }
    
    print("\nРасшифровка нот:")
    for freq in peak_freqs:
        closest = min(note_freqs.keys(), key=lambda x: abs(x - freq))
        note = note_freqs[closest]
        print(f"  {freq:.1f} Гц → {note}")
    
    power_over_time = np.mean(power, axis=0)
    
    time_peaks, _ = find_peaks(power_over_time, height=np.max(power_over_time) * 0.4)
    
    if len(time_peaks) > 1:
        time_diffs = np.diff(t[time_peaks])
        avg_note_duration = np.mean(time_diffs)
        
        tempo = 60 / avg_note_duration if avg_note_duration > 0 else 0
        
        print(f"\nСредняя длительность ноты: {avg_note_duration:.2f} с")
        print(f"Предполагаемый темп: {tempo:.0f} ударов в минуту")

if __name__ == "__main__":
    main()
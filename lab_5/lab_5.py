# pylint: disable=invalid-name
# pylint: disable=missing-docstring
# pylint: disable=too-few-public-methods

import unittest
import numpy as np
from scipy.signal import stft, istft
from scipy.fft import ifft
from scipy.io import wavfile


def idft(x: np.ndarray) -> np.ndarray:
    N = len(x)
    signal = np.zeros(N, dtype=np.complex128)
    
    for n in range(N):
        for m in range(N):
            signal[n] += x[m] * np.exp(1j * 2 * np.pi * m * n / N)
        signal[n] /= N
    
    return signal


def real_istft(spectrum: np.ndarray, segment: int, overlap: int) -> np.ndarray:
    assert len(spectrum.shape) == 2
    assert spectrum.shape[0] == segment // 2 + 1
    
    freq_bins, num_segments = spectrum.shape
    step = segment - overlap
    
    full_spectrum = np.zeros((segment, num_segments), dtype=np.complex128)
    
    full_spectrum[:freq_bins, :] = spectrum
    
    for k in range(1, freq_bins - 1):
        full_spectrum[segment - k, :] = np.conj(spectrum[k, :])
    
    segments_time = np.zeros((segment, num_segments), dtype=np.complex128)
    for t in range(num_segments):
        segments_time[:, t] = idft(full_spectrum[:, t])
    
    window = np.ones(segment)
    
    output_len = step * (num_segments - 1) + segment
    y = np.zeros(output_len, dtype=np.float64)
    window_sum = np.zeros(output_len, dtype=np.float64)
    
    for t in range(num_segments):
        start = t * step
        end = start + segment
        y[start:end] += np.real(segments_time[:, t]) * window
        window_sum[start:end] += window ** 2
    
    mask = window_sum > 1e-10
    y[mask] /= window_sum[mask]
    
    return y


class Test(unittest.TestCase):
    class Params:
        def __init__(self, n: int, segment: int, overlap: int) -> None:
            self.n = n
            self.segment = segment
            self.overlap = overlap

        def __str__(self) -> str:
            return f"n={self.n} segment={self.segment} overlap={self.overlap}"

    def test_idft(self) -> None:
        for n in (10, 11, 12, 13, 14, 15, 16):
            with self.subTest(n=n):
                np.random.seed(0)
                x = np.random.rand(n) + 1j * np.random.rand(n)
                actual = idft(x)
                expected = ifft(x)
                self.assertTrue(np.allclose(actual, expected))

    @unittest.skip
    def test_istft_unmodified(self) -> None:
        self._test_istft(False)

    @unittest.skip
    def test_istft_modified(self) -> None:
        self._test_istft(True)

    def _test_istft(self, modify: bool) -> None:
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

                _, _, s = stft(
                    x,
                    boundary=None,
                    nperseg=params.segment,
                    noverlap=params.overlap,
                    padded=False,
                    window="boxcar",
                )

                assert isinstance(s, np.ndarray)

                if modify:
                    low_pass_filter = np.concatenate(
                        (
                            np.ones(s.shape[0] // 2),
                            np.zeros(s.shape[0] - s.shape[0] // 2),
                        )
                    )
                    for column in np.arange(s.shape[1]):
                        s[:, column] = s[:, column] * low_pass_filter

                _, expected = istft(
                    s,
                    boundary=None,
                    nperseg=params.segment,
                    noverlap=params.overlap,
                    window="boxcar",
                )

                assert isinstance(expected, np.ndarray)

                actual = real_istft(s * params.segment, params.segment, params.overlap)

                self.assertTrue(np.allclose(actual, expected))


def robotize_effect(x, fs, nperseg=None, noverlap=None, window='hann'):
    if nperseg is None:
        nperseg = int(0.02 * fs)
    if noverlap is None:
        noverlap = nperseg // 2
    
    f, t, Zxx = stft(x, fs, window=window, nperseg=nperseg, noverlap=noverlap)
    
    Zxx_robot = np.abs(Zxx)
    
    _, y = istft(Zxx_robot, fs, window=window, nperseg=nperseg, noverlap=noverlap)
    
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    
    return y


def main() -> None:
    unittest.main(argv=[''], exit=False)
    
    input_file = "Запись.wav"
    
    try:
        fs, data = wavfile.read(input_file)
        
        if len(data.shape) > 1:
            data = data[:, 0]
        
        if data.dtype == np.int16:
            x = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            x = data.astype(np.float32) / 2147483648.0
        else:
            x = data.astype(np.float32)
        
        nperseg = int(0.02 * fs)
        noverlap = nperseg // 2
        
        y = robotize_effect(x, fs, nperseg=nperseg, noverlap=noverlap)
        
        output_file = "output_robotized.wav"
        y_int16 = (y * 32767).astype(np.int16)
        wavfile.write(output_file, fs, y_int16)
        
    except FileNotFoundError:
        print(f"Файл {input_file} не найден")


if __name__ == "__main__":
    main()
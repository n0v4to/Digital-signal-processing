import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve, deconvolve, find_peaks
import os

from typing import Callable, Final, Optional

MORSE_LETTER_INTRASPACE: Final[str] = " "
MORSE_LETTER_INTERSPACE: Final[str] = "   "
MORSE_WORD_INTERSPACE: Final[str] = "       "

MORSE_CODES: Final[dict[str, str]] = {
    "a": ".-", "b": "-...", "c": "-.-.", "d": "-..", "e": ".",
    "f": "..-.", "g": "--.", "h": "....", "i": "..", "j": ".---",
    "k": "-.-", "l": ".-..", "m": "--", "n": "-.", "o": "---",
    "p": ".--.", "q": "--.-", "r": ".-.", "s": "...", "t": "-",
    "u": "..-", "v": "...-", "w": ".--", "x": "-..-", "y": "-.--",
    "z": "--..", " ": MORSE_WORD_INTERSPACE,
}

REVERSE_MORSE_CODES = {
    code: letter for letter, code in MORSE_CODES.items() if letter != " "
}

def morse_encode(message: str, unit_size: int) -> np.ndarray:
    def interspace(
        items: list[str], space_item: str, predicate: Callable[[str, str], bool]
    ) -> list[str]:
        result = list[str]()
        prev: Optional[str] = None
        for item in items:
            if prev is not None and predicate(prev, item):
                result.append(space_item)
            result.append(item)
            prev = item
        return result

    codes = [MORSE_CODES[letter] for letter in message]
    codes = interspace(
        codes,
        MORSE_LETTER_INTERSPACE,
        lambda lhs, rhs: MORSE_WORD_INTERSPACE not in (lhs, rhs),
    )
    chars = [char for code in codes for char in code]
    chars = interspace(
        chars,
        MORSE_LETTER_INTRASPACE,
        lambda lhs, rhs: MORSE_LETTER_INTRASPACE not in (lhs, rhs),
    )

    dot = np.ones(unit_size)
    dash = np.ones(3 * unit_size)
    unit_count = chars.count(" ") + chars.count(".") + 3 * chars.count("-")
    signal = np.zeros(unit_count * unit_size)

    index = 0
    for char in chars:
        if char == " ":
            index += unit_size
        elif char == ".":
            signal[index : index + len(dot)] += dot
            index += len(dot)
        elif char == "-":
            signal[index : index + len(dash)] += dash
            index += len(dash)
        else:
            raise Exception(f"Invalid char: `{char}`.")

    return signal


def build_lowpass_filter(w0: float, N: int) -> np.ndarray:
    if N % 2 == 0:
        N += 1
    delay = N // 2
    n = np.arange(N) - delay
    h = np.zeros(N)
    for i, ni in enumerate(n):
        if ni == 0:
            h[i] = w0 / np.pi
        else:
            h[i] = np.sin(w0 * ni) / (np.pi * ni)
    return h


def run_length_encoding(binary_signal: np.ndarray) -> list[tuple[int, int]]:
    binary_signal = np.asarray(binary_signal, dtype=int)
    runs = []
    value = binary_signal[0]
    count = 1
    for sample in binary_signal[1:]:
        if sample == value:
            count += 1
        else:
            runs.append((int(value), count))
            value = sample
            count = 1
    runs.append((int(value), count))
    return runs


def decode_morse_from_signal(
    x_rec: np.ndarray,
    M: int,
    threshold: float,
    delay: int,
) -> tuple[str, str, np.ndarray]:
    x_bin = np.where(x_rec >= threshold, 1, 0)
    x_bin = x_bin[delay:]
    runs = run_length_encoding(x_bin)

    while runs and runs[0][0] == 0:
        runs.pop(0)
    while runs and runs[-1][0] == 0:
        runs.pop()

    morse_words = []
    current_word = []
    current_letter = ""

    for value, length in runs:
        units = length / M

        if value == 1:
            if units < 2:
                current_letter += "."
            else:
                current_letter += "-"
        else:
            if units < 2:
                pass
            elif units < 5:
                if current_letter:
                    current_word.append(current_letter)
                    current_letter = ""
            else:
                if current_letter:
                    current_word.append(current_letter)
                    current_letter = ""
                if current_word:
                    morse_words.append(current_word)
                    current_word = []

    if current_letter:
        current_word.append(current_letter)
    if current_word:
        morse_words.append(current_word)

    decoded_words = []
    for word in morse_words:
        decoded_word = ""
        for code in word:
            decoded_word += REVERSE_MORSE_CODES.get(code, "?")
        decoded_words.append(decoded_word)

    message = " ".join(decoded_words)
    morse_text = " / ".join(" ".join(word) for word in morse_words)

    return message, morse_text, x_bin


def main():
    os.makedirs("plots", exist_ok=True)
    plt.ioff()

    filename = "6413-14.npy"
    data = np.load(filename)

    y = np.ravel(data[0, :])
    v = np.ravel(data[1, :])
    h_realizations = data[2:, :]

    print(f"\n Загружен файл: {filename}")
    print(f"  Длина сигнала y: {len(y)}")
    print(f"  Длина шума v: {len(v)}")
    print(f"  Количество реализаций ИХ: {h_realizations.shape[0]}")

    print("\n Оценка искажающей импульсной характеристики")

    h_est = np.mean(h_realizations, axis=0)

    plt.figure(figsize=(12, 4))
    plt.plot(h_est)
    plt.title("Оценка искажающей ИХ (усреднённая)")
    plt.xlabel("n")
    plt.ylabel("h[n]")
    plt.grid()
    plt.savefig("plots/h_estimated.png", dpi=150, bbox_inches="tight")
    plt.close()

    threshold_h = 0.1 * np.max(np.abs(h_est))
    significant_idx = np.where(np.abs(h_est) > threshold_h)[0]

    if len(significant_idx) == 0:
        print("  Ошибка: не найдено значимых отсчётов ИХ")
        return

    h_clean = np.zeros_like(h_est)
    h_clean[significant_idx] = h_est[significant_idx]
    h_hat = h_clean[: significant_idx[-1] + 1]

    print(f"  Оригинальная длина ИХ: {len(h_est)}")
    print(f"  Длина после обрезки: {len(h_hat)}")
    print(f"  Значимые индексы: {significant_idx}")
    print(f"  Прихорошенная ИХ: {h_hat}")

    if len(significant_idx) == 2:
        idx0, idx1 = significant_idx[0], significant_idx[1]
        h0 = h_hat[idx0]
        h_delay = h_hat[idx1]
        delay_h = idx1 - idx0
        root_abs = abs(-h_delay / h0) ** (1 / delay_h)
        print(f"\n  Проверка устойчивости:")
        print(f"    H(z) = {h0:.6f} + {h_delay:.6f} z^(-{delay_h})")
        print(f"    |p_k| = {root_abs:.6f}")
        print(f"    Обратный фильтр устойчив: {root_abs < 1}")
    else:
        print(f"\n  ИХ содержит {len(significant_idx)} значимых отсчётов")

    plt.figure(figsize=(12, 4))
    plt.stem(np.arange(len(h_hat)), h_hat)
    plt.title("Прихорошенная оценка ИХ")
    plt.xlabel("n")
    plt.ylabel("h[n]")
    plt.grid()
    plt.savefig("plots/h_clean.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n Определение параметров Морзе")

    Y = np.abs(np.fft.rfft(y - np.mean(y)))
    w_y = np.linspace(0, np.pi, len(Y))

    plt.figure(figsize=(12, 4))
    plt.plot(w_y, Y)
    plt.title("Амплитудный спектр наблюдаемого сигнала")
    plt.xlabel("ω, рад/отсчёт")
    plt.ylabel("|Y(ω)|")
    plt.grid()
    plt.savefig("plots/spectrum_y.png", dpi=150, bbox_inches="tight")
    plt.close()

    search_mask = (w_y > 0.03) & (w_y < 0.5)
    Y_search = Y[search_mask]
    w_search = w_y[search_mask]

    peaks, _ = find_peaks(Y_search, distance=50)
    main_peak = peaks[np.argmax(Y_search[peaks])]
    w0_found = w_search[main_peak]

    M = round(np.pi / w0_found)
    w0 = np.pi / M

    print(f"  Найденная частота пика: {w0_found:.6f} рад/отсчёт")
    print(f"  M = {M} отсчётов")
    print(f"  ω0 = π / M = {w0:.6f} рад/отсчёт")

    print("\n Применение НЧ-фильтра")

    N = 51
    delay = N // 2
    h_lpf = build_lowpass_filter(w0, N)

    plt.figure(figsize=(12, 4))
    plt.plot(h_lpf)
    plt.title(f"Импульсная характеристика НЧ-фильтра (N={N})")
    plt.xlabel("n")
    plt.ylabel("h_НЧ[n]")
    plt.grid()
    plt.savefig("plots/lpf_filter.png", dpi=150, bbox_inches="tight")
    plt.close()

    x_conv_est = convolve(y, h_lpf, mode="full")

    plt.figure(figsize=(12, 4))
    plt.plot(x_conv_est)
    plt.title("Оценка x[n] * h[n] после НЧ-фильтрации")
    plt.xlabel("n")
    plt.grid()
    plt.savefig("plots/after_lpf.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n Развёртка сигнала")

    x_rec, remainder = deconvolve(x_conv_est, h_hat)
    print(f"  Длина восстановленного сигнала: {len(x_rec)}")
    print(f"  Максимальный модуль остатка: {np.max(np.abs(remainder)):.6f}")

    plt.figure(figsize=(12, 4))
    plt.plot(x_rec)
    plt.title("Восстановленный сигнал до пороговой обработки")
    plt.xlabel("n")
    plt.grid()
    plt.savefig("plots/recovered_signal.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n Декодирование сообщения")

    message, morse_text, x_bin = decode_morse_from_signal(
        x_rec=x_rec, M=M, threshold=0.5, delay=delay
    )

    print(f"\n  Расшифрованное сообщение: {message}")
    print(f"\n  Сообщение в коде Морзе: {morse_text}")

    plt.figure(figsize=(12, 4))
    plt.plot(x_bin)
    plt.title("Восстановленный сигнал после пороговой обработки")
    plt.xlabel("n")
    plt.grid()
    plt.savefig("plots/binary_signal.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n Вычисление MSE")

    x_ideal = morse_encode(message, M)
    x_rec_aligned = x_rec[delay : delay + len(x_ideal)]

    mse = np.mean((x_ideal - x_rec_aligned) ** 2)
    print(f"  MSE = {mse:.6f}")

    plt.figure(figsize=(12, 4))
    plt.plot(x_ideal, label="Идеальный сигнал", alpha=0.7)
    plt.plot(x_rec_aligned, label="Восстановленный сигнал", alpha=0.7)
    plt.title("Сравнение идеального и восстановленного сигналов")
    plt.xlabel("n")
    plt.legend()
    plt.grid()
    plt.savefig("plots/comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()
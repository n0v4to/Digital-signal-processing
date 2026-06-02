import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wavfile
import scipy.signal.windows as windows
import statsmodels.tsa.stattools as stattools
import pyreaper
import warnings
warnings.filterwarnings('ignore')
import os

os.makedirs('plots', exist_ok=True)

def load_audio(file_path):
    fs, data = wavfile.read(file_path)
    
    if len(data.shape) > 1:
        data = data[:, 0]
    
    data = data.astype(np.float32)
    data = data / np.max(np.abs(data))
    
    return fs, data

def my_acf(x, m):
    N = len(x)
    if m >= N or m < 0:
        return 0
    
    mu_x = np.mean(x)
    x_centered = x - mu_x
    
    if m == 0:
        return np.sum(x_centered ** 2) / N
    
    acf_value = 0
    for k in range(N - m):
        acf_value += x_centered[k] * x_centered[k + m]
    
    acf_value /= (N - m)
    return acf_value

def test_my_acf(x):
    m_values = [0, 1, 5, 10, 20, 50]
    
    print("Сравнение my_acf с библиотечной функцией:")
    print("m\tmy_acf\t\tstatsmodels\tРазница")
    print("-" * 50)
    
    variance = np.var(x)
    
    for m in m_values:
        if m < len(x):
            my_result = my_acf(x, m)
            lib_norm = stattools.acf(x, nlags=m, adjusted=True)[m]
            lib_result = lib_norm * variance
            diff = np.abs(my_result - lib_result)
            print(f"{m}\t{my_result:.6f}\t{lib_result:.6f}\t{diff:.6f}")

def estimate_pitch_acf(x, fs, min_freq=50, max_freq=500):
    max_lag = int(fs / min_freq)
    min_lag = int(fs / max_freq)
    
    acf_values = stattools.acf(x, nlags=max_lag, adjusted=True)
    
    search_acf = acf_values[min_lag:max_lag + 1]
    peak_index = np.argmax(search_acf) + min_lag
    
    period = peak_index / fs
    pitch_freq = 1 / period if period > 0 else 0
    
    return pitch_freq, acf_values, peak_index

def my_dtft(x, fs, f):
    N = len(x)
    n = np.arange(N)
    
    omega = 2 * np.pi * np.array(f) / fs
    
    if np.isscalar(omega):
        exp_part = np.exp(-1j * omega * n)
        X = np.dot(x, exp_part)
        return np.abs(X)
    else:
        X = np.zeros(len(omega), dtype=complex)
        for i, w in enumerate(omega):
            exp_part = np.exp(-1j * w * n)
            X[i] = np.dot(x, exp_part)
        return np.abs(X)

def estimate_pitch_dtft(x, fs, min_freq=40, max_freq=500, step=0.5):
    freqs = np.arange(min_freq, max_freq + step, step)
    spectrum = my_dtft(x, fs, freqs)
    
    peak_index = np.argmax(spectrum)
    pitch_freq = freqs[peak_index]
    
    return pitch_freq, freqs, spectrum, peak_index

def estimate_pitch_reaper(x, fs):
    int16_info = np.iinfo(np.int16)
    x_int16 = (x * min(int16_info.min, int16_info.max)).astype(np.int16)
    
    pm_times, pm, f_times, f, _ = pyreaper.reaper(x_int16, fs)
    
    valid_f = f[f != -1]
    avg_freq = np.mean(valid_f) if len(valid_f) > 0 else 0
    
    return avg_freq, pm_times, pm, f_times, f

def plot_reaper_results(t, x, pm_times, pm, f_times, f, fs):
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(t, x, 'b-', alpha=0.7, linewidth=0.5)
    
    valid_pm_indices = (pm_times * fs).astype(int)
    valid_pm_indices = valid_pm_indices[valid_pm_indices < len(x)]
    plt.scatter(t[valid_pm_indices], x[valid_pm_indices], 
               marker='x', color='red', s=50, label='Pitch marks')
    
    plt.xlabel('Время (с)')
    plt.ylabel('Амплитуда')
    plt.title('Сигнал с метками периодов (Pitch marks)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 1, 2)
    plt.plot(f_times, f, 'g-', linewidth=1.5)
    plt.xlabel('Время (с)')
    plt.ylabel('Частота (Гц)')
    plt.title('Частота основного тона (F0)')
    plt.grid(True)
    plt.ylim([0, 500])
    
    plt.tight_layout()
    plt.savefig('plots/reaper_results.png', dpi=150, bbox_inches='tight')
    plt.show()

def psola(x, fs, k):
    int16_info = np.iinfo(np.int16)
    x_int16 = (x * min(int16_info.min, int16_info.max)).astype(np.int16)
    
    try:
        pm_times, pm, f_times, f, _ = pyreaper.reaper(x_int16, fs)
    except:
        return x
    
    pm_indices = (pm_times * fs).astype(int)
    pm_indices = pm_indices[pm_indices < len(x)]
    
    if len(pm_indices) < 2:
        print("Недостаточно меток периодов для PSOLA")
        return x
    
    segments = []
    
    for i, idx in enumerate(pm_indices):
        if i < len(pm_indices) - 1:
            T = pm_indices[i + 1] - pm_indices[i]
        else:
            T = pm_indices[i] - pm_indices[i - 1]
        
        half_len = int(T)
        start = max(0, idx - half_len)
        end = min(len(x), idx + half_len)
        
        if end - start < 2:
            continue
            
        segment = x[start:end].copy()
        window_len = len(segment)
        window = windows.triang(window_len)
        segment *= window
        segments.append(segment)
    
    if len(segments) == 0:
        return x
    
    new_step = int(np.mean(np.diff(pm_indices)) * k)
    output_len = int(len(x) * k)
    y = np.zeros(output_len)
    
    current_pos = 0
    for i, segment in enumerate(segments):
        if current_pos + len(segment) > output_len:
            break
        y[current_pos:current_pos + len(segment)] += segment
        current_pos += new_step
    
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    
    return y

def main():
    
    input_file = "Запись.wav"
    try:
        fs, x = load_audio(input_file)
        print(f"Загружен файл: {input_file}")
        print(f"Частота дискретизации: {fs} Гц")
        print(f"Длительность: {len(x)/fs:.2f} с")
    except FileNotFoundError:
        print(f"Ошибка: файл {input_file} не найден")
        return
    
    t = np.arange(len(x)) / fs
    
    segment_len = min(len(x), int(0.1 * fs))
    x_segment = x[:segment_len]

    print("Тестирование my_acf")
    threshold = 0.01
    for i in range(min(50000, len(x))):
        if abs(x[i]) > threshold:
            start_idx = i
            break

    segment_len = min(len(x) - start_idx, int(0.1 * fs))
    x_segment = x[start_idx:start_idx + segment_len]

    print(f"Начало речи на {start_idx/fs:.2f} с")
    test_my_acf(x_segment)
    
    pitch_acf, acf_values, peak_index = estimate_pitch_acf(x_segment, fs)
    peak_time_ms = peak_index / fs * 1000
    
    print(f"\nОценка по АКФ: {pitch_acf:.1f} Гц")
    print(f"Пик на задержке: {peak_index} отсчетов = {peak_time_ms:.1f} мс")
    
    plt.figure(figsize=(12, 4))
    lags_ms = np.arange(len(acf_values)) / fs * 1000
    plt.plot(lags_ms, acf_values)
    plt.plot(peak_time_ms, acf_values[peak_index], 'ro', markersize=10, 
             label=f'Пик: {peak_time_ms:.1f} мс → {pitch_acf:.1f} Гц')
    plt.xlabel('Задержка (мс)')
    plt.ylabel('Значение АКФ')
    plt.title('Автокорреляционная функция')
    plt.grid(True)
    plt.xlim([0, 20])
    plt.legend()
    plt.savefig('plots/acf_plot.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(" Оценка по ДВПФ")
    pitch_dtft, freqs, spectrum, peak_freq_index = estimate_pitch_dtft(x_segment, fs)
    
    print(f"Оценка по ДВПФ: {pitch_dtft:.1f} Гц")
    
    plt.figure(figsize=(12, 4))
    plt.plot(freqs, spectrum)
    plt.plot(pitch_dtft, spectrum[peak_freq_index], 'ro', markersize=10,
             label=f'Пик: {pitch_dtft:.1f} Гц')
    plt.xlabel('Частота (Гц)')
    plt.ylabel('Амплитуда')
    plt.title('Амплитудный спектр (ДВПФ)')
    plt.grid(True)
    plt.xlim([0, 500])
    plt.legend()
    plt.savefig('plots/dtft_plot.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Оценка с помощью Google REAPER")
    pitch_reaper, pm_times, pm, f_times, f = estimate_pitch_reaper(x, fs)
    print(f"Оценка REAPER: {pitch_reaper:.1f} Гц")
    
    plot_reaper_results(t, x, pm_times, pm, f_times, f, fs)
    
    print("Таблица оценок основной частоты голоса:")
    print("-" * 40)
    print(f"{'Метод':<20} {'Частота (Гц)':<15}")
    print("-" * 40)
    print(f"{'АКФ':<20} {pitch_acf:<15.1f}")
    print(f"{'ДВПФ':<20} {pitch_dtft:<15.1f}")
    print(f"{'Google REAPER':<20} {pitch_reaper:<15.1f}")
    print("-" * 40)
    
    with open('pitch_estimates.txt', 'w', encoding='utf-8') as f_table:
        f_table.write("Оценки основной частоты голоса\n")
        f_table.write("=" * 40 + "\n")
        f_table.write(f"Метод АКФ: {pitch_acf:.1f} Гц\n")
        f_table.write(f"Метод ДВПФ: {pitch_dtft:.1f} Гц\n")
        f_table.write(f"Google REAPER: {pitch_reaper:.1f} Гц\n")
    
    print("Изменение основного тона с помощью PSOLA")
    
    k_values = [0.7, 1.3]
    
    for k in k_values:
        if k < 1:
            print(f"\nПонижение частоты (k={k})...")
        else:
            print(f"\nПовышение частоты (k={k})...")
        
        y = psola(x, fs, k)
        
        output_file = f'output_psola_k{k}.wav'
        y_int16 = (y * 32767).astype(np.int16)
        wavfile.write(output_file, fs, y_int16)
        print(f"Сохранено в файл: {output_file}")

if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wavfile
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

def shift(x, fs, dt, at, f):
    N = len(x)
    t_original = np.arange(N) / fs
    
    t_shifted = t_original - (dt + at * np.sin(2 * np.pi * f * t_original))
    
    if not np.all(np.diff(t_shifted) > 0):
        print(f"  Предупреждение: при dt={dt}, at={at}, f={f} нарушен порядок отсчетов")
    
    y = np.interp(t_shifted, t_original, x, left=0, right=0)
    
    return y

def chorus_effect(x, fs, voices_params):
    y = x.copy()
    
    for i, params in enumerate(voices_params):
        dt = params['dt']
        at = params['at']
        f = params['f']
        gain = params.get('gain', 0.7)
        
        print(f"  Голос {i+1}: dt={dt*1000:.0f} мс, at={at*1000:.0f} мс, f={f} Гц, gain={gain}")
        
        shifted = shift(x, fs, dt, at, f)
        y += gain * shifted
    
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    
    return y

def main():
    input_file = "Запись.wav"
    
    try:
        fs, x = load_audio(input_file)
        print(f"  Загружен файл: {input_file}")
        print(f"  Частота дискретизации: {fs} Гц")
        print(f"  Длительность: {len(x)/fs:.2f} с")
    except FileNotFoundError:
        print(f"  Ошибка файл {input_file} не найден")
        return
    
    voices = [
        {'dt': 0.020, 'at': 0.010, 'f': 3.0, 'gain': 0.6},
        {'dt': 0.025, 'at': 0.012, 'f': 3.2, 'gain': 0.5},
        {'dt': 0.030, 'at': 0.008, 'f': 2.8, 'gain': 0.4},
    ]
    
    print("\n  Параметры голосов:")
    y = chorus_effect(x, fs, voices)
    
    y_int16 = (y * 32767).astype(np.int16)
    wavfile.write('output_chorus.wav', fs, y_int16)

if __name__ == "__main__":
    main()
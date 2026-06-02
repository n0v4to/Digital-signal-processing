import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import write
from scipy.signal import sawtooth, square
from scipy.io import wavfile

def tone(f, t, waveform='harmonic', fs=44100):
    n_samples = int(t * fs)
    time = np.linspace(0, t, n_samples, endpoint=False)
    phase = 2 * np.pi * f * time

    if waveform == 'harmonic':  
        signal = np.sin(phase)
    elif waveform == 'square':
        signal = square(phase, duty=0.5)
    elif waveform == 'triangle':
        signal = sawtooth(phase, width=0.5)
    elif waveform == 'sawtooth':
        signal = sawtooth(phase)
    else:
        raise ValueError(f"Неизвестная форма сигнала: {waveform}")

    return signal.astype(np.float32)


def musical_tone(f, t, waveform='harmonic', fs=44100, db=-20, harmonics_amp=None):
    n_samples = int(t * fs)
    
    if harmonics_amp is None:
        harmonics_amp = [1.0, 0.5, 0.3, 0.2, 0.1]

    composite_signal = np.zeros(n_samples)
    
    for i, amp in enumerate(harmonics_amp):
        harmonic_freq = f * (i + 1)
        if harmonic_freq < fs / 2:
            harmonic_signal = tone(harmonic_freq, t, waveform, fs)
            composite_signal += amp * harmonic_signal[:n_samples]
    
    if np.max(np.abs(composite_signal)) > 0:
        composite_signal = composite_signal / np.max(np.abs(composite_signal))
    
    if db < 0:
        end_amplitude = 10 ** (db / 20)
        time_indices = np.arange(n_samples)
        a = end_amplitude ** (1 / n_samples)
        
        if a < 1:
            envelope = a ** time_indices
        else:
            envelope = a ** time_indices
            envelope = envelope / np.max(envelope)
        
        composite_signal = composite_signal * envelope
    
    return composite_signal.astype(np.float32)


def generate_melody():
    fs = 44100
    
    notes = {
        'C2': 65.41,
        'D2': 73.42,
        'E2': 82.41,
        'F2': 87.31,
        'G2': 98.00,
        'A2': 110.00,
        'B2': 123.47,
    }
    
    melody_notes = [
        ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('E2', 0.5), ('F2', 0.5), ('G2', 0.5),   
        ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('F2', 0.5), ('G2', 0.5), ('A2', 0.5),
        ('C2', 0.5), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('E2', 0.5), ('F2', 0.5), ('G2', 0.5),
        ('B2', 0.2), ('B2', 0.5), ('A2', 0.5), ('G2', 0.5), ('F2', 0.5),
        ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('E2', 0.5), ('F2', 0.5), ('G2', 0.5),   
        ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('F2', 0.5), ('G2', 0.5), ('A2', 0.5),
        ('C2', 0.5), ('C2', 0.2), ('C2', 0.2), ('C2', 0.5), ('D2', 0.2), ('C2', 0.5), ('E2', 0.5), ('F2', 0.5), ('G2', 0.5),
        ('B2', 0.2), ('B2', 0.5), ('A2', 0.5), ('G2', 0.5), ('F2', 0.5),
    ]
    
    melody_parts = []
    
    for note_name, duration in melody_notes:
        freq = notes[note_name]
        note_signal = musical_tone(
            f=freq,
            t=duration,
            waveform='harmonic',
            fs=fs,
            db=-15,
            harmonics_amp=[1.0, 0.3, 0.1]
        )
        melody_parts.append(note_signal)
    
    full_melody = np.concatenate(melody_parts)
    silence = np.zeros(int(0.5 * fs))
    full_melody = np.concatenate([full_melody, silence])
    
    full_melody = np.int16(full_melody * 32767)
    
    return full_melody, fs

def main():
    fs = 44100
    duration = 1.0
    freq = 440
    
    test_tone = tone(freq, duration, waveform='harmonic', fs=fs)
    
    write('test_tone.wav', fs, test_tone)
    
    test_musical = musical_tone(
        f=freq, 
        t=duration, 
        waveform='harmonic',
        db=-15, 
        harmonics_amp=[1.0, 0.5, 0.3, 0.2, 0.1, 0.05]
    )
    
    write('test_musical.wav', fs, test_musical)
    
    melody, fs_melody = generate_melody()

    write('melody.wav', fs_melody, melody)

    plt.figure(figsize=(12, 6))
    plt.stem(test_tone[:200], linefmt='b-', markerfmt='bo', basefmt='r-')
    plt.title('Базовый тон (440 Гц) - первые 200 отсчетов')
    plt.xlabel('Отсчеты')
    plt.ylabel('Амплитуда')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tone_plot.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
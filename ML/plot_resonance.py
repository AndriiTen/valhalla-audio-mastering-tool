import sys
import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

def generate_spectrum(audio_path):
    print(f"Loading {audio_path}... This might take a few seconds.")
    try:
        y, sr = librosa.load(audio_path, sr=44100)
    except Exception as e:
        print(f"Error: Could not load file. {e}")
        sys.exit(1)

    # 1. High-Resolution STFT
    n_fft = 8192
    hop_length = n_fft // 4
    print("Calculating STFT and detecting resonances...")
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    # 2. Get mean spectrum
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mean_spectrum = np.mean(S_db, axis=1)

    # Limit to human hearing (20 - 20000 Hz)
    valid_idx = np.where((freqs >= 20) & (freqs <= 20000))
    freqs = freqs[valid_idx]
    mean_spectrum = mean_spectrum[valid_idx]

    # 3. Detect peaks/resonances
    peaks, _ = find_peaks(mean_spectrum, prominence=3, distance=100)
    
    # 4. Plot
    plt.figure(figsize=(12, 6))
    plt.plot(freqs, mean_spectrum, color='#3498db', linewidth=1.5, label='Mean Average Spectrum')
    plt.plot(freqs[peaks], mean_spectrum[peaks], 'rx', markersize=8, markeredgewidth=2, label='Detected Resonances')
    
    top_peaks = sorted(peaks, key=lambda p: mean_spectrum[p], reverse=True)[:6]
    for p in top_peaks:
        plt.annotate(f"{int(freqs[p])} Hz", 
                     (freqs[p], mean_spectrum[p]), 
                     textcoords="offset points", 
                     xytext=(0,10), 
                     ha='center', fontsize=10, color='red', weight='bold')

    plt.xscale('log')
    plt.title('Audio Spectrum & High-Resolution Resonance Detection (n_fft=8192)\nCase Study 1: "Low Life" - Future ft. The Weeknd', fontsize=14, weight='bold')
    plt.xlabel('Frequency (Hz) [Logarithmic Scale]', fontsize=12, weight='bold')
    plt.ylabel('Magnitude (dB)', fontsize=12, weight='bold')
    
    plt.xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000], 
               ['20', '50', '100', '200', '500', '1k', '2k', '5k', '10k', '20k'])
               
    plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.legend(loc='lower left', fontsize=11)
    
    out_file = 'Figure_Low_Life_Spectrum.png'
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    print(f"Graph saved as {out_file}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 plot_resonance.py <path_to_audio_file>")
        sys.exit(1)
    generate_spectrum(sys.argv[1])

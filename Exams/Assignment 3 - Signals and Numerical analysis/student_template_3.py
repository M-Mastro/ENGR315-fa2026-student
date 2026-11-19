"""
Assignment 3: Musical Note Detection

Run this file with the assignment folder as the working directory. The audio
recordings and the frequency reference table are in ..\\..\\data\\musical-notes.
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy.fft import fft
from os.path import exists
from scipy.io import wavfile
from scipy.signal import find_peaks


# These relative paths are based on the assignment folder.
data_folder = "..\\..\\data\\musical-notes"
reference_path = data_folder + "\\note-frequencies-reference.csv"
if not exists(reference_path):
    # Also allow the program to be launched from the repository root.
    data_folder = "data\\musical-notes"
    reference_path = data_folder + "\\note-frequencies-reference.csv"
plot_file = "Guitar-note-1.wav"


# The reference file has a column-name row and a units row before its data.
reference_file = open(reference_path)
reference_file.readline()
reference_file.readline()

note_names = []
note_frequencies = []
for line in reference_file:
    values = line.strip().split(",")
    note_names.append(values[0])
    note_frequencies.append(float(values[1]))
reference_file.close()
note_frequencies = np.array(note_frequencies)


def analyze_recording(file_path):
    # Read the sample rate and the recorded amplitudes from the WAV file.
    sample_rate, audio_signal = wavfile.read(file_path)

    # Average the stereo channels when needed.
    if len(audio_signal.shape) == 2:
        mono_signal = []
        for sample in audio_signal:
            sample_total = 0
            for channel in sample:
                sample_total = sample_total + channel
            mono_signal.append(sample_total / len(sample))
        audio_signal = np.array(mono_signal)

    # Multiplying by 1.0 converts integer audio samples to decimal values.
    audio_signal = audio_signal * 1.0

    # Removing the average centers the waveform around zero and reduces the
    # zero-frequency component of its spectrum.
    signal_total = 0
    for sample in audio_signal:
        signal_total = signal_total + sample
    signal_average = signal_total / len(audio_signal)
    centered_signal = audio_signal - signal_average

    # Keep the mean-removed waveform as the processed signal for the FFT.
    processed_signal = centered_signal

    # The FFT converts the processed waveform from time samples to frequency
    # components. Keep the positive-frequency half of the spectrum.
    sample_count = len(processed_signal)
    spectrum = np.abs(fft(processed_signal)[:sample_count // 2])
    frequencies = np.arange(len(spectrum)) * sample_rate / sample_count

    # find_peaks locates local maxima in the frequency spectrum.
    peak_indices, _ = find_peaks(spectrum)

    # Ignore small peaks so low-level noise is less likely to be mistaken for a note.
    strongest_amplitude = max(spectrum[1:])
    minimum_frequency = min(note_frequencies)
    maximum_frequency = max(note_frequencies)
    useful_peaks = []
    for peak_index in peak_indices:
        if (
            frequencies[peak_index] >= minimum_frequency
            and frequencies[peak_index] <= maximum_frequency
            and spectrum[peak_index] >= 0.08 * strongest_amplitude
        ):
            useful_peaks.append(peak_index)

    if len(useful_peaks) == 0:
        raise SystemExit("No significant note-frequency peak found in " + file_path)

    # Guitar notes have harmonics above the fundamental. Choosing the lowest
    # significant peak avoids selecting a stronger second or third harmonic.
    fundamental_index = useful_peaks[0]
    detected_frequency = frequencies[fundamental_index]

    # Select the reference note whose frequency is closest to the measured one.
    note_index = np.argmin(np.abs(note_frequencies - detected_frequency))
    detected_note = note_names[note_index]

    return sample_rate, audio_signal, processed_signal, detected_frequency, detected_note


# List the five provided recordings so the program analyzes each one without edits.
audio_files = [
    "Guitar-note-1.wav",
    "Guitar-note-2.wav",
    "Guitar-note-3.wav",
    "Guitar-note-4.wav",
    "Guitar-note-5.wav",
]

results = []
plot_data = None

for file_name in audio_files:
    file_path = data_folder + "\\" + file_name
    analysis = analyze_recording(file_path)
    results.append((file_name, analysis[3], analysis[4]))

    # Keep the full signal and analysis arrays for the requested Guitar-note-1 plots.
    if file_name == plot_file:
        plot_data = analysis

if plot_data is None:
    raise FileNotFoundError("The requested plot recording was not found: " + plot_file)


# Task 1: plot the complete recording against time in seconds.
sample_rate = plot_data[0]
audio_signal = plot_data[1]
processed_signal = plot_data[2]
detected_frequency = plot_data[3]
detected_note = plot_data[4]

time = np.arange(len(audio_signal)) / sample_rate
plt.figure()
plt.plot(time, audio_signal, label="Original audio signal")
plt.title("Complete Audio Signal: " + plot_file)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()


# Task 2: compare five periods of the original waveform with the mean-removed
# waveform used in the FFT.
period = 1 / detected_frequency
samples_to_show = int(5 * period * sample_rate)
start_index = int(0.5 * sample_rate)
end_index = start_index + samples_to_show

if end_index > len(audio_signal):
    end_index = len(audio_signal)
    start_index = max(0, end_index - samples_to_show)

period_time = np.arange(start_index, end_index) / sample_rate
plt.figure()
plt.plot(
    period_time,
    audio_signal[start_index:end_index],
    label="Original audio signal",
)
plt.plot(
    period_time,
    processed_signal[start_index:end_index],
    label="Processed signal (mean removed)",
)
plt.title(
    "Five Periods of " + detected_note + " (" + str(round(detected_frequency, 2)) + " Hz)"
)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()

# Task 3: print the measured frequency and nearest reference note for each file.
print("Detected notes for the musical-note recordings:")
print("File name\t\tFrequency (Hz)\tNote")
for result in results:
    print(result[0] + "\t" + str(round(result[1], 2)) + "\t\t" + result[2])

plt.show()

import librosa
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
# Function to extract MFCC features
# Emotion labels

emotion_labels = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}
# Function to identify emotion from filename

def get_emotion(file_name):

    emotion_code = file_name.split("-")[2]

    emotion = emotion_labels[emotion_code]

    return emotion
def extract_mfcc(file_path):

    audio, sample_rate = librosa.load(file_path)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13
    )

    # Calculate mean
    mfcc_mean = np.mean(mfcc, axis=1)

    # Calculate standard deviation
    mfcc_std = np.std(mfcc, axis=1)

    # Combine both features
    features = np.concatenate((mfcc_mean, mfcc_std))

    return features
# Step 2: Load an audio file

file_path = os.path.join("dataset", "Actor_01", "03-01-01-01-01-01-01.wav")

audio, sample_rate = librosa.load(file_path)

print("Audio loaded successfully!")
print("Sample Rate:", sample_rate)
print("Audio Duration:", len(audio) / sample_rate, "seconds")
# Step 3: Analyse the audio signal

print("Audio Shape:", audio.shape)
print("Maximum Amplitude:", np.max(audio))
print("Minimum Amplitude:", np.min(audio))
# Step 4: Visualise the audio waveform

plt.figure(figsize=(12, 4))

librosa.display.waveshow(audio, sr=sample_rate)

plt.title("Speech Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.show()
# Step 5: Generate Spectrogram

D = librosa.stft(audio)

D_db = librosa.amplitude_to_db(
    np.abs(D),
    ref=np.max
)

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    D_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="hz"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Speech Audio Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")

plt.show()
# Step 6: Extract MFCC Features

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13
)

print("MFCC Shape:", mfcc.shape)

mfcc_mean = np.mean(mfcc, axis=1)

print("MFCC Mean Features:")
print(mfcc_mean)
# Testing MFCC extraction function

features = extract_mfcc(file_path)

print("Extracted Features:", features)
print("Number of Features:", len(features))
# Test emotion identification

test_file = "03-01-01-01-01-01-01.wav"

emotion = get_emotion(test_file)

print("Detected Emotion:", emotion)
# Step 11: Process the complete RAVDESS dataset

data = []

dataset_path = "dataset"

for actor_folder in os.listdir(dataset_path):

    actor_path = os.path.join(dataset_path, actor_folder)

    if os.path.isdir(actor_path):

        for file_name in os.listdir(actor_path):

            if file_name.endswith(".wav"):

                file_path = os.path.join(actor_path, file_name)

                features = extract_mfcc(file_path)

                emotion = get_emotion(file_name)

                # Add Actor ID
                actor_id = actor_folder

                # Combine features, emotion and actor ID
                row = list(features) + [emotion, actor_id]

                data.append(row)


# Create DataFra
columns = [f"MFCC_{i+1}" for i in range(26)] + ["Emotion", "Actor"]

df = pd.DataFrame(data, columns=columns)

print("Dataset Shape:", df.shape)
print("\nTotal MFCC Features:", len(df.columns) - 2)

print("\nFirst 5 Rows:")
print(df.head())

print(df.head())
# Step 12: Save extracted features

df.to_csv("results/ravdess_mfcc_dataset.csv", index=False)

print("Dataset saved successfully!")
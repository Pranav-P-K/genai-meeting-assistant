import requests
import torch
from transformers import pipeline

# Step 1: Download the audio file
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMSkillsNetwork-GPXX04C6EN/Testing%20speech%20to%20text.mp3"
audio_file_path = "downloaded_audio.mp3"

print("Downloading audio file...")
response = requests.get(url)

if response.status_code == 200:
    with open(audio_file_path, "wb") as file:
        file.write(response.content)
    print("File downloaded successfully:", audio_file_path)
else:
    print("Failed to download the file")
    exit(1)

# Step 2: Initialize the Whisper model pipeline
print("Loading Whisper model...")
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",  # You can change to "base", "small", "medium", or "large"
    chunk_length_s=30,
    device=0 if torch.cuda.is_available() else -1  # Use GPU if available
)

# Step 3: Transcribe the audio file
print("Transcribing audio...")
prediction = pipe(audio_file_path, batch_size=8)["text"]

# Step 4: Print the transcription result
print("\nTranscribed Text:\n")
print(prediction)

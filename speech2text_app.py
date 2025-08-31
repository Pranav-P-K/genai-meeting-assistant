import torch
from transformers import pipeline
import gradio as gr

# Function to transcribe audio using the OpenAI Whisper model
def transcript_audio(audio_file):
    # Initialize the speech recognition pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",   # You can switch to "base", "small", etc.
        chunk_length_s=30,
        device=0 if torch.cuda.is_available() else -1  # GPU if available, else CPU
    )
    
    # Transcribe the audio file and return the text
    result = pipe(audio_file, batch_size=8)["text"]
    return result

# Set up Gradio interface
audio_input = gr.Audio(sources="upload", type="filepath")  # Upload audio file
output_text = gr.Textbox(label="Transcribed Text")  # Text output

# Create the Gradio interface
iface = gr.Interface(
    fn=transcript_audio, 
    inputs=audio_input, 
    outputs=output_text, 
    title="🎙️ Audio Transcription App",
    description="Upload an audio file (MP3/WAV) and get the transcription using OpenAI Whisper."
)

# Launch the Gradio app
iface.launch(server_name="0.0.0.0", server_port=7860)

import torch
import gradio as gr
from transformers import pipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# IBM Watsonx imports
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

#######------------- IBM Watsonx LLM Setup -------------####

my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com",
    # "apikey": "your_api_key_here"   # if required, depending on your IBM setup
}

params = {
    GenParams.MAX_NEW_TOKENS: 700,
    GenParams.TEMPERATURE: 0.1,
}

LLAMA2_model = Model(
    model_id="meta-llama/llama-3-2-11b-vision-instruct", 
    credentials=my_credentials,
    params=params,
    project_id="skills-network"
)

llm = WatsonxLLM(LLAMA2_model)

#######------------- Prompt Template -------------####

prompt_template = """
<s><<SYS>>
List the key points with details from the context: 
[INST] The context : {context} [/INST] 
<</SYS>>
"""

pt = PromptTemplate(input_variables=["context"], template=prompt_template)
prompt_chain = LLMChain(llm=llm, prompt=pt)

#######------------- Speech2Text + LLM -------------####

def transcript_audio(audio_file):
    # Initialize Whisper pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",  # can switch to base/small/medium for better accuracy
        chunk_length_s=30,
        device=0 if torch.cuda.is_available() else -1
    )
    
    # Step 1: Transcribe audio → text
    transcript_txt = pipe(audio_file, batch_size=8)["text"]
    
    # Step 2: Extract key points via Watsonx LLaMA3
    result = prompt_chain.run(transcript_txt)
    
    return f"🔊 **Transcript:**\n{transcript_txt}\n\n📝 **Key Points:**\n{result}"

#######------------- Gradio UI -------------####

audio_input = gr.Audio(sources="upload", type="filepath", label="Upload Audio File")
output_text = gr.Textbox(label="Transcript + Key Points")

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="🎙️ Audio → Text → Key Points (Whisper + WatsonxLLM)",
    description="Upload an audio file. Whisper transcribes speech to text, then Watsonx LLaMA extracts key points."
)

iface.launch(server_name="0.0.0.0", server_port=7860)

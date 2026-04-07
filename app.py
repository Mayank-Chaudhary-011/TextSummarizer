# Fast API

from fastapi import FastAPI , Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration , T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates  # U1
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


#Initialize FastAPI App

app = FastAPI(title="Test Summarizer App" , description="Text Summarization Using T5",version="1.0")


#Load our model & tokenizer

model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

#Device

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print("Device -->" , device)
model.to(device)

# Templating 
templates  = Jinja2Templates(directory=("."))

#Input Schema for dialogue --> string

class DialogueInput(BaseModel):
    dialogue : str


def clean_data(text):
    text = re.sub(r"\r\n"," ",text) #lines Replacing
    text = re.sub(r"\s+"," ",text) # Extra Space
    text = re.sub(r"<.*?>"," ",text) # HTML tags <p> <h1>
    text = text.strip().lower()
    return text

def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) ## cleanong

    # Tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length = 512,
        truncation = True,
        return_tensors = "pt"
    ).to(device)

    # Generate The Summary ---> Token Ids
    model.to(device)
    targets = model.generate(
        input_ids = inputs["input_ids"],
        attention_mask = inputs["attention_mask"],
        max_length=150,
        num_beams = 4,
        early_stopping= True
    )
    
    # Token IDs covert to summary --> Decoding

    summary = tokenizer.decode(targets[0] ,skip_special_tokens=True) #EOS , SEP
    return summary
    
#API endpoints

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary":summary}


@app.get("/",response_class=HTMLResponse)
async def home(request:Request):
    return templates.TemplateResponse({"request":request}, "index.html")


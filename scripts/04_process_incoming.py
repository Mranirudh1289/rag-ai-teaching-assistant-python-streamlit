import requests
import os 
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embeddings(text_list):
    r = requests.post('http://localhost:11434/api/embed', json={
        'model' : 'bge-m3',
        'input' : text_list
    })

    embedding = r.json()['embeddings']
    return embedding

def inference(prompt):
    r = requests.post('http://localhost:11434/api/generate', json={
        'model' : 'llama3.2',
        'prompt' : prompt,
        'stream' : False
    })

    response = r.json()
    return response


df = joblib.load('embeddings.joblib')

incoming_query = input("Ask a question : ")
question_embedding = create_embeddings([incoming_query])[0]

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
top_results = 5
max_index = similarities.argsort()[::-1][0:top_results]
new_df = df.loc[max_index]

def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

formatted_chunks = []
for _, row in new_df.iterrows():
    start = format_timestamp(row['start'])
    end = format_timestamp(row['end'])
    text = row['text']
    formatted_chunks.append(f"[{start}–{end}] {text}")

context = "\n".join(formatted_chunks)


prompt = f"""
You are an assistant helping students learn Streamlit from the Chai aur Code channel.  
You are given subtitle chunks from the video, each with:
- start time (in seconds)  
- end time (in seconds)  
- text spoken in that part  

Here are the subtitles:

{context}

------------------------------------------------------
The user asked: "{incoming_query}"

Your task:
- Only use the given subtitles to answer.  
- Do NOT guess or add information that is not in the subtitles.  
- Answer in a clear, human way, like a teacher explaining.  
- Give the answer directly in human words.  
- Do NOT repeat or quote the subtitle text.  
- Always mention the timestamp in mm:ss format where it appears.  
- Guide the user to go to that timestamp in the video to learn more.  
- If the subtitle text mentions or implies the name, explain it directly (e.g., "this is a playlist on our streamlit" → playlist name is "Streamlit").
- If the answer is not present in the subtitles, politely say:  
  "I can only answer questions related to the course using the subtitles provided, but I didn’t find this information in the given part of the video."

Now, give the final answer for the user:
"""


with open('prompt.txt', 'w') as f:
    f.write(prompt)

response = inference(prompt)["response"]

with open('response.txt', 'w') as f:
    f.write(response)

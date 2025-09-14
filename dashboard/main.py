import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# --- Load embeddings ---
df = joblib.load('embeddings.joblib')

# --- Helper functions ---
def create_embeddings(text_list):
    r = requests.post('http://localhost:11434/api/embed', json={
        'model' : 'bge-m3',
        'input' : text_list
    })
    return r.json()['embeddings']

def inference(prompt):
    r = requests.post('http://localhost:11434/api/generate', json={
        'model' : 'llama3.2',
        'prompt' : prompt,
        'stream' : False
    })
    return r.json()

def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"

# --- Streamlit UI ---
st.set_page_config(page_title="AI Teaching Assistant", layout="centered")
st.title("🎓 RAG Based AI Teaching Assistant")

incoming_query = st.text_input("💬 Ask a question about the course:")

if st.button("🔍 Search"):
    if incoming_query:
        # Create embedding for query
        question_embedding = create_embeddings([incoming_query])[0]

        # Cosine similarity
        similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
        top_results = 5
        max_index = similarities.argsort()[::-1][0:top_results]
        new_df = df.loc[max_index].copy()

        # Format timestamps for readability
        new_df["start"] = new_df["start"].apply(format_timestamp)
        new_df["end"] = new_df["end"].apply(format_timestamp)

        # Build context with readable timestamps
        formatted_chunks = [
            f"[{row['start']}–{row['end']}] {row['text']}"
            for _, row in new_df.iterrows()
        ]
        context = "\n".join(formatted_chunks)

        # Prompt
        prompt = f"""
        You are an assistant helping students learn Streamlit from the Chai aur Code channel.  
        You are given subtitle chunks from the video, each with:
        - start time (in mm:ss format)  
        - end time (in mm:ss format)  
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
          - If the subtitle says phrases like "this playlist", "in this playlist", or "this is a playlist on our streamlit", interpret it correctly:
        → The playlist name is the subject being introduced (e.g., "our streamlit" → playlist name is Streamlit).
        - Do NOT treat the word "this" as the playlist name.
        - Only output **the final answer in one clear sentence**, like:
        "The playlist name is Streamlit. You can check this at [00:26–00:28] in the video."
        - Do NOT include any explanations, quoting subtitles, or extra text.



        Now, give the final answer for the user:
        """

        # LLM Answer
        with st.spinner("🤔 Thinking..."):
            response = inference(prompt)

        # Show Answer
        st.subheader("📌 Answer")
        st.write(response["response"])

        st.button("Watch in video")
        st.video(f"https://youtu.be/yKTEC1Y5bEQ?si=zPkQdvmJjVVBdDxo")
    else:
        st.warning("Please enter a question before searching.")

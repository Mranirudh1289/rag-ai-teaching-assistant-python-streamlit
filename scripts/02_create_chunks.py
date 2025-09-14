import whisper
import os
import json

model = whisper.load_model("large-v2")

audios = os.listdir("audios")

for audio in audios:
    if("-" in audio):
        title = audio.split("-")[0]
        channel_name = audio.split("-")[1].split(".")[0]
        print(title, channel_name)

        result = model.transcribe(f"audios/{audio}", language="hi", task="translate", word_timestamps=True)

        chunks = []

        for segment in result["segments"]:
            chunks.append({
                "title":title, "channel_name":channel_name, "start": segment["start"], "end": segment["end"], "text": segment["text"]
            })

        chunks_with_metadata = {"chunks": chunks, "text":result["text"]}

        with open(f'jsons/{audios}.json', 'w') as f:
            json.dump(chunks_with_metadata, f)
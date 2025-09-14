# Converts the video to mp3 :-

import os
import subprocess

files = os.listdir("video")
for file in files:
    if file.startswith("."):
        continue

    file_name = file.split("-")[0]
    channel_name = file.split("-")[1].split(".")[0]
    print(file_name, channel_name)
    subprocess.run(['ffmpeg', '-i', f'video/{file}', f'audios/{file_name}-{channel_name}.mp3'])
#!/bin/bash

mkdir -p output_srt

for file in ~/Downloads/*.m4a; do
    base="${file%.m4a}"
    mp3="$base.mp3"

    # Convert to mono 16kHz mp3
    ffmpeg -y -i "$file" -ar 16000 -ac 1 -c:a libmp3lame -b:a 128k "$mp3"

    # Transcribe using faster-whisper via uvx
    uvx --from git+https://github.com/openai/whisper \
        whisper \
        --model large \
        --output_dir output_srt \
        --output_format srt \
        "$mp3"

    echo "✅ Transcribed: $file → output_srt/${base}.srt"
done

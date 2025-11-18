say -v "Samantha" -o temp.aiff "$1" && ffmpeg -y -i temp.aiff -ac 1 -ar 16000 test-audio.wav && rm temp.aiff

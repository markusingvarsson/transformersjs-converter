import librosa
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
def main():
    model_path = "openai/whisper-tiny"
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    
    audio, sr = librosa.load("test-audio.wav", sr=16000)
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    output = model.generate(**inputs)
    transcription = processor.decode(output[0])
    print(transcription)


if __name__ == "__main__":
    main()

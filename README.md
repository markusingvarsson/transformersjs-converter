# Transformers Whisper Converter

> **Note**: Need to fine-tune Whisper for your language first? Check out [whisper-finetuner](https://github.com/markusingvarsson/transformers-whisper-finetuner)

Convert HuggingFace Whisper models to transformers.js compatible ONNX format with INT8 quantization.

## Requirements

- Python 3.10+
- ~2-5GB disk space (depends on model size)

## Installation

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## Quick Start

Basic conversion:

```bash
convert-model --model openai/whisper-tiny --output ./output
```

Converting using a local path:

```bash
convert-model --model /path/to/local/whisper-model --output ./output
```

Upload to HuggingFace Hub:

```bash
convert-model --model openai/whisper-tiny --push-to-hub username/model-name
```

## CLI Arguments

- `--model MODEL_ID`: HuggingFace model ID or local path (required)
- `--output DIR`: Output directory (default: ./output)
- `--task TASK`: ASR task type (default: automatic-speech-recognition-with-past)
- `--no-quantize`: Skip INT8 quantization (default: quantized)
- `--push-to-hub REPO_ID`: Upload to HuggingFace Hub (e.g., username/model-name)

## Output Structure

```
output/
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── tokenizer.json
└── onnx/
    ├── encoder_model_quantized.onnx
    ├── decoder_model_quantized.onnx
    ├── decoder_model_merged_quantized.onnx
    └── decoder_with_past_model_quantized.onnx
```

Quantized models are ~4x smaller and optimized for browser compatibility.

## Using in Browser

After uploading to HuggingFace Hub, use with transformers.js:

```javascript
import { pipeline } from "@huggingface/transformers";

const transcriber = await pipeline(
  "automatic-speech-recognition",
  "your-username/your-model-name"
);

const result = await transcriber("audio.mp3", { language: "polish" });
console.log(result.text);
```

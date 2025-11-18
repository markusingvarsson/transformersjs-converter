"""Command-line interface for the transformers converter."""

import argparse
from transformers_converter.convert import convert_to_onnx
from transformers_converter.downloader import download_model
from transformers_converter.upload_to_hub import upload_to_hub


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HuggingFace models to ONNX format")
    parser.add_argument(
        "--model",
        type=str,
        default="openai/whisper-base",
        help="Model name or path (default: openai/whisper-base)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./onnx",
        help="Output directory (default: ./onnx)"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="automatic-speech-recognition-with-past",
        help="Task type (default: automatic-speech-recognition-with-past)"
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Disable quantization"
    )
    parser.add_argument(
        "--push-to-hub",
        type=str,
        metavar="REPO_ID",
        help="Push the converted model to HuggingFace Hub (e.g., username/model-name)"
    )

    args = parser.parse_args()

    # Download and convert
    model_path = download_model(args.model)
    convert_to_onnx(
        model_path,
        args.output,
        args.task,
        quantize=not args.no_quantize
    )

    # Upload to hub if requested
    if args.push_to_hub:
        upload_to_hub(args.push_to_hub, args.output)


if __name__ == "__main__":
    main()                  
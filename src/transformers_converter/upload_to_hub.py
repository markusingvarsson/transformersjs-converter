"""Upload converted models to HuggingFace Hub."""

import os
from pathlib import Path
from huggingface_hub import HfApi, create_repo


def upload_to_hub(repo_name: str, output_dir: str) -> None:
    """
    Upload ONNX models to HuggingFace Hub.

    Args:
        repo_name: HuggingFace repository ID (e.g., "username/model-name")
        output_dir: Directory containing the ONNX models to upload
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        # Create repo if it doesn't exist
        print("Creating repository...")
        create_repo(
            repo_id=repo_name,
            repo_type="model",
            exist_ok=True,
            token=token
        )
        print(f"✓ Repository ready. Now uploading files from {output_dir}...")
        api.upload_folder(
            folder_path=output_dir,
            repo_id=repo_name,
            repo_type="model",
            token=token
        )
        print(f"\n✅ Successfully uploaded to: https://huggingface.co/{repo_name}")
    except Exception as e:
        print(f"\n❌ Error uploading to HuggingFace Hub: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you're logged in: huggingface-cli login")
        print("2. Or set HF_TOKEN environment variable: export HF_TOKEN=your_token")
        raise 

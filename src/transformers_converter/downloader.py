from pathlib import Path
from huggingface_hub import snapshot_download


def download_model(model_name_or_path: str, cache_dir: str = './models') -> Path:
    local_path = Path(model_name_or_path)
    if local_path.exists():
        return local_path.resolve()

    try:
        model_path = snapshot_download(repo_id=model_name_or_path, cache_dir=cache_dir)
        return Path(model_path)
    except Exception as e:
        print(f"Download failed: {e}")
        raise
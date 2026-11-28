"""Download the accident-detection vision-language model into models/ (run once).

    python download_model.py                       # default: Qwen3.5-2B INT8 for OpenVINO (~2.6 GB)
    python download_model.py --repo OpenVINO/Qwen3.5-4B-int4-ov

The files come from Intel's official OpenVINO organisation on Hugging Face
(Apache-2.0). After this the app runs fully offline: nothing is sent anywhere
during detection.
"""
import argparse

from huggingface_hub import snapshot_download

from vlm_detector import DEFAULT_VLM_REPO, default_vlm_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=DEFAULT_VLM_REPO, help=f"Hugging Face repo (default {DEFAULT_VLM_REPO})")
    args = ap.parse_args()

    target = default_vlm_dir(args.repo)
    print(f"Downloading {args.repo} -> {target}")
    snapshot_download(args.repo, local_dir=target)
    print("Done. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()

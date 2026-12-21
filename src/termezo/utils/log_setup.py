import logging


def configure_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    # Silence per-request HTTP logging (httpx/urllib3, used by HF hub/datasets).
    for _noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

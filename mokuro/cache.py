import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from loguru import logger


class cache:
    def __init__(self):
        self.root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "manga-ocr"
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def torch_detector_path(self):
        return self.root / "comictextdetector.pt"

    @property
    def comic_text_detector(self):
        path = self.torch_detector_path
        url = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt"

        self._download_if_needed(path, url)
        return path

    @property
    def comic_text_detector_onnx(self):
        path = self.root / "comictextdetector.pt.onnx"
        url = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
        expected = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"

        def verify(file):
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Unexpected detector checksum for {file}")

        if path.is_file():
            verify(path)
            return path

        if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}:
            raise FileNotFoundError(f"{path} is unavailable offline")

        logger.info(f"Downloading {url}")
        with requests.get(url, stream=True, timeout=(5, 60)) as response:
            response.raise_for_status()
            with TemporaryDirectory(dir=self.root) as tmp:
                temp_path = Path(tmp) / path.name
                with temp_path.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                verify(temp_path)
                temp_path.replace(path)
        return path

    def _download_if_needed(self, path, url):
        if not path.is_file():
            logger.info(f"Downloading {url}")
            r = requests.get(url, stream=True, verify=True)
            if r.status_code != 200:
                raise RuntimeError(f"Failed downloading {url}")
            with path.open("wb") as f:
                for chunk in r.iter_content(1024):
                    if chunk:
                        f.write(chunk)
            logger.info(f"Finished downloading {url}")


cache = cache()

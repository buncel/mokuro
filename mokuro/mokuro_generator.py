import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from json import JSONDecodeError

from loguru import logger
from tqdm import tqdm

from mokuro import __version__
from mokuro.fast_ocr import MODEL as FAST_MODEL
from mokuro.manga_page_ocr import MangaPageOcr
from mokuro.utils import dump_json, load_json
from mokuro.volume import Volume


class MokuroGenerator:
    def __init__(
        self, pretrained_model_name_or_path="kha-white/manga-ocr-base", force_cpu=False, disable_ocr=False, **kwargs
    ):
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.force_cpu = force_cpu
        self.disable_ocr = disable_ocr
        self.fast = kwargs.get("fast", False)
        self.kwargs = kwargs
        self.mpocr = None
        self._overlap = False

    def init_models(self):
        if self.mpocr is None:
            self.mpocr = MangaPageOcr(
                self.pretrained_model_name_or_path,
                force_cpu=self.force_cpu,
                disable_ocr=self.disable_ocr,
                **self.kwargs,
            )
            self._overlap = self.fast and self.mpocr.text_detector.device == "cpu" and (os.cpu_count() or 1) >= 4

    def process_volume(self, volume: Volume, ignore_errors=False, no_cache=False):
        volume.path_ocr_cache.mkdir(parents=True, exist_ok=True)

        if not no_cache and volume.mokuro_data is not None:
            for page in volume.mokuro_data["pages"]:
                json_path = (volume.path_ocr_cache / page["img_path"]).with_suffix(".json")
                if json_path.is_file():
                    continue
                json_path.parent.mkdir(parents=True, exist_ok=True)
                page = page.copy()
                page.pop("img_path")
                dump_json(page, json_path)

        # Only one thread may use the recognizer and its scratch buffers.
        # Prepare at most one page ahead and finish writing before export.
        pending = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            for path, recognize in self._page_jobs(volume, ignore_errors, no_cache):
                if self._overlap:
                    if pending is not None:
                        pending.result()
                    pending = pool.submit(self._save_page, path, recognize, ignore_errors)
                else:
                    self._save_page(path, recognize, ignore_errors)
            if pending is not None:
                pending.result()

        self.generate_mokuro_file(volume, ignore_errors=ignore_errors)

    @staticmethod
    def _save_page(path, recognize, ignore_errors):
        try:
            result = recognize()
            path.parent.mkdir(parents=True, exist_ok=True)
            dump_json(result, path)
        except Exception as exc:
            if not ignore_errors:
                raise
            logger.error(f"Could not process {path}: {exc}")

    def _page_jobs(self, volume, ignore_errors, no_cache):
        img_paths = volume.get_img_paths()
        warned_about_model = False

        for img_path_rel in tqdm(img_paths.values(), desc="Processing pages..."):
            try:
                json_path = (volume.path_ocr_cache / img_path_rel).with_suffix(".json")

                if not no_cache:
                    try:
                        cached = load_json(json_path)
                    except (FileNotFoundError, JSONDecodeError, UnicodeDecodeError):
                        pass
                    else:
                        # As with --pretrained_model_name_or_path, preserve
                        # cached pages (including hand edits) unless --no_cache.
                        is_fast_page = cached.get("ocr_model") == FAST_MODEL
                        if not self.disable_ocr and not warned_about_model and is_fast_page != self.fast:
                            logger.warning(
                                "Reusing cached pages from a different OCR model. "
                                "Use --no_cache to replace existing recognition results."
                            )
                            warned_about_model = True
                        continue

                self.init_models()
                img_path = volume.path_in / img_path_rel
                recognize = self.mpocr.prepare_page(img_path) if self._overlap else partial(self.mpocr, img_path)
            except Exception as e:
                if not ignore_errors:
                    raise
                logger.error(f"Could not prepare {img_path_rel}: {e}")
                continue
            yield json_path, recognize

    @staticmethod
    def generate_mokuro_file(volume: Volume, ignore_errors=False):
        json_paths = volume.get_json_paths()
        img_paths = volume.get_img_paths()

        out = {
            "version": __version__,
            "title": volume.title.name,
            "title_uuid": volume.title.uuid,
            "volume": volume.name,
            "volume_uuid": volume.uuid,
            "pages": [],
        }

        for key, json_path_rel in json_paths.items():
            try:
                img_path_rel = img_paths[key]
                page_json = load_json(volume.path_ocr_cache / json_path_rel)
                page_json["img_path"] = str(img_path_rel).replace("\\", "/")
                out["pages"].append(page_json)
            except Exception as e:
                if ignore_errors:
                    logger.error(e)
                else:
                    raise

        dump_json(out, volume.path_mokuro)

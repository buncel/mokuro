import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from functools import partial
from json import JSONDecodeError

from loguru import logger
from tqdm import tqdm

from mokuro import __version__
from mokuro.fast_ocr import MODEL as FAST_MODEL
from mokuro.fast_ocr import region_workers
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
        self.fast = kwargs.get("fast")
        self.kwargs = kwargs
        self.mpocr = None
        self._overlap = False
        self._page_workers = 1

    def init_models(self, *, parallel_pages=False):
        if self.mpocr is None:
            self.mpocr = MangaPageOcr(
                self.pretrained_model_name_or_path,
                force_cpu=self.force_cpu,
                disable_ocr=self.disable_ocr,
                parallel_pages=parallel_pages,
                **self.kwargs,
            )
            self.fast = self.mpocr.fast
            self._overlap = self.fast and self.mpocr.text_detector.device == "cpu" and (os.cpu_count() or 1) >= 4
            if self._overlap and parallel_pages and getattr(self.mpocr.text_detector, "parallel_pages", False):
                self._page_workers = region_workers().pages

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

        # The usual CPU path overlaps one page of detection with recognition.
        # The region detector can run several whole pages concurrently, with
        # one shared crop pool. Bound in-flight pages even on long volumes.
        img_paths = volume.get_img_paths()
        # Keep HTML in image order even when JSON filenames sort differently.
        # This snapshot is local to one run, so later runs see manual edits.
        pages = dict.fromkeys(img_paths.values())
        pending = set()
        with (
            tqdm(total=len(img_paths), desc="Processing pages...") as progress,
            ThreadPoolExecutor(max_workers=region_workers().pages) as pool,
        ):
            for path, recognize in self._page_jobs(volume, pages, progress, ignore_errors, no_cache):
                if self._overlap:
                    if len(pending) >= self._page_workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for task in done:
                            task.result()
                        progress.update(len(done))
                    pending.add(pool.submit(self._save_page, path, recognize, ignore_errors))
                else:
                    self._save_page(path, recognize, ignore_errors)
                    progress.update()
            for task in as_completed(pending):
                task.result()
                progress.update()

        self.generate_mokuro_file(volume, ignore_errors=ignore_errors, img_paths=img_paths, pages=pages)
        return pages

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

    def _page_jobs(self, volume, pages, progress, ignore_errors, no_cache):
        warned_about_model = False
        parallel_pages = (
            self.kwargs.get("region_masks") is not False
            and (os.cpu_count() or 1) >= 8
            and len(pages) >= 4
            and (self.kwargs.get("batch_size") is None or self.kwargs["batch_size"] >= 4)
        )

        root = volume.path_in
        cache = volume.path_ocr_cache
        for img_path_rel in pages:
            try:
                json_path = (cache / img_path_rel).with_suffix(".json")

                if not no_cache:
                    try:
                        cached = load_json(json_path)
                    except (FileNotFoundError, JSONDecodeError, UnicodeDecodeError):
                        pass
                    else:
                        # As with --pretrained_model_name_or_path, preserve
                        # cached pages (including hand edits) unless --no_cache.
                        is_fast_page = cached.get("ocr_model") == FAST_MODEL
                        if (
                            self.fast is not None
                            and not self.disable_ocr
                            and not warned_about_model
                            and is_fast_page != self.fast
                        ):
                            logger.warning(
                                "Reusing cached pages from a different OCR model. "
                                "Use --no_cache to replace existing recognition results."
                            )
                            warned_about_model = True
                        pages[img_path_rel] = cached
                        progress.update()
                        continue

                self.init_models(parallel_pages=parallel_pages)
                img_path = root / img_path_rel
                if self._overlap and self._page_workers == 1:
                    recognize = self.mpocr.prepare_page(img_path)
                else:
                    recognize = partial(self.mpocr, img_path)
            except Exception as e:
                if not ignore_errors:
                    raise
                logger.error(f"Could not prepare {img_path_rel}: {e}")
                progress.update()
                continue
            yield json_path, recognize

    @staticmethod
    def generate_mokuro_file(volume: Volume, ignore_errors=False, *, img_paths=None, pages=None):
        json_paths = volume.get_json_paths()
        if img_paths is None:
            img_paths = volume.get_img_paths()
        if pages is None:
            pages = {}
        cache = volume.path_ocr_cache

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
                page_json = pages.get(img_path_rel)
                if page_json is None:
                    page_json = load_json(cache / json_path_rel)
                    pages[img_path_rel] = page_json
                page_json["img_path"] = str(img_path_rel).replace("\\", "/")
                out["pages"].append(page_json)
            except Exception as e:
                if ignore_errors:
                    logger.error(e)
                else:
                    raise

        dump_json(out, volume.path_mokuro)

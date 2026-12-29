import os
import sys

import fire

from mokuro.run import run


def main():
    # Small decoder steps slow down when many OpenMP workers contend.
    # Limit only the CLI default, before importing PyTorch on the first miss.
    if "MKL_NUM_THREADS" not in os.environ:
        os.environ.setdefault("OMP_NUM_THREADS", str(min(3, os.cpu_count() or 1)))
    # Keep OpenCV from starting its own parallel loops inside page workers.
    if any(arg.partition("=")[0] in ("--region_masks", "--region-masks") for arg in sys.argv[1:]):
        os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    fire.Fire(run)


if __name__ == "__main__":
    main()

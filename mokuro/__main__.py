import os

import fire

from mokuro.run import run


def main():
    # Small decoder steps slow down when many OpenMP workers contend.
    # Limit only the CLI default, before importing PyTorch on the first miss.
    if "MKL_NUM_THREADS" not in os.environ:
        os.environ.setdefault("OMP_NUM_THREADS", str(min(3, os.cpu_count() or 1)))
    fire.Fire(run)


if __name__ == "__main__":
    main()

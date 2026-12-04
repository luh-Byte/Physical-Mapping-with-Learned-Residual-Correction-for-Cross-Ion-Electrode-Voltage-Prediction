"""Compatibility wrapper for endpoint pair dataset construction."""

from .data_download.pair_data import *  # noqa: F401,F403
from .data_download.pair_data import main


if __name__ == "__main__":
    main()

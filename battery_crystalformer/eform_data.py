"""Compatibility wrapper for eform pair and voltage-sanity data construction."""

from .data_download.eform_data import *  # noqa: F401,F403
from .data_download.eform_data import main


if __name__ == "__main__":
    main()

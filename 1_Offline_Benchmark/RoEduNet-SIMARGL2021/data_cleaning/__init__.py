"""RoEduNet-SIMARGL2021 chunked data loading and cleaning package."""

from .clean_simargl import (
    detect_label_column,
    load_and_clean_simargl,
    map_simargl_label,
    split_simargl_data,
)

__all__ = [
    "detect_label_column",
    "load_and_clean_simargl",
    "map_simargl_label",
    "split_simargl_data",
]

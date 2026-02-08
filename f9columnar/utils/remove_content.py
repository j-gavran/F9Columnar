import logging
import re
from pathlib import Path

import uproot


def _remove_content_from_root_file(
    root_file: str,
    pattern: str,
    suffix: str | None,
) -> None:
    output_file = root_file.replace(".root", f"{suffix}.root") if suffix else root_file

    regex = re.compile(pattern)

    with uproot.open(root_file) as f:
        all_keys = f.keys()
        keys_to_keep = [k for k in all_keys if not regex.search(k)]
        keys_to_remove = [k for k in all_keys if regex.search(k)]

        logging.info(f"Removed {len(keys_to_remove)} keys from {root_file} matching pattern '{pattern}'.")

        with uproot.recreate(output_file) as out:
            for key in keys_to_keep:
                obj = f[key]
                if hasattr(obj, "arrays"):
                    data = obj.arrays(library="ak")
                    out[key] = data
                else:
                    out[key] = obj


def remove_content_from_root_files(
    dir_or_file: str,
    pattern: str,
    suffix: str | None = None,
) -> None:
    """Remove content from ROOT files in a directory or a single ROOT file."""
    if dir_or_file.endswith(".root"):
        _remove_content_from_root_file(dir_or_file, pattern, suffix)
        return

    root_files = list(Path(dir_or_file).rglob("*.root"))

    for root_file in root_files:
        _remove_content_from_root_file(str(root_file), pattern, suffix)

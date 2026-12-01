"""Download open-licence handwriting fonts for synthetic training lines.

Uses a sparse, blob-filtered git clone of github.com/google/fonts so only the
selected families are transferred (a few MB). Requires git on PATH.

    python download_fonts.py ../../fonts
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

FAMILIES = [
    "architectsdaughter", "caveat", "comingsoon", "coveredbyyourgrace", "dekko", "delius",
    "gloriahallelujah", "gochihand", "handlee", "homemadeapple", "indieflower", "itim", "justanotherhand",
    "kalam", "mali", "nanumpenscript", "neucha", "nothingyoucoulddo", "patrickhand", "reeniebeanie",
    "rocksalt", "schoolbell", "shadowsintolight", "shadowsintolighttwo", "sriracha", "sueellenfrancisco",
    "waitingforthesunrise", "zeyada", "annieuseyourtelescope", "kristi", "lacquer", "swankyandmoomoo",
]
LICENCE_DIRS = ("ofl", "apache", "ufl")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if shutil.which("git") is None:
        raise SystemExit("git is required. Alternatively copy handwriting .ttf files into the output folder.")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        clone = Path(temp) / "fonts"
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/google/fonts.git", str(clone)], check=True)
        patterns = [f"{licence}/{family}" for licence in LICENCE_DIRS for family in FAMILIES]
        subprocess.run(["git", "-C", str(clone), "sparse-checkout", "set", "--no-cone", *patterns], check=True)
        copied = []
        for path in sorted(clone.glob("*/*/*")):
            if path.suffix.lower() in (".ttf", ".otf") and path.parent.name in FAMILIES:
                shutil.copy2(path, args.output / path.name)
                copied.append(path.name)
            elif path.name in ("OFL.txt", "LICENSE.txt") and path.parent.name in FAMILIES:
                shutil.copy2(path, args.output / f"{path.parent.name}-{path.name}")
    print(f"Copied {len(copied)} font files to {args.output}")
    if not copied:
        raise SystemExit("No fonts were copied; check network access to github.com.")


if __name__ == "__main__":
    main()

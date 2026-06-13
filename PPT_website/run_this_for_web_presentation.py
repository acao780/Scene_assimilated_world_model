#!/usr/bin/env python3
"""Run this file to launch the interactive presentation.

Purpose:
Install the small Vite presentation dependencies if needed and start the
local presentation server. The script keeps running while the server is open.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the interactive web presentation.")
    parser.add_argument("--port", type=int, default=5173)
    parser.add_argument("--skip-install", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if shutil.which("npm") is None:
        raise RuntimeError("npm was not found. Please install Node.js first.")

    print("Purpose: run the interactive final-project presentation.")
    if not args.skip_install:
        print("\n$ npm install")
        subprocess.run(["npm", "install"], cwd=WEB_DIR, check=True)

    print(f"\nOpen this URL after the server starts: http://127.0.0.1:{args.port}/")
    print(f"$ npm run dev -- --host 127.0.0.1 --port {args.port}")
    subprocess.run(
        ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=WEB_DIR,
        check=True,
    )


if __name__ == "__main__":
    main()

"""Allow ``python -m lp_enhance <command>``."""

import sys

from .pipeline import main

if __name__ == "__main__":
    # Windows consoles may default to cp1252; the CLI prints a few Unicode
    # symbols (e.g. Greek letters in parameter summaries).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())

"""``python -m expertflow`` runs the public command line (same as the ``expertflow`` console script)."""
from .public_cli import main

if __name__ == "__main__":
    raise SystemExit(main())

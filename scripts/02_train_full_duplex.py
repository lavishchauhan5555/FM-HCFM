"""Train the full-duplex model with X-Voice and frozen Mimi."""

import sys

from fd_hcfm.cli import train_main

if __name__ == "__main__":
    if "-c" not in sys.argv and "--config" not in sys.argv:
        sys.argv.extend(["-c", "configs/train_full_duplex.yaml"])
    train_main()

"""Entry point for `python -m backend` and the `backend` CLI script."""

import argparse
import asyncio

from backend import __version__
from backend.config import Settings
from backend.server import run_server


def main() -> None:
    """Parse arguments and run the backend server."""
    parser = argparse.ArgumentParser(
        prog="backend",
        description="Pipecat voice backend (WebRTC signaling + STT/LLM/TTS pipeline)",
    )
    parser.add_argument("--version", action="version", version=f"backend {__version__}")
    parser.add_argument(
        "--env-file",
        default=".env",
        help="path to the .env file with configuration (default: .env)",
    )
    args = parser.parse_args()

    settings = Settings.from_env(args.env_file)
    asyncio.run(run_server(settings))


if __name__ == "__main__":
    main()

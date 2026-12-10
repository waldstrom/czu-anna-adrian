"""Start the local study interface: python -m validation_studio --open."""
from __future__ import annotations

import argparse
from pathlib import Path
import threading
import webbrowser


def main():
    parser = argparse.ArgumentParser(description="Red Deer Validation Studio")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--data-dir", type=Path, default=Path(".validation_studio"))
    parser.add_argument("--open", action="store_true", help="Open the interface in your browser")
    args = parser.parse_args()
    import uvicorn
    from .server import create_app
    host = f"[{args.host}]" if args.host == "::1" else args.host
    url = f"http://{host}:{args.port}"
    print(f"\nRed Deer Validation Studio\n{url}\nData and runs: {args.data_dir.resolve()}\nPress Ctrl+C to stop.\n", flush=True)
    if args.open:
        timer = threading.Timer(1.2, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    uvicorn.run(create_app(args.data_dir), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

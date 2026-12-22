"""Launch Deer Studio with python -m deer_studio --open."""
from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import socket
import sys
import threading
from urllib.parse import urlencode
import webbrowser

from . import __version__, workspace_path


def _reserve_socket(host: str, port: int) -> socket.socket:
    """Own the listening address before any application startup can mutate data.

    A Windows reuse-address socket can share an occupied address. Exclusive use
    prevents that; on POSIX, listening immediately closes the bind/listen race.
    Resolve localhost to an explicit IPv4 endpoint so the browser cannot choose
    an unrelated process listening on the IPv6 address of the same hostname.
    """
    address = "127.0.0.1" if host == "localhost" else host
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    listener = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        listener.bind((address, port))
        listener.listen(2048)
        listener.setblocking(False)
        return listener
    except BaseException:
        listener.close()
        raise


def _base_url(listener: socket.socket) -> str:
    address, port = listener.getsockname()[:2]
    host = f"[{address}]" if ":" in address else address
    return f"http://{host}:{port}"


def _announce_when_ready(server, url: str, stop: threading.Event, *, open_browser: bool) -> None:
    """Wait for this particular server, never for another process on its port."""
    while not stop.wait(0.05):
        if not server.started:
            continue
        if stop.is_set() or server.should_exit:
            return
        print(f"\nStudio is ready: {url}\n", flush=True)
        if open_browser:
            try:
                opened = webbrowser.open(url)
                if not opened:
                    print("The browser did not open automatically. Open the ready URL above.", flush=True)
            except Exception as exc:
                print(f"The browser could not open automatically: {exc}\nOpen the ready URL above.", file=sys.stderr, flush=True)
        return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"python -m {__package__}", description="Deer Studio")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--data-dir", type=Path, help="Folder for local recordings and runs (default: .deer_studio)")
    parser.add_argument("--version", action="version", version=f"Deer Studio {__version__}")
    parser.add_argument("--open", action="store_true", help="Open Deer Studio in your browser")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        listener = _reserve_socket(args.host, args.port)
    except OSError as exc:
        occupied = exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048
        reason = "is already in use" if occupied else "could not be opened"
        alternative = 8766 if args.port != 8766 else 8767
        print(f"\nStudio could not start: port {args.port} on {args.host} {reason}.\n"
              f"{exc}\nNo browser was opened and no existing process or run was changed.\n"
              "If an older Studio window is running, close that launcher yourself before restarting, "
              f"or use a different port:\n  python -m deer_studio --open --port {alternative}\n",
              file=sys.stderr, flush=True)
        return 1

    # Imports and create_app intentionally happen after the successful bind.
    # Uvicorn normally enters the lifespan before it attempts to bind; doing
    # that on an occupied port could mark another instance's jobs interrupted.
    with listener:
        import uvicorn
        from .server import create_app

        data_dir = workspace_path(args.data_dir)
        try:
            app = create_app(data_dir)
        except (OSError, RuntimeError) as exc:
            print(f"Deer Studio could not start. {exc}\n"
                  f"Check that the project is fully extracted and the data folder is writable: {data_dir}",
                  file=sys.stderr, flush=True)
            return 1
        build_id = getattr(app.state, "build_id", "unavailable – update the complete Studio folder")
        instance_id = getattr(app.state, "instance_id", "unavailable")
        base_url = _base_url(listener)
        url = base_url + "/?" + urlencode({"studio_instance": instance_id})
        print(f"\nDeer Studio {__version__}\n"
              f"Build: {build_id}\nInstance: {instance_id}\nProcess ID: {os.getpid()}\n"
              f"Code folder: {Path(__file__).resolve().parent.parent}\nData and runs: {data_dir}\n"
              f"Reserved address: {base_url}\nServer status: {base_url}/api/status\n"
              "Waiting for Deer Studio to start. You can try the example right away.\n"
              "Press Ctrl+C in this launcher to stop it.\n", flush=True)
        config = uvicorn.Config(app, host=listener.getsockname()[0], port=listener.getsockname()[1], log_level="info")
        server = uvicorn.Server(config)
        stop = threading.Event()
        waiter = threading.Thread(target=_announce_when_ready, args=(server, url, stop),
                                  kwargs={"open_browser": args.open}, name="studio-browser-readiness", daemon=True)
        waiter.start()
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            waiter.join(timeout=1)
        if not server.started:
            print("Studio stopped before it became ready. No browser was opened. Check the startup error above.",
                  file=sys.stderr, flush=True)
            return 1
        return 0


if __name__ == "__main__":
    raise SystemExit(main())


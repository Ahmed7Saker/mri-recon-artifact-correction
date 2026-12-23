"""Start the viewer:  python -m viewer [--port 8765] [--no-browser] [--cpu]"""
import argparse
import threading
import webbrowser
from http.server import ThreadingHTTPServer

from mrisim.device import allow_cpu
from viewer.engine import device_info
from viewer.server import Handler


def main():
    parser = argparse.ArgumentParser(description="MRI Artifact Studio: the web viewer of this study.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--cpu", action="store_true", help="allow live scans on the CPU (minutes per scan)")
    args = parser.parse_args()
    if args.cpu:
        allow_cpu()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)       # this computer only
    url = f"http://127.0.0.1:{args.port}"
    print(f"Viewer running at {url} on {device_info()['name']}. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Viewer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

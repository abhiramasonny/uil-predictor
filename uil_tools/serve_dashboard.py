import argparse
import os
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .paths import ROOT


class DashboardHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in {"/", ""}:
            self.send_response(302)
            self.send_header("Location", "/web/index.html")
            self.end_headers()
            return
        super().do_GET()


def parse_args():
    parser = argparse.ArgumentParser(description="Serve the UIL predictions dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the dashboard in your default browser",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    os.chdir(ROOT)
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)

    display_host = "localhost" if args.host == "127.0.0.1" else args.host
    url = f"http://{display_host}:{args.port}"

    print(f"Serving dashboard from: {ROOT}")
    print(f"Open: {url}")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

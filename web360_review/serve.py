"""Serve the WEB360 overlap reviewer on loopback using the Python standard library."""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock
from urllib.parse import urlsplit

APP_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT = APP_DIR.parent / "downloads" / "web360-audit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    audit = args.audit_dir.resolve()
    videos_dir = audit / "WEB360" / "videos_512x1024x100"
    try:
        with (audit / "overlap_candidates.csv").open(newline="", encoding="utf-8-sig") as stream:
            pairs = list(csv.DictReader(stream))
        clips = {row[column] for row in pairs for column in ("clip_a", "clip_b")}
    except (OSError, KeyError) as error:
        parser.error(f"Cannot read candidate CSV: {error}")
    missing = sorted(clip for clip in clips if not re.fullmatch(r"[0-9]+", clip)
                     or not (videos_dir / f"{clip}.mp4").is_file())
    if not pairs or missing:
        parser.error(f"Expected candidate rows and matching MP4s. Missing or invalid IDs: {', '.join(missing[:10])}")
    routes = {
        "/": (APP_DIR / "index.html", "text/html; charset=utf-8"),
        "/app.js": (APP_DIR / "app.js", "text/javascript; charset=utf-8"),
    }
    routes.update({
        f"/video/{clip}": (videos_dir / f"{clip}.mp4", "video/mp4") for clip in clips
    })
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("FFmpeg is required to make browser-playable previews.")
    preview_dir = audit / "review-previews"
    preview_dir.mkdir(exist_ok=True)
    locks = {clip: Lock() for clip in clips}

    def preview(source):
        target = preview_dir / source.name
        with locks[source.stem]:
            if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
                return target
            temporary = target.with_suffix(".partial.mp4")
            subprocess.run([
                ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(source),
                "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-threads", "2", str(temporary),
            ], check=True, timeout=60)
            temporary.replace(target)
        return target

    payload = json.dumps(pairs).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.serve(False)

        def do_GET(self):
            self.serve(True)

        def serve(self, send_body):
            path = urlsplit(self.path).path
            if path == "/pairs":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if send_body:
                    self.wfile.write(payload)
                return
            if path not in routes:
                self.send_error(404)
                return
            file_path, content_type = routes[path]
            if content_type == "video/mp4":
                try:
                    file_path = preview(file_path)
                except (OSError, subprocess.SubprocessError) as error:
                    self.log_error("Preview conversion failed: %s", error)
                    self.send_error(500, "Could not convert video preview")
                    return
            with file_path.open("rb") as stream:
                size = file_path.stat().st_size
                start, end, status = 0, size - 1, 200
                byte_range = self.headers.get("Range")
                if byte_range and content_type == "video/mp4":
                    match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
                    if match:
                        first, last = match.groups()
                        if first:
                            start = int(first)
                            end = min(int(last), end) if last else end
                        elif last:
                            start = max(0, size - int(last))
                        else:
                            start = size
                    if not match or not 0 <= start <= end < size:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(end - start + 1))
                if content_type == "video/mp4":
                    self.send_header("Accept-Ranges", "bytes")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if send_body:
                    stream.seek(start)
                    remaining = end - start + 1
                    try:
                        while remaining:
                            chunk = stream.read(min(remaining, 256 * 1024))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"WEB360 reviewer: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

"""A minimal mock MES TCP server for local end-to-end demos.

Listens for newline-delimited JSON inspection payloads, prints a summary line
per cell, and replies with a small ACK. Run it in one terminal and point the
pipeline at it with ``--mes``::

    python tools/mock_mes_server.py
    python -m src.main --generate 8 --mes
"""

from __future__ import annotations

import argparse
import json
import socketserver


class MESHandler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                print(
                    f"[MES] cell={payload.get('cell_id'):<20} "
                    f"severity={payload.get('severity'):<8} "
                    f"result={payload.get('result'):<4} "
                    f"defects={payload.get('defect_count')}",
                    flush=True,
                )
                ack = {"status": "ACK", "cell_id": payload.get("cell_id")}
            except json.JSONDecodeError:
                print("[MES] received malformed payload")
                ack = {"status": "NACK"}
            self.wfile.write((json.dumps(ack) + "\n").encode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="Mock MES TCP server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args()

    with socketserver.ThreadingTCPServer((args.host, args.port), MESHandler) as srv:
        srv.allow_reuse_address = True
        print(f"Mock MES server listening on {args.host}:{args.port} (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")


if __name__ == "__main__":
    main()

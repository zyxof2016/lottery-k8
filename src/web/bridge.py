"""Private stdin/stdout compatibility worker, launched only by the Rust server.

No listener is opened. Rust authenticates, checks CSRF/origin and rate-limits
every request before forwarding it; Python only runs the computation.
"""
import asyncio
import base64
import json
import sys
import threading
from pathlib import Path


async def request(payload):
    from src.web.app import app
    body = base64.b64decode(payload["body"])
    headers = [(k.encode(), v.encode()) for k, v in payload["headers"]]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": payload["method"], "scheme": "http", "path": payload["path"],
             "raw_path": payload["path"].encode(), "query_string": payload["query"].encode(),
             "headers": headers, "client": (payload["client"], 0), "server": ("localhost", 8000),
             "root_path": ""}
    sent = False
    response = {"status": 500, "headers": []}
    chunks = []
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Future()
    async def send(message):
        if message["type"] == "http.response.start":
            response.update(status=message["status"], headers=[(k.decode(), v.decode()) for k, v in message["headers"]])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
    await app(scope, receive, send)
    response["body"] = base64.b64encode(b"".join(chunks)).decode()
    return response


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "jobs":
        from src.research.jobs import worker
        worker(Path("data/research_runs"), threading.Event(), exit_when_idle=True)
    else:
        # Existing business code may print progress; reserve stdout for the protocol.
        from contextlib import redirect_stdout
        def respond(payload):
            with redirect_stdout(sys.stderr):
                response = asyncio.run(request(payload))
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        if '--serve' in sys.argv:
            import select
            # Bounded reuse avoids repeated scientific-library imports during a
            # user interaction. The process releases all memory after 15s idle.
            while select.select([sys.stdin], [], [], 15)[0]:
                line = sys.stdin.readline()
                if not line:
                    break
                respond(json.loads(line))
        else:
            respond(json.load(sys.stdin))


if __name__ == "__main__":
    main()

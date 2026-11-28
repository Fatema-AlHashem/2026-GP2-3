"""Check the live WSGI worker through its private bind address without requesting a camera."""
import http.client
import os
import socket
import time
from urllib.parse import urlsplit


def bind_address():
    bind = os.environ.get("EYECEPT_BIND", "unix:" + os.environ.get("EYECEPT_WSGI_SOCKET", "/run/eyecept/http.sock"))
    if bind.startswith("unix:"):
        return "unix", bind[5:]
    host, _, port = bind.rpartition(":")
    return "tcp", (host.strip("[]") or "127.0.0.1", int(port))


class LocalConnection(http.client.HTTPConnection):
    def connect(self):
        kind, address = bind_address()
        if kind == "unix":
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.settimeout(3)
            self.sock.connect(address)
        else:
            self.sock = socket.create_connection(address, timeout=3)


def main():
    host = urlsplit(os.environ["EYECEPT_PUBLIC_ORIGIN"]).netloc
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        conn = LocalConnection(host, timeout=3)
        try:
            conn.request("GET", "/login?role=Security%20Operator", headers={"Host": host, "X-Forwarded-Proto": "https"})
            response = conn.getresponse()
            if response.status == 200 and b"csrf_token" in response.read() and response.getheader("Strict-Transport-Security"):
                print("Production login and CSRF form ready.")
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(1)
    raise SystemExit("WSGI readiness timed out")


if __name__ == "__main__":
    main()

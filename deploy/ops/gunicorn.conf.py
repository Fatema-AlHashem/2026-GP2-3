# A process owns both camera workers and the shared Managed Re-ID gallery.
import os

# Default: a private Unix socket behind the TLS reverse proxy (ops/nginx.conf.example).
# EYECEPT_BIND=127.0.0.1:8000 suits a host whose own TLS proxy or SSH/WireGuard tunnel connects locally.
# Never expose the bind address without TLS in front of it; the production profile requires HTTPS.
bind = os.environ.get("EYECEPT_BIND", "unix:/run/eyecept/http.sock")
workers = 1
worker_class = "gthread"
threads = 16
timeout = 120
graceful_timeout = 30
umask = 0o007
secure_scheme_headers = {"X-FORWARDED-PROTO": "https"}
# Only the local reverse proxy may assert the original scheme.
forwarded_allow_ips = os.environ.get("EYECEPT_FORWARDED_ALLOW_IPS", "127.0.0.1")
accesslog = None
errorlog = "-"

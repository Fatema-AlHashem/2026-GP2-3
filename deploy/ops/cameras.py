"""List, approve or remove camera stream URLs on the server (EYECEPT_ALLOWED_CAMERA_URLS) without hand-editing.

Only private LAN or Tailscale (100.64.0.0/10) addresses with a numeric IP are accepted, as in ops/configure.py.
After a change, restart the service:  sudo systemctl restart eyecept   (or restart ops/start.sh)

  sudo EYECEPT_HOME=/srv/eyecept /srv/eyecept/venv/bin/python /srv/eyecept/ops/cameras.py list
  sudo ... cameras.py add http://100.101.102.103:8080/video
  sudo ... cameras.py remove http://100.101.102.103:8080/video
"""
import argparse
import ipaddress
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
KEY = "EYECEPT_ALLOWED_CAMERA_URLS"


def main():
    home = Path(os.environ.get("EYECEPT_HOME", "/srv/eyecept"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("list", "add", "remove"))
    p.add_argument("url", nargs="?")
    p.add_argument("--env-file", type=Path, default=home / "config" / "eyecept.env")
    a = p.parse_args()
    lines = a.env_file.read_text(encoding="utf-8").splitlines()
    index = next((i for i, line in enumerate(lines) if line.startswith(KEY + "=")), None)
    current = [u for u in (lines[index].split("=", 1)[1].split(",") if index is not None else []) if u]
    if a.action == "list":
        print("\n".join(current) or "(no approved cameras)")
        return
    if not a.url:
        p.error("give the camera URL")
    url = a.url.strip()
    if a.action == "add":
        if any(c.isspace() or c in "\\'\"$`;,\x00" for c in url):
            p.error("unsupported character in the URL")
        spec = urlsplit(url)
        from live_camera import private_camera_address, live_source
        try:
            ok = bool(spec.hostname) and private_camera_address(ipaddress.ip_address(spec.hostname))
        except ValueError:
            ok = False
        if not ok:
            p.error("use the camera's numeric private LAN or Tailscale (100.x) address")
        os.environ.update(EYECEPT_ENV="production", **{KEY: url})
        if live_source(url, "ip") != url:
            p.error("give the complete stream URL, for example http://100.101.102.103:8080/video")
        if url not in current:
            current.append(url)
    else:
        if url not in current:
            p.error("that URL is not approved")
        current.remove(url)
    entry = KEY + "=" + ",".join(current)
    if index is None:
        lines.append(entry)
    else:
        lines[index] = entry
    tmp = a.env_file.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    os.replace(tmp, a.env_file)
    print("approved cameras now:\n" + ("\n".join(current) or "(none)"))
    print("restart Eyecept to apply:  sudo systemctl restart eyecept")


if __name__ == "__main__":
    main()

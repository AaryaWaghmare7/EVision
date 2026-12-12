"""Small single-process access/resource boundary; not a multi-user auth service."""

from collections import deque
import os
import ipaddress
import re
import secrets
import time
from urllib.parse import urlsplit

from fastapi.responses import JSONResponse


def _configured_hosts(value: str) -> set[str]:
    """Accept exact DNS/IP hosts only; schemes, ports and wildcard hosts fail closed."""
    entries = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not entries:
        raise ValueError("EVISION_ALLOWED_HOSTS must contain exact hostnames")
    for host in entries:
        if host.startswith("[") and host.endswith("]"):
            try:
                ipaddress.IPv6Address(host[1:-1])
            except ValueError:
                raise ValueError("EVISION_ALLOWED_HOSTS contains an invalid IPv6 host") from None
        elif not (len(host) <= 253 and all(
            len(label) <= 63 and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
            for label in host.split("."))):
            raise ValueError("EVISION_ALLOWED_HOSTS accepts exact DNS/IP hostnames only; no schemes, ports, paths or wildcards")
    return set(entries)


class AccessPolicy:
    def __init__(self):
        mode = os.getenv("EVISION_MODE", "local")
        if mode not in ("local", "production"):
            raise ValueError("EVISION_MODE must be local or production")
        self.production = mode == "production"
        self.token = os.getenv("EVISION_API_TOKEN", "")
        if self.token and (not 32 <= len(self.token) <= 256 or not self.token.isascii() or any(c.isspace() or ord(c) < 33 for c in self.token)):
            raise ValueError("EVISION_API_TOKEN must contain 32–256 non-whitespace printable ASCII characters")
        self.hosts = _configured_hosts(os.getenv("EVISION_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1],testserver"))
        if self.production and not os.getenv("EVISION_ALLOWED_HOSTS"):
            raise ValueError("Production requires explicit EVISION_ALLOWED_HOSTS; secrets are never printed")
        if self.production and not self.token:
            # Public production mode: relies on Origin/Host checks instead of Bearer token.
            pass
        self.window_seconds = 60
        self.manual_limit = 60
        self.upload_limit = 20
        self.requests = {}
        self.active_uploads = 0

    def check(self, scope):
        headers = dict(scope["headers"])
        host = headers.get(b"host", b"").decode("latin1").lower()
        try:
            parsed = urlsplit("//" + host)
            hostname = parsed.hostname
            parsed.port  # Validate that any supplied port is numeric and in range.
        except ValueError:
            return 400, "Host header is malformed"
        if (not hostname or parsed.path or parsed.username or parsed.password
                or parsed.netloc.endswith(":")):
            return 400, "Host header is malformed"
        normalized = f"[{hostname}]" if ":" in hostname else hostname
        if normalized not in self.hosts:
            return 400, "Host is not allowed"
        if scope["method"] != "POST":
            return None
        origin = headers.get(b"origin")
        expected = f'{scope.get("scheme", "http")}://{host}'.encode()
        if origin and origin != expected:
            return 403, "Cross-origin requests are not allowed"
        if self.token:
            provided = headers.get(b"authorization", b"")
            if not secrets.compare_digest(provided, ("Bearer " + self.token).encode()):
                return 401, "A valid API bearer token is required"
        path = scope["path"]
        if path not in ("/predict-fault", "/analyze-csv", "/analyze-dataset"):
            return None
        content_type = headers.get(b"content-type", b"").split(b";")[0].strip().lower()
        wanted = b"application/json" if path == "/predict-fault" else b"multipart/form-data"
        # Let missing form/JSON bodies use the existing useful 422 response.
        if content_type and content_type != wanted:
            return 415, "Use JSON for manual prediction or multipart/form-data for uploads"
        now = time.monotonic()
        self.requests = {key: queue for key, queue in self.requests.items() if queue and now-queue[-1] < self.window_seconds}
        key = (scope.get("client", ("unknown",))[0], "manual" if path == "/predict-fault" else "upload")
        if key not in self.requests and len(self.requests) >= 1024:
            return 429, "Request capacity reached; retry later"
        queue = self.requests.setdefault(key, deque())
        while queue and now-queue[0] >= self.window_seconds:
            queue.popleft()
        limit = self.manual_limit if key[1] == "manual" else self.upload_limit
        if len(queue) >= limit:
            return 429, "Rate limit reached; retry after one minute"
        queue.append(now)
        return None

    @staticmethod
    def rejection(status, detail):
        return JSONResponse({"detail": detail}, status_code=status,
                            headers={"Retry-After": "60"} if status == 429 else {})

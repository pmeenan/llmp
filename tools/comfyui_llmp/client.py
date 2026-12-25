# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Small synchronous llmp HTTP transport shared with llmp-wyoming."""

import http.client
import json
import math
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit


class NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never forward credentials or prompt data to a redirect target.
    def redirect_request(self, *args):
        return None


class ConnectTimeout:
    def connect(self):
        read_timeout = self.timeout
        self.timeout = 10 if read_timeout is None else min(10, read_timeout)
        super().connect()
        self.sock.settimeout(read_timeout)
        self.timeout = read_timeout


class HTTPConnection(ConnectTimeout, http.client.HTTPConnection):
    pass


class HTTPSConnection(ConnectTimeout, http.client.HTTPSConnection):
    pass


class DirectHTTP(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(HTTPConnection, req)


class DirectHTTPS(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(HTTPSConnection, req)


MAX_JSON = 64 * 1024 * 1024


class Client:
    def __init__(self, timeout=None):
        self.base = os.getenv("LLMP_BASE_URL", "http://127.0.0.1:8114/v1").rstrip("/")
        url = urlsplit(self.base)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or "?" in self.base or "#" in self.base):
            raise ValueError("Expected HTTP(S) LLMP_BASE_URL without credentials, query or fragment")
        key = os.getenv("LLMP_API_KEY", "")
        if not key.isascii() or not key.isprintable():
            raise ValueError("Invalid LLMP_API_KEY")
        self.key = key.strip()
        if timeout is None and os.getenv("LLMP_TIMEOUT"):
            try:
                timeout = float(os.environ["LLMP_TIMEOUT"])
            except ValueError:
                raise ValueError("Invalid LLMP_TIMEOUT") from None
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Expected positive LLMP_TIMEOUT in seconds")
        self.timeout = timeout
        self.http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect, DirectHTTP, DirectHTTPS)

    def request(self, route, body=None, *, pcm_limit=None):
        headers = {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        try:
            req = urllib.request.Request(self.base + route, data, headers)
            try:
                response = self.http.open(req, timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                # Never echo reason phrases or error bodies from the server.
                exc.close()
                raise RuntimeError(f"HTTP {exc.code}") from None
            with response:
                limit = MAX_JSON if pcm_limit is None else pcm_limit
                if pcm_limit is not None and response.headers.get_content_type() != "audio/pcm":
                    raise RuntimeError("Expected audio/pcm response")
                length = response.headers.get("Content-Length")
                if length is not None and not 0 <= int(length) <= limit:
                    raise RuntimeError("Invalid response size")
                raw = response.read(limit + 1)
                if len(raw) > limit or (length is not None and len(raw) != int(length)):
                    raise RuntimeError("Incomplete or oversized response")
                if pcm_limit is None:
                    return json.loads(raw)
                if not raw or len(raw) % 2:
                    raise RuntimeError("Invalid PCM response")
                return raw
        except (OSError, ValueError, OverflowError, http.client.HTTPException):
            raise RuntimeError("HTTP request failed") from None

    def models(self):
        return self.request("/models")["data"]

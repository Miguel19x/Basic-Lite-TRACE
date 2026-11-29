# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Cliente web seguro opt-in para TIR con validación anti-SSRF y limpieza determinista de HTML."""

from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any

from trace.tir.sandbox import SandboxViolationError

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_MAX_FETCH_BYTES = 256 * 1024
_DEFAULT_TIMEOUT_SEC = 5.0
_DEFAULT_USER_AGENT = "Basic-Lite-TRACE/1.0 (+local-tir)"
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "td",
        "th",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "header",
        "footer",
        "blockquote",
        "pre",
    }
)
_SKIP_TAGS = frozenset({"script", "style", "noscript"})


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if not ip_obj.is_global:
        return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_url(
    url: str,
    *,
    resolve_fn: Callable[..., list[Any]] = socket.getaddrinfo,
) -> str:
    """Valida que la URL use http/https y no apunte a direcciones locales o privadas (anti-SSRF)."""
    cleaned = (url or "").strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise SandboxViolationError("URL vacía o con caracteres de control prohibidos")

    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SandboxViolationError(f"Esquema de URL no permitido: {scheme!r}")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SandboxViolationError("URL sin hostname válido")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise SandboxViolationError(f"Hostname local o interno prohibido: {host!r}")

    try:
        literal_ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise SandboxViolationError(f"Dirección IP no pública prohibida: {host!r}")
        return cleaned

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = resolve_fn(host, port)
    except OSError as exc:
        raise SandboxViolationError(f"No se pudo resolver el host {host!r}: {exc}") from exc

    if not addr_infos:
        raise SandboxViolationError(f"Resolución DNS vacía para {host!r}")

    for entry in addr_infos:
        sockaddr = entry[4]
        ip_raw = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(ip_raw)
        except ValueError as exc:
            raise SandboxViolationError(f"IP resuelta inválida para {host!r}: {ip_raw!r}") from exc
        if not _is_public_ip(resolved_ip):
            raise SandboxViolationError(f"Host {host!r} resuelve a IP no pública: {ip_raw}")

    return cleaned


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._chunks)).strip()


def strip_html_to_text(raw_html: str, max_chars: int = 1500) -> str:
    """Elimina etiquetas script/style y HTML, colapsa espacios y trunca deterministamente."""
    parser = _HTMLTextExtractor()
    parser.feed(raw_html or "")
    parser.close()
    text = parser.get_text()
    if max_chars >= 0:
        return text[:max_chars]
    return text


class _DDGLiteParser(HTMLParser):
    """Parser ligero stdlib para resultados de DuckDuckGo Lite HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_url = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_title = []
            self._cur_url = attr_map.get("href") or ""
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
            self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
            if self.results:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, resolve_fn: Callable[..., list[Any]]) -> None:
        super().__init__()
        self._resolve_fn = resolve_fn

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_url(newurl, resolve_fn=self._resolve_fn)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class WebToolClient:
    """Cliente web compacto con inyección de dependencias para tests deterministas sin red."""

    def __init__(
        self,
        search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
        fetch_fn: Callable[[str], str] | None = None,
        resolve_fn: Callable[..., list[Any]] | None = None,
    ) -> None:
        self._search_fn = search_fn
        self._fetch_fn = fetch_fn
        self._resolve_fn = resolve_fn or socket.getaddrinfo

    def _default_fetch(self, url: str) -> str:
        opener = urllib.request.build_opener(_SafeRedirectHandler(self._resolve_fn))
        req = urllib.request.Request(url, headers={"User-Agent": _DEFAULT_USER_AGENT})
        with opener.open(req, timeout=_DEFAULT_TIMEOUT_SEC) as resp:
            raw_bytes = resp.read(_MAX_FETCH_BYTES)
        return raw_bytes.decode("utf-8", errors="replace")

    def _default_search(self, query: str, top_k: int) -> list[dict[str, str]]:
        encoded_q = urllib.parse.urlencode({"q": query})
        url = f"https://lite.duckduckgo.com/lite/?{encoded_q}"
        validate_public_url(url, resolve_fn=self._resolve_fn)
        html = self._default_fetch(url)
        parser = _DDGLiteParser()
        parser.feed(html)
        parser.close()
        return parser.results[:top_k]

    def web_search(self, query: str, top_k: int = 3) -> list[dict[str, str]]:
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("La consulta web no puede estar vacía")
        k = max(1, min(int(top_k), 10))
        raw_hits = self._search_fn(cleaned_query, k) if self._search_fn is not None else self._default_search(cleaned_query, k)
        normalized: list[dict[str, str]] = []
        for item in raw_hits[:k]:
            normalized.append({
                "title": str(item.get("title", ""))[:200],
                "url": str(item.get("url", "")),
                "snippet": str(item.get("snippet", ""))[:300],
            })
        return normalized

    def web_fetch(self, url: str, max_chars: int = 1500) -> dict[str, str]:
        validated_url = validate_public_url(url, resolve_fn=self._resolve_fn)
        raw_html = self._fetch_fn(validated_url) if self._fetch_fn is not None else self._default_fetch(validated_url)
        clean_text = strip_html_to_text(raw_html, max_chars=max_chars)
        return {"url": validated_url, "text": clean_text}

"""Read single files out of a large zip on the web without downloading all of it."""
from __future__ import annotations

import io
import threading
import time
import zipfile
import zlib

import httpx


class RemoteZip:
    """Zip archive behind a URL that supports range requests. Safe to share between threads."""

    def __init__(self, url: str, client: httpx.Client, index_bytes: int = 12_000_000):
        self.url, self.client = url, client
        self._lock = threading.Lock()
        self._direct = url
        self.size = self._resolve()
        start = max(0, self.size - index_bytes)
        tail = _Tail(self._read(start, self.size), start, self.size)
        self.entries = {i.filename: i for i in zipfile.ZipFile(tail).infolist()}

    def _resolve(self) -> int:
        """Follow the redirect once and reuse the storage link, which expires after a while."""
        response = self.client.get(self.url, headers={"Range": "bytes=0-0"})
        response.raise_for_status()
        self._direct = str(response.url)
        return int(response.headers["content-range"].split("/")[1])

    def _read(self, start: int, end: int) -> bytes:
        """Bytes `start` up to but not including `end`."""
        for attempt in range(5):
            link = self._direct
            try:
                response = self.client.get(link, headers={"Range": f"bytes={start}-{end - 1}"})
                if response.status_code == 206 and len(response.content) == end - start:
                    return response.content
                problem = f"status {response.status_code}"
            except httpx.TransportError as error:
                problem = repr(error)
            time.sleep(2**attempt)
            with self._lock:
                if self._direct == link:
                    try:
                        self._resolve()
                    except httpx.HTTPError as error:
                        problem = repr(error)
        raise RuntimeError(f"could not read from {self.url}: {problem}")

    def read(self, name: str) -> bytes:
        entry = self.entries[name]
        # The local header repeats the name and may carry a longer extra field than the index.
        end = min(self.size, entry.header_offset + 30 + len(name.encode()) + 1024 + entry.compress_size)
        blob = self._read(entry.header_offset, end)
        start = 30 + int.from_bytes(blob[26:28], "little") + int.from_bytes(blob[28:30], "little")
        body = blob[start : start + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            body = zlib.decompress(body, -15)
        elif entry.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"unsupported compression in {name}")
        if zlib.crc32(body) != entry.CRC:
            raise ValueError(f"checksum mismatch in {name}")
        return body


class _Tail(io.RawIOBase):
    """Presents the end of a file as if the whole file were there."""

    def __init__(self, data: bytes, start: int, size: int):
        self._data, self._start, self._size, self._pos = data, start, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = [0, self._pos, self._size][whence] + offset
        return self._pos

    def readinto(self, buffer) -> int:
        i = self._pos - self._start
        if i < 0:
            raise ValueError("the zip index is larger than index_bytes")
        chunk = self._data[i : i + len(buffer)]
        buffer[: len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)

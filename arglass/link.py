"""Wire format between the glasses and the computer: one JSON header plus named binary blobs.

    [4 bytes header length][header JSON][blob][blob]...

The header carries the metadata and the size of each blob. The same framing works over TCP on
one machine (the simulator), over USB networking, or over Wi-Fi later.
"""
import json
import struct


def send(sock, meta, blobs=None):
    blobs = blobs or {}
    header = json.dumps({"meta": meta, "blobs": {k: len(v) for k, v in blobs.items()}}).encode()
    payload = struct.pack("<I", len(header)) + header + b"".join(blobs.values())
    sock.sendall(payload)
    return len(payload)


def _read(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("link closed")
        buf += chunk
    return bytes(buf)


def recv(sock):
    """-> (meta, blobs, bytes received)"""
    (size,) = struct.unpack("<I", _read(sock, 4))
    header = json.loads(_read(sock, size))
    blobs = {name: _read(sock, n) for name, n in header["blobs"].items()}
    return header["meta"], blobs, 4 + size + sum(header["blobs"].values())

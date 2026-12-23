"""Streamed scan of the top-level fields of an ONNX file.

An ONNX file is a serialized ``ModelProto``. Protocol Buffers merges two
serialized messages written one after the other, so appending one
``metadata_props`` entry (field 14) to an exported file is a valid model
that carries the extra entry. The scan below walks the top-level fields
without parsing the graph, hashes every byte except the entries that hold
the decision manifest, and returns those entries. The digest of a file with
an embedded manifest is therefore the digest of the file as it was exported.

Nothing here builds Python objects from the graph: the scan reads tags and
lengths and skips the payloads, so its cost is one pass over the file.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

_CHUNK_SIZE: int = 1 << 20
_MAX_VARINT_BYTES: int = 10
_METADATA_PROPS_FIELD: int = 14
_ENTRY_KEY_FIELD: int = 1
_ENTRY_VALUE_FIELD: int = 2
_MAX_ENTRY_BYTES: int = 4 << 20
_WIRE_VARINT: int = 0
_WIRE_FIXED64: int = 1
_WIRE_LENGTH: int = 2
_WIRE_FIXED32: int = 5


class ProtobufFormatError(ValueError):
    """The bytes are not a well-formed top-level protobuf message."""


@dataclass
class ScanResult:
    """What a scan of an ONNX file found.

    Attributes:
        sha256 (str): Hex digest of the file without the matching entries.
        values (list[str]): Values of the entries whose key matched.
        spans (list[tuple[int, int]]): Start and end offsets of those
            entries in the file.
    """

    sha256: str
    values: list[str] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


def _read_varint(stream: BinaryIO) -> tuple[int, bytes] | None:
    """Read one base-128 varint.

    Args:
        stream (BinaryIO): Positioned at the varint.

    Returns:
        tuple[int, bytes] | None: The value and its raw bytes, or ``None`` at
        a clean end of file.

    Raises:
        ProtobufFormatError: When the varint is truncated or too long.
    """
    raw = bytearray()
    value = 0
    while True:
        byte = stream.read(1)
        if not byte:
            if raw:
                raise ProtobufFormatError("truncated varint")
            return None
        raw += byte
        value |= (byte[0] & 0x7F) << (7 * (len(raw) - 1))
        if not byte[0] & 0x80:
            return value, bytes(raw)
        if len(raw) >= _MAX_VARINT_BYTES:
            raise ProtobufFormatError("varint longer than ten bytes")


def _require_varint(stream: BinaryIO) -> tuple[int, bytes]:
    """Read a varint that must be there.

    Args:
        stream (BinaryIO): Positioned at the varint.

    Returns:
        tuple[int, bytes]: The value and its raw bytes.

    Raises:
        ProtobufFormatError: At end of file or on a malformed varint.
    """
    result = _read_varint(stream)
    if result is None:
        raise ProtobufFormatError("truncated field")
    return result


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    """Read exactly ``size`` bytes.

    Args:
        stream (BinaryIO): The file.
        size (int): How many bytes.

    Returns:
        bytes: The bytes.

    Raises:
        ProtobufFormatError: When the file ends first.
    """
    data = stream.read(size)
    if len(data) != size:
        raise ProtobufFormatError("truncated field")
    return data


def _decode_varint(payload: bytes, position: int) -> tuple[int, int] | None:
    """Decode one varint from a buffer.

    Args:
        payload (bytes): The buffer.
        position (int): Where the varint starts.

    Returns:
        tuple[int, int] | None: The value and the position after it, or
        ``None`` when the buffer ends first or the varint is too long.
    """
    value = 0
    for count in range(_MAX_VARINT_BYTES):
        if position >= len(payload):
            return None
        byte = payload[position]
        position += 1
        value |= (byte & 0x7F) << (7 * count)
        if not byte & 0x80:
            return value, position
    return None


def _entry_key_value(payload: bytes) -> tuple[str, str] | None:
    """Decode a ``StringStringEntryProto``.

    Args:
        payload (bytes): The entry bytes.

    Returns:
        tuple[str, str] | None: Key and value, or ``None`` when the bytes
        are not a string entry.
    """
    fields: dict[int, bytes] = {}
    position = 0
    while position < len(payload):
        tag = _decode_varint(payload, position)
        if tag is None or tag[0] & 0x07 != _WIRE_LENGTH:
            return None
        length = _decode_varint(payload, tag[1])
        if length is None or length[1] + length[0] > len(payload):
            return None
        position = length[1] + length[0]
        fields[tag[0] >> 3] = payload[length[1] : position]
    try:
        return (
            fields.get(_ENTRY_KEY_FIELD, b"").decode("utf-8"),
            fields.get(_ENTRY_VALUE_FIELD, b"").decode("utf-8"),
        )
    except UnicodeDecodeError:
        return None


def _copy(stream: BinaryIO, size: int, update: Callable[[bytes], None]) -> None:
    """Feed ``size`` bytes of the stream to a hash in chunks.

    Args:
        stream (BinaryIO): The file.
        size (int): How many bytes.
        update (Callable[[bytes], None]): The hash's ``update``.

    Raises:
        ProtobufFormatError: When the file ends first.
    """
    remaining = size
    while remaining:
        chunk = stream.read(min(remaining, _CHUNK_SIZE))
        if not chunk:
            raise ProtobufFormatError("truncated field")
        update(chunk)
        remaining -= len(chunk)


def scan_model(path: Path, key: str) -> ScanResult:
    """Hash an ONNX file and pull out the metadata entries named ``key``.

    Args:
        path (Path): The ``.onnx`` file.
        key (str): The ``metadata_props`` key to extract.

    Returns:
        ScanResult: The digest without those entries, their values and
        where they are.

    Raises:
        OSError: When the file cannot be read.
        ProtobufFormatError: When the file is not a protobuf message.
    """
    digest = hashlib.sha256()
    result = ScanResult(sha256="")
    with path.open("rb") as stream:
        while True:
            start = stream.tell()
            tag_read = _read_varint(stream)
            if tag_read is None:
                break
            tag, tag_bytes = tag_read
            number, wire = tag >> 3, tag & 0x07
            if number == 0:
                raise ProtobufFormatError("field number zero")
            if wire == _WIRE_VARINT:
                digest.update(tag_bytes + _require_varint(stream)[1])
            elif wire == _WIRE_FIXED64:
                digest.update(tag_bytes + _read_exact(stream, 8))
            elif wire == _WIRE_FIXED32:
                digest.update(tag_bytes + _read_exact(stream, 4))
            elif wire == _WIRE_LENGTH:
                length, length_bytes = _require_varint(stream)
                header = tag_bytes + length_bytes
                if number == _METADATA_PROPS_FIELD and length <= _MAX_ENTRY_BYTES:
                    payload = _read_exact(stream, length)
                    entry = _entry_key_value(payload)
                    if entry is not None and entry[0] == key:
                        result.values.append(entry[1])
                        result.spans.append((start, stream.tell()))
                    else:
                        digest.update(header + payload)
                else:
                    digest.update(header)
                    _copy(stream, length, digest.update)
            else:
                raise ProtobufFormatError(f"unsupported wire type {wire}")
    result.sha256 = digest.hexdigest()
    return result


def copy_without_spans(
    source: Path, target: BinaryIO, spans: list[tuple[int, int]]
) -> None:
    """Copy a file, leaving out the given byte ranges.

    Args:
        source (Path): The file to copy.
        target (BinaryIO): Where the bytes go.
        spans (list[tuple[int, int]]): Sorted, non-overlapping ``(start,
            end)`` ranges to drop.
    """
    with source.open("rb") as stream:
        position = 0
        for start, end in [*spans, (-1, -1)]:
            stop = start if start >= 0 else None
            while stop is None or position < stop:
                size = (
                    _CHUNK_SIZE if stop is None else min(_CHUNK_SIZE, stop - position)
                )
                chunk = stream.read(size)
                if not chunk:
                    break
                target.write(chunk)
                position += len(chunk)
            if start >= 0:
                stream.seek(end)
                position = end


__all__: list[str] = [
    "ProtobufFormatError",
    "ScanResult",
    "copy_without_spans",
    "scan_model",
]

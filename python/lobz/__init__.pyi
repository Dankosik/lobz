from os import PathLike
from typing import Any, Literal, Protocol, TypedDict

__version__: str

PathInput = str | bytes | PathLike[str] | PathLike[bytes]

class ArrowStreamExportable(Protocol):
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

class PartInfo(TypedDict):
    offset: int
    len: int
    rows: int
    min_ts: int
    max_ts: int

class FileInfoDict(TypedDict):
    format: Literal["single", "blocked"]
    version: int
    total_bytes: int
    total_rows: int
    min_ts: int
    max_ts: int
    parts: list[PartInfo]
    columns: list[tuple[str, str]]
    symbols: list[str]

class LobzStream:
    @property
    def path(self) -> str: ...
    @property
    def from_ts(self) -> int | None: ...
    @property
    def to_ts(self) -> int | None: ...
    @property
    def symbol(self) -> str | None: ...
    @property
    def total_rows(self) -> int: ...
    @property
    def columns(self) -> list[tuple[str, str]]: ...
    @property
    def symbols(self) -> list[str]: ...
    def __arrow_c_schema__(self) -> object: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

def scan(
    path: PathInput,
    *,
    from_ts: int | None = None,
    to_ts: int | None = None,
    symbol: str | None = None,
    workers: int = 1,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> LobzStream: ...

def info(
    path: PathInput,
    *,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> FileInfoDict: ...

def pack(
    data: ArrowStreamExportable | Any,
    path: PathInput,
    *,
    rows: int = 524_288,
    workers: int = 1,
    single: bool = False,
    fast: bool = False,
    max_bytes: int = 134_217_728,
) -> list[PartInfo]: ...

def verify(
    path: PathInput,
    *,
    workers: int = 1,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> FileInfoDict: ...

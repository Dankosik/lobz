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
    seeded: bool

class BookSeedEntryDict(TypedDict):
    book_key: list[str]
    symbol: str | None
    p_scale: int
    q_scale: int
    continues_snapshot: bool
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]
    bid_ticks: list[tuple[int, int]]
    ask_ticks: list[tuple[int, int]]

class PartBookSeedDict(TypedDict):
    part: PartInfo
    seeds: list[BookSeedEntryDict]

class SalvageReportDict(TypedDict):
    input_bytes: int
    output_bytes: int
    recovered_parts: int
    recovered_rows: int
    stopped_at_offset: int
    discarded_bytes: int
    was_intact: bool
    min_ts: int
    max_ts: int
    parts: list[PartInfo]
    columns: list[tuple[str, str]]
    symbols: list[str]
    seeded: bool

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
    @property
    def seeded(self) -> bool: ...
    def __arrow_c_schema__(self) -> object: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

class LobzBboStream:
    @property
    def path(self) -> str: ...
    @property
    def from_ts(self) -> int | None: ...
    @property
    def to_ts(self) -> int | None: ...
    @property
    def symbol(self) -> str | None: ...
    @property
    def columns(self) -> list[tuple[str, str]]: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def seeded(self) -> bool: ...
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

def bbo(
    path: PathInput,
    *,
    from_ts: int | None = None,
    to_ts: int | None = None,
    symbol: str | None = None,
    workers: int = 1,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> LobzBboStream: ...

def seed(
    path: PathInput,
    *,
    from_ts: int | None = None,
    symbol: str | None = None,
    max_bytes: int = 134_217_728,
) -> PartBookSeedDict | None: ...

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
    seed: bool = False,
    max_bytes: int = 134_217_728,
) -> list[PartInfo]: ...

def verify(
    path: PathInput,
    *,
    workers: int = 1,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> FileInfoDict: ...

def salvage(
    src: PathInput,
    dst: PathInput,
    *,
    workers: int = 1,
    rows: int = 2_097_152,
    max_bytes: int = 134_217_728,
) -> SalvageReportDict: ...

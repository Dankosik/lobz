#!/usr/bin/env python3
"""Independent, reproducible benchmark suite for lobz and competitor L2/columnar codecs.

Supports two primary modes:
  1. Zero-download deterministic synthetic benchmarks across 7 L2 stress scenarios:
       python bench/run_bench.py --synthetic --rounds 3
  2. Real Arrow IPC / Parquet market-data files:
       python bench/run_bench.py --inputs bybit_ltc.ipc binance_avax.parquet --rounds 3

Every codec and scenario passes a strict pre-timing lossless verification gate
(exact row count, schema compatibility, IEEE-754 bit equality on Float64 via
uint64 view, exact equality on integers/decimals/booleans/strings/nulls, plus
exact BBO / resting-book verification on seeded_book_seek_1pct).

Each trial executes in a fresh child subprocess reaped via POSIX os.wait4 so
native runtimes, allocators, and peak RSS never cross-contaminate across trials.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants & registries
# ---------------------------------------------------------------------------

ALL_SCENARIOS: tuple[str, ...] = (
    "deep_deltas",
    "topn_snapshots",
    "multi_symbol_50",
    "wide_outlier_span",
    "negative_spreads",
    "extra_cme_okx_cols",
    "seeded_book_seek_1pct",
)

SCENARIO_SEEDS: dict[str, int] = {
    "deep_deltas": 20270101,
    "topn_snapshots": 20270102,
    "multi_symbol_50": 20270103,
    "wide_outlier_span": 20270104,
    "negative_spreads": 20270105,
    "extra_cme_okx_cols": 20270106,
    "seeded_book_seek_1pct": 20270107,
}

ALL_CODECS: tuple[str, ...] = (
    "lobz",
    "lobz_fast",
    "lobz_seed",
    "lobz_single",
    "lobz_py",
    "parquet_zstd3",
    "parquet_zstd12",
    "parquet_zstd19",
    "tparquet",
    "pcodec",
    "aura",
    "vortex",
    "vortex_compact",
    "bookpack_fast",
    "bookpack_balanced",
)

CODEC_EXT: dict[str, str] = {
    "lobz": ".lobz",
    "lobz_fast": ".lobz",
    "lobz_seed": ".lobz",
    "lobz_single": ".lobp",
    "lobz_py": ".lobz",
    "parquet_zstd3": ".parquet",
    "parquet_zstd12": ".parquet",
    "parquet_zstd19": ".parquet",
    "tparquet": ".tparquet",
    "pcodec": ".pco",
    "aura": ".aura",
    "vortex": ".vortex",
    "vortex_compact": ".vortex",
    "bookpack_fast": ".bpk",
    "bookpack_balanced": ".bpk",
}

MULTI_SYMBOL_TARGET = "MEME00-USDT"
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent


class VerificationError(AssertionError):
    """Raised when a codec fails bit-exact lossless or BBO verification."""


class UnsupportedScenarioError(RuntimeError):
    """Raised when a codec does not support a scenario's schema or features."""


@dataclasses.dataclass(frozen=True)
class SubprocResult:
    returncode: int
    wall_s: float
    cpu_s: float | None
    peak_rss_bytes: int | None
    stdout: str
    stderr: str

    @property
    def peak_rss_mib(self) -> float | None:
        if self.peak_rss_bytes is None:
            return None
        return self.peak_rss_bytes / (1024.0 * 1024.0)


@dataclasses.dataclass
class DatasetSpec:
    name: str
    ipc_path: Path
    rows: int
    cols: int
    ipc_bytes: int
    schema_desc: list[tuple[str, str, bool]]
    ts_col: str
    side_col: str
    price_col: str
    qty_col: str
    symbol_col: str | None
    snapshot_col: str | None
    min_ts: int
    max_ts: int
    slice_lo_ts: int
    slice_hi_ts: int
    slice_1pct_rows: int
    symbol_target: str | None
    symbol_rows: int | None
    part_rows_override: int | None
    is_seeded_seek_scenario: bool
    has_negative_prices: bool
    has_nulls: bool
    extra_non_string_cols: bool


# ---------------------------------------------------------------------------
# Subprocess isolation & portable RSS measurement
# ---------------------------------------------------------------------------


def run_subprocess_measured(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
) -> SubprocResult:
    """Run cmd in a fresh child process and measure wall time + peak RSS via wait4."""
    with (
        tempfile.TemporaryFile() as out_f,
        tempfile.TemporaryFile() as err_f,
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=out_f,
            stderr=err_f,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
        )
        cpu_s: float | None = None
        peak_rss_bytes: int | None = None

        if hasattr(os, "wait4"):
            _, status, rusage = os.wait4(proc.pid, 0)
            t1 = time.perf_counter()
            exit_code = os.waitstatus_to_exitcode(status)
            # Mark reaped so Popen.__del__ does not warn or re-wait.
            proc.returncode = exit_code
            cpu_s = float(rusage.ru_utime + rusage.ru_stime)
            # macOS ru_maxrss is in bytes; Linux/BSD ru_maxrss is in KiB.
            if sys.platform == "darwin":
                peak_rss_bytes = int(rusage.ru_maxrss)
            else:
                peak_rss_bytes = int(rusage.ru_maxrss) * 1024
        else:
            exit_code = proc.wait(timeout=timeout)
            t1 = time.perf_counter()

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")

    return SubprocResult(
        returncode=exit_code,
        wall_s=t1 - t0,
        cpu_s=cpu_s,
        peak_rss_bytes=peak_rss_bytes,
        stdout=stdout,
        stderr=stderr,
    )


def _quick_cmd_output(cmd: list[str], *, cwd: Path | None = None) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


# ---------------------------------------------------------------------------
# Provenance & optional competitor discovery
# ---------------------------------------------------------------------------


def _detect_cpu_model() -> str:
    if sys.platform == "darwin":
        rc, out, _ = _quick_cmd_output(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc == 0 and out:
            return out
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def _detect_ram_bytes() -> int | None:
    if sys.platform == "darwin":
        rc, out, _ = _quick_cmd_output(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and out.isdigit():
            return int(out)
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return pages * page_size
        except (ValueError, OSError):
            pass
    return None


def collect_provenance(repo_root: Path) -> dict[str, Any]:
    git_sha: str | None = None
    git_short: str | None = None
    git_dirty: bool | None = None
    rc, out, _ = _quick_cmd_output(["git", "rev-parse", "HEAD"], cwd=repo_root)
    if rc == 0 and out:
        git_sha = out
        git_short = out[:12]
        rc_st, out_st, _ = _quick_cmd_output(["git", "status", "--porcelain"], cwd=repo_root)
        if rc_st == 0:
            git_dirty = bool(out_st)

    rustc_ver: str | None = None
    rc_rs, out_rs, _ = _quick_cmd_output(["rustc", "--version"])
    if rc_rs == 0 and out_rs:
        rustc_ver = out_rs

    ram_bytes = _detect_ram_bytes()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_short_sha": git_short,
        "git_dirty": git_dirty,
        "rustc_version": rustc_ver,
        "os": platform.platform(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "cpu": _detect_cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "ram_gib": round(ram_bytes / (1024.0**3), 2) if ram_bytes is not None else None,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    }


def _pkg_version(module_name: str, dist_names: tuple[str, ...] = ()) -> tuple[bool, str | None, str | None]:
    if importlib.util.find_spec(module_name) is None:
        return False, None, f"Python package '{module_name}' not installed"
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"failed to import '{module_name}': {exc}"
    ver = getattr(mod, "__version__", None)
    if not isinstance(ver, str):
        for dist in (*dist_names, module_name):
            try:
                ver = importlib.metadata.version(dist)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
    return True, ver or "unknown", None


def _resolve_binary(explicit: Path | None, env_var: str, candidates: list[Path], cmd_name: str) -> Path | None:
    if explicit is not None:
        return explicit if explicit.exists() else None
    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val)
        if p.exists():
            return p
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(cmd_name)
    return Path(found) if found else None


def detect_competitors(
    *,
    lobz_bin: Path | None,
    pco_bench_bin: Path | None,
    repo_root: Path,
) -> dict[str, dict[str, Any]]:
    """Gracefully probe all optional CLI tools and Python libraries."""
    comp: dict[str, dict[str, Any]] = {}

    # 1. lobz CLI
    exe_suffix = ".exe" if os.name == "nt" else ""
    resolved_lobz = _resolve_binary(
        lobz_bin,
        "LOBZ_BIN",
        [repo_root / "target" / "release" / f"lobz{exe_suffix}"],
        "lobz",
    )
    if resolved_lobz is not None:
        rc, out, err = _quick_cmd_output([str(resolved_lobz), "--version"])
        ver = out.splitlines()[0] if rc == 0 and out else (err.splitlines()[0] if err else "unknown")
        _, pack_help, _ = _quick_cmd_output([str(resolved_lobz), "pack", "--help"])
        _, top_help, _ = _quick_cmd_output([str(resolved_lobz), "--help"])
        _, unpack_help, _ = _quick_cmd_output([str(resolved_lobz), "unpack", "--help"])
        comp["lobz"] = {
            "available": True,
            "version": ver,
            "reason": None,
            "path": str(resolved_lobz),
            "supports_seed": "--seed" in pack_help,
            "supports_fast": "--fast" in pack_help,
            "supports_bbo_cmd": "\n  bbo" in top_help or " bbo " in top_help,
            "supports_seed_cmd": "\n  seed" in top_help or " seed " in top_help,
            "supports_unpack_seed": "--seed" in unpack_help or "--with-seed" in unpack_help,
        }
    else:
        reason = (
            f"--lobz-bin path not found: {lobz_bin}"
            if lobz_bin is not None
            else "lobz CLI binary not found (build with `cargo build --release --bin lobz` or pass --lobz-bin)"
        )
        comp["lobz"] = {"available": False, "version": None, "reason": reason, "path": None}

    # 2. lobz Python bindings
    ok, ver, reason = _pkg_version("lobz")
    lobz_py_info: dict[str, Any] = {"available": ok, "version": ver, "reason": reason}
    if ok:
        import lobz as lobz_mod  # type: ignore[import-not-found]

        pack_params = set(inspect.signature(lobz_mod.pack).parameters) if hasattr(lobz_mod, "pack") else set()
        lobz_py_info["supports_seed"] = "seed" in pack_params
        lobz_py_info["has_bbo"] = callable(getattr(lobz_mod, "bbo", None))
        lobz_py_info["has_seed"] = callable(getattr(lobz_mod, "seed", None))
    comp["lobz_py"] = lobz_py_info

    # 3. Core / ecosystem Python libraries
    for key, mod_name, dists in (
        ("pyarrow", "pyarrow", ("pyarrow",)),
        ("numpy", "numpy", ("numpy",)),
        ("polars", "polars", ("polars",)),
        ("duckdb", "duckdb", ("duckdb",)),
        ("vortex", "vortex", ("vortex-data", "vortex")),
    ):
        ok, ver, reason = _pkg_version(mod_name, dists)
        comp[key] = {"available": ok, "version": ver, "reason": reason}

    # 4. tparquet (Python module or CLI)
    ok_tp, ver_tp, reason_tp = _pkg_version("tparquet", ("tparquet",))
    tp_bin = shutil.which("tparquet")
    if ok_tp:
        comp["tparquet"] = {"available": True, "version": ver_tp, "reason": None, "backend": "python"}
    elif tp_bin:
        rc, out, _ = _quick_cmd_output([tp_bin, "--version"])
        comp["tparquet"] = {
            "available": True,
            "version": out or "unknown",
            "reason": None,
            "backend": "cli",
            "path": tp_bin,
        }
    else:
        comp["tparquet"] = {
            "available": False,
            "version": None,
            "reason": reason_tp or "tparquet not installed",
        }

    # 5. pcodec / pco-bench
    resolved_pco = _resolve_binary(pco_bench_bin, "PCO_BENCH_BIN", [], "pco-bench")
    ok_pco_py, ver_pco_py, reason_pco_py = _pkg_version("pcodec", ("pcodec",))
    if resolved_pco is not None:
        rc, out, _ = _quick_cmd_output([str(resolved_pco), "--version"])
        comp["pcodec"] = {
            "available": True,
            "version": out or "pco-bench",
            "reason": None,
            "backend": "pco-bench",
            "path": str(resolved_pco),
        }
    elif ok_pco_py:
        comp["pcodec"] = {
            "available": True,
            "version": ver_pco_py,
            "reason": None,
            "backend": "python",
        }
    else:
        reason_pco = (
            f"--pco-bench-bin not found: {pco_bench_bin}"
            if pco_bench_bin is not None
            else f"neither pco-bench binary nor Python pcodec installed ({reason_pco_py})"
        )
        comp["pcodec"] = {"available": False, "version": None, "reason": reason_pco}

    # 6. aura (CLI or Python)
    aura_bin = shutil.which("aura")
    ok_aura_py, ver_aura_py, _ = _pkg_version("aura", ("aura", "aura-book"))
    if aura_bin:
        rc, out, _ = _quick_cmd_output([aura_bin, "--version"])
        comp["aura"] = {
            "available": True,
            "version": out or "unknown",
            "reason": None,
            "backend": "cli",
            "path": aura_bin,
        }
    elif ok_aura_py:
        comp["aura"] = {"available": True, "version": ver_aura_py, "reason": None, "backend": "python"}
    else:
        comp["aura"] = {"available": False, "version": None, "reason": "aura binary/package not installed"}

    # 7. bookpack (Python module `bookpack`)
    ok_bp, ver_bp, reason_bp = _pkg_version("bookpack", ("bookpack",))
    comp["bookpack"] = {"available": ok_bp, "version": ver_bp, "reason": reason_bp}

    return comp


# ---------------------------------------------------------------------------
# Deterministic seeded synthetic scenario generators (7 scenarios)
# ---------------------------------------------------------------------------


def _require_core_deps() -> tuple[Any, Any, Any, Any]:
    try:
        import numpy as np
        import pyarrow as pa
        import pyarrow.ipc as pa_ipc
        import pyarrow.parquet as pa_pq
    except ImportError as exc:
        raise SystemExit(
            f"Missing required benchmark dependency: {exc}. "
            "Install with: pip install pyarrow numpy"
        ) from exc
    return np, pa, pa_ipc, pa_pq


def _ticks_to_f64(np: Any, ticks: Any, scale: int) -> Any:
    """Convert integer ticks to IEEE-754 float64 matching `(ticks as f64) / 10^scale` with +0.0."""
    arr = np.asarray(ticks, dtype=np.int64)
    out = arr.astype(np.float64) / float(10**scale)
    out[arr == 0] = 0.0
    return out


def gen_deep_deltas(rows: int) -> Any:
    """Scenario 1: 8-col deep 500-level snapshot + realistic delta walk, recurring lots, cancels."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["deep_deltas"])

    ts = np.empty(rows, dtype=np.int64)
    cts = np.empty(rows, dtype=np.int64)
    u = np.empty(rows, dtype=np.int64)
    seq = np.empty(rows, dtype=np.int64)
    is_snapshot = np.zeros(rows, dtype=np.bool_)
    is_bid = np.empty(rows, dtype=np.bool_)
    price_ticks = np.empty(rows, dtype=np.int64)
    qty_lots = np.empty(rows, dtype=np.int64)

    common_lots = (10, 25, 50, 100, 250, 500, 1000, 2500)
    n_lots = len(common_lots)
    mid_tick = 100_000  # $1000.00 at $0.01 tick
    origin = mid_tick - 4096
    book_cap = 8192
    bid_qty = [0] * book_cap
    ask_qty = [0] * book_cap
    bid_older = [0] * book_cap
    ask_older = [0] * book_cap

    now_ms = 1_748_736_000_000
    update_id = 1
    seq_id = 1
    idx = 0

    snap_depth = min(500, max(1, rows // 4))
    init_lots = rng.integers(0, n_lots, size=snap_depth * 2).tolist()
    init_mult = rng.integers(1, 15, size=snap_depth * 2).tolist()

    # Initial 500-level bid + 500-level ask snapshot
    for d in range(snap_depth):
        if idx >= rows:
            break
        p = mid_tick - 1 - d
        q = common_lots[init_lots[d]] * init_mult[d]
        slot = p - origin
        bid_qty[slot] = q
        ts[idx] = now_ms
        cts[idx] = now_ms - 4
        u[idx] = update_id
        seq[idx] = seq_id
        is_snapshot[idx] = True
        is_bid[idx] = True
        price_ticks[idx] = p
        qty_lots[idx] = q
        seq_id += 1
        idx += 1

    for d in range(snap_depth):
        if idx >= rows:
            break
        p = mid_tick + 1 + d
        q = common_lots[init_lots[snap_depth + d]] * init_mult[snap_depth + d]
        slot = p - origin
        ask_qty[slot] = q
        ts[idx] = now_ms
        cts[idx] = now_ms - 4
        u[idx] = update_id
        seq[idx] = seq_id
        is_snapshot[idx] = True
        is_bid[idx] = False
        price_ticks[idx] = p
        qty_lots[idx] = q
        seq_id += 1
        idx += 1

    # Pre-draw random batches for fast deterministic delta generation
    max_frames = max(1, (rows - idx) // 2 + 64)
    dt_batch = rng.integers(0, 6, size=max_frames).tolist()
    lag_batch = rng.integers(3, 12, size=max_frames).tolist()
    drift_roll = rng.integers(0, 32, size=max_frames).tolist()
    drift_dir = rng.integers(0, 2, size=max_frames).tolist()
    nb_batch = rng.integers(1, 9, size=max_frames).tolist()
    na_batch = rng.integers(1, 9, size=max_frames).tolist()

    r_off = rng.integers(1, 80, size=rows + 64).tolist()
    r_deep = rng.integers(0, 16, size=rows + 64).tolist()
    r_off_deep = rng.integers(1, 450, size=rows + 64).tolist()
    r_act = rng.integers(0, 20, size=rows + 64).tolist()
    r_lot = rng.integers(0, n_lots, size=rows + 64).tolist()
    r_mult = rng.integers(1, 16, size=rows + 64).tolist()
    r_i = 0
    f_i = 0

    while idx < rows:
        if f_i >= max_frames:
            f_i = 0
        now_ms += 10 + dt_batch[f_i]
        lag = lag_batch[f_i]
        update_id += 1
        if drift_roll[f_i] == 0:
            mid_tick += 1 if drift_dir[f_i] == 0 else -1
            if mid_tick < origin + 600:
                mid_tick = origin + 600
            elif mid_tick > origin + book_cap - 600:
                mid_tick = origin + book_cap - 600

        n_bids = nb_batch[f_i]
        n_asks = na_batch[f_i]
        f_i += 1

        for side_flag, count in ((True, n_bids), (False, n_asks)):
            offsets_set: set[int] = set()
            for _ in range(count):
                if r_i >= rows:
                    r_i = 0
                off = r_off_deep[r_i] if r_deep[r_i] == 0 else r_off[r_i]
                offsets_set.add(off)
                r_i += 1
            offsets = sorted(offsets_set)
            book = bid_qty if side_flag else ask_qty
            older_book = bid_older if side_flag else ask_older
            for off in offsets:
                if idx >= rows:
                    break
                if r_i >= rows:
                    r_i = 0
                p = mid_tick - off if side_flag else mid_tick + off
                slot = p - origin
                old = book[slot]
                act = r_act[r_i]
                lot = common_lots[r_lot[r_i]]
                mult = r_mult[r_i]
                r_i += 1
                if act < 4:
                    nxt = 0  # cancel
                elif act < 6 and older_book[slot] > 0:
                    nxt = older_book[slot]  # short-lived order cancel/restore
                elif act < 12:
                    nxt = old + lot
                elif act < 16:
                    nxt = old - lot if old > lot else 0
                else:
                    nxt = lot * mult
                older_book[slot] = old
                book[slot] = nxt

                ts[idx] = now_ms
                cts[idx] = now_ms - lag
                u[idx] = update_id
                seq[idx] = seq_id
                is_bid[idx] = side_flag
                price_ticks[idx] = p
                qty_lots[idx] = nxt
                seq_id += 1
                idx += 1

    side_arr = pa.array(np.where(is_bid, "bid", "ask"), type=pa.string())
    return pa.table(
        {
            "ts": pa.array(ts, type=pa.timestamp("ms", tz="UTC")),
            "cts": pa.array(cts, type=pa.timestamp("ms", tz="UTC")),
            "u": pa.array(u, type=pa.int64()),
            "seq": pa.array(seq, type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot, type=pa.bool_()),
            "side": side_arr,
            "price": pa.array(_ticks_to_f64(np, price_ticks, 2), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots, 2), type=pa.float64()),
        }
    )


def gen_topn_snapshots(rows: int) -> Any:
    """Scenario 2: 7-col periodic Top-20 full snapshots with ~90% unchanged levels."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["topn_snapshots"])

    depth = 20
    frame_rows = depth * 2
    n_frames = (rows + frame_rows - 1) // frame_rows
    alloc = n_frames * frame_rows

    ts = np.empty(alloc, dtype=np.int64)
    cts = np.empty(alloc, dtype=np.int64)
    seq = np.empty(alloc, dtype=np.int64)
    is_snapshot = np.ones(alloc, dtype=np.bool_)
    is_bid = np.empty(alloc, dtype=np.bool_)
    price_ticks = np.empty(alloc, dtype=np.int64)
    qty_lots = np.empty(alloc, dtype=np.int64)

    common_lots = (25, 50, 100, 150, 250, 500, 750, 1000, 1500, 2500)
    n_lots = len(common_lots)
    mid_tick = 900_000  # $90,000.0 at $0.10 tick (scale 1)
    bid_q = [common_lots[int(x)] for x in rng.integers(0, n_lots, size=depth)]
    ask_q = [common_lots[int(x)] for x in rng.integers(0, n_lots, size=depth)]

    now_ms = 1_748_736_000_000
    lags = rng.integers(1, 7, size=n_frames).tolist()
    shift_rolls = rng.integers(0, 25, size=n_frames).tolist()
    shift_dirs = rng.integers(0, 2, size=n_frames).tolist()
    mut_cnt_b = rng.integers(1, 3, size=n_frames).tolist()
    mut_cnt_a = rng.integers(1, 3, size=n_frames).tolist()
    mut_lvls = rng.integers(0, depth, size=n_frames * 6).tolist()
    mut_lots = rng.integers(0, n_lots, size=n_frames * 6).tolist()
    m_i = 0

    for f in range(n_frames):
        now_ms += 100
        if f > 0:
            if shift_rolls[f] == 0:
                if shift_dirs[f] == 0:
                    mid_tick += 1
                    bid_q = [common_lots[mut_lots[m_i % len(mut_lots)]]] + bid_q[:-1]
                    ask_q = ask_q[1:] + [common_lots[mut_lots[(m_i + 1) % len(mut_lots)]]]
                else:
                    mid_tick -= 1
                    bid_q = bid_q[1:] + [common_lots[mut_lots[m_i % len(mut_lots)]]]
                    ask_q = [common_lots[mut_lots[(m_i + 1) % len(mut_lots)]]] + ask_q[:-1]
                m_i += 2
            # ~10% of levels mutate (2 of 20 per side on average)
            for _ in range(mut_cnt_b[f]):
                lvl = mut_lvls[m_i % len(mut_lvls)]
                bid_q[lvl] = common_lots[mut_lots[m_i % len(mut_lots)]]
                m_i += 1
            for _ in range(mut_cnt_a[f]):
                lvl = mut_lvls[m_i % len(mut_lvls)]
                ask_q[lvl] = common_lots[mut_lots[m_i % len(mut_lots)]]
                m_i += 1

        base = f * frame_rows
        end = base + frame_rows
        ts[base:end] = now_ms
        cts[base:end] = now_ms + lags[f]
        seq[base:end] = f + 1
        is_bid[base : base + depth] = True
        is_bid[base + depth : end] = False
        for d in range(depth):
            price_ticks[base + d] = mid_tick - 1 - d
            qty_lots[base + d] = bid_q[d]
            price_ticks[base + depth + d] = mid_tick + 1 + d
            qty_lots[base + depth + d] = ask_q[d]

    side_arr = pa.array(np.where(is_bid[:rows], "bid", "ask"), type=pa.string())
    return pa.table(
        {
            "ts": pa.array(ts[:rows], type=pa.int64()),
            "cts": pa.array(cts[:rows], type=pa.int64()),
            "seq": pa.array(seq[:rows], type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot[:rows], type=pa.bool_()),
            "side": side_arr,
            "price": pa.array(_ticks_to_f64(np, price_ticks[:rows], 1), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots[:rows], 2), type=pa.float64()),
        }
    )


def gen_multi_symbol_50(rows: int) -> Any:
    """Scenario 3: 7-col 50 symbols across 4 exchanges mixing snapshots, deltas, and 12-dec memes."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["multi_symbol_50"])

    exchanges_pool = ("binance", "bybit", "okx", "kraken")
    # 15 Top-10 snapshot symbols, 25 delta symbols, 10 12-decimal meme symbols = 50 symbols
    symbols: list[dict[str, Any]] = []
    for i in range(15):
        symbols.append(
            {
                "exchange": exchanges_pool[i % 4],
                "symbol": f"SNAP{i:02d}-USDT",
                "kind": "snap",
                "scale_p": 2,
                "scale_q": 3,
                "mid": 100_000 + i * 5_000,
                "bid_q": [100 + j * 25 for j in range(10)],
                "ask_q": [125 + j * 25 for j in range(10)],
            }
        )
    for i in range(25):
        symbols.append(
            {
                "exchange": exchanges_pool[(i + 1) % 4],
                "symbol": f"DELTA{i:02d}-USDT",
                "kind": "delta",
                "scale_p": 2 if i % 2 == 0 else 4,
                "scale_q": 3,
                "mid": (250_000 if i % 2 == 0 else 12_500) + i * 300,
                "initialized": False,
                "levels_b": {},
                "levels_a": {},
            }
        )
    for i in range(10):
        symbols.append(
            {
                "exchange": exchanges_pool[(i + 2) % 4],
                "symbol": f"MEME{i:02d}-USDT",
                "kind": "meme",
                "scale_p": 12,
                "scale_q": 0,
                "mid": 9_120 + i * 450,  # ~0.000000009120 with 1e-12 tick
                "initialized": False,
                "levels_b": {},
                "levels_a": {},
            }
        )

    assert symbols[40]["symbol"] == MULTI_SYMBOL_TARGET

    exch_col: list[str] = []
    sym_col: list[str] = []
    ts_col = np.empty(rows, dtype=np.int64)
    snap_col = np.zeros(rows, dtype=np.bool_)
    bid_col = np.empty(rows, dtype=np.bool_)
    price_col = np.empty(rows, dtype=np.float64)
    qty_col = np.empty(rows, dtype=np.float64)

    now_ms = 1_748_736_000_000
    idx = 0
    step = 0
    # Pre-draw random ints for fast execution
    r_sym = rng.integers(0, 50, size=rows + 128).tolist()
    r_off = rng.integers(1, 20, size=rows + 128).tolist()
    r_lot = rng.integers(0, 8, size=rows + 128).tolist()
    r_act = rng.integers(0, 10, size=rows + 128).tolist()
    lots_std = (50, 100, 250, 500, 1000, 2500, 5000, 10000)
    lots_meme = (100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 25_000_000)
    ri = 0

    # Keep MEME00-USDT concentrated inside [35%, 65%] of stream so LOBX symbol part-skipping shines,
    # while guaranteeing it always appears even on small row counts.
    meme0_lo = int(rows * 0.35)
    meme0_hi = max(meme0_lo + 40, int(rows * 0.65))

    while idx < rows:
        now_ms += 2
        if ri >= rows:
            ri = 0
        s_idx = r_sym[ri]
        ri += 1
        if s_idx == 40 and not (meme0_lo <= idx <= meme0_hi):
            s_idx = 41
        # Ensure MEME00-USDT definitely emits inside its window
        if meme0_lo <= idx <= meme0_hi and (step % 15 == 0):
            s_idx = 40
        step += 1
        spec = symbols[s_idx]
        ex = spec["exchange"]
        sm = spec["symbol"]
        denom_p = float(10 ** spec["scale_p"])
        denom_q = float(10 ** spec["scale_q"])

        if spec["kind"] == "snap":
            # Periodic Top-10 snapshot (10 bids + 10 asks)
            lvl = r_off[ri % len(r_off)] % 10
            spec["bid_q"][lvl] = lots_std[r_lot[ri % len(r_lot)]]
            spec["ask_q"][lvl] = lots_std[r_lot[(ri + 1) % len(r_lot)]]
            if r_act[ri % len(r_act)] == 0:
                spec["mid"] = max(100, spec["mid"] + (1 if (step & 1) == 0 else -1))
            ri += 1
            for d in range(10):
                if idx >= rows:
                    break
                exch_col.append(ex)
                sym_col.append(sm)
                ts_col[idx] = now_ms
                snap_col[idx] = True
                bid_col[idx] = True
                price_col[idx] = float(spec["mid"] - 1 - d) / denom_p
                qty_col[idx] = float(spec["bid_q"][d]) / denom_q
                idx += 1
            for d in range(10):
                if idx >= rows:
                    break
                exch_col.append(ex)
                sym_col.append(sm)
                ts_col[idx] = now_ms
                snap_col[idx] = True
                bid_col[idx] = False
                price_col[idx] = float(spec["mid"] + 1 + d) / denom_p
                qty_col[idx] = float(spec["ask_q"][d]) / denom_q
                idx += 1
        else:
            is_meme = spec["kind"] == "meme"
            lot_pool = lots_meme if is_meme else lots_std
            if not spec["initialized"]:
                spec["initialized"] = True
                for side_flag in (True, False):
                    for d in range(1, 9):
                        if idx >= rows:
                            break
                        p_tick = spec["mid"] - d if side_flag else spec["mid"] + d
                        q_lot = lot_pool[(d + s_idx) % len(lot_pool)]
                        exch_col.append(ex)
                        sym_col.append(sm)
                        ts_col[idx] = now_ms
                        snap_col[idx] = True
                        bid_col[idx] = side_flag
                        price_col[idx] = float(p_tick) / denom_p
                        qty_col[idx] = float(q_lot) / denom_q
                        idx += 1
            else:
                if r_act[ri % len(r_act)] == 0:
                    spec["mid"] = max(500, spec["mid"] + (1 if (step & 1) == 0 else -1))
                for side_flag in (True, False):
                    n_upd = 1 + (r_lot[ri % len(r_lot)] % 3)
                    offs = sorted({r_off[(ri + k) % len(r_off)] for k in range(n_upd)})
                    ri += n_upd
                    for off in offs:
                        if idx >= rows:
                            break
                        p_tick = spec["mid"] - off if side_flag else spec["mid"] + off
                        act = r_act[ri % len(r_act)]
                        q_lot = 0 if act < 2 else lot_pool[r_lot[ri % len(r_lot)]]
                        ri += 1
                        exch_col.append(ex)
                        sym_col.append(sm)
                        ts_col[idx] = now_ms
                        snap_col[idx] = False
                        bid_col[idx] = side_flag
                        price_col[idx] = float(p_tick) / denom_p
                        qty_col[idx] = float(q_lot) / denom_q
                        idx += 1

    return pa.table(
        {
            "exchange": pa.array(exch_col, type=pa.string()),
            "symbol": pa.array(sym_col, type=pa.string()),
            "ts": pa.array(ts_col, type=pa.int64()),
            "is_snapshot": pa.array(snap_col, type=pa.bool_()),
            "side": pa.array(np.where(bid_col, "bid", "ask"), type=pa.string()),
            "price": pa.array(price_col, type=pa.float64()),
            "qty": pa.array(qty_col, type=pa.float64()),
        }
    )


def gen_wide_outlier_span(rows: int) -> Any:
    """Scenario 4: 6-col active book around $100.00 + 0.5% outliers at $0.01 & $999,999.99."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["wide_outlier_span"])

    ts = np.empty(rows, dtype=np.int64)
    seq = np.empty(rows, dtype=np.int64)
    is_snapshot = np.zeros(rows, dtype=np.bool_)
    is_bid = np.empty(rows, dtype=np.bool_)
    price_ticks = np.empty(rows, dtype=np.int64)
    qty_lots = np.empty(rows, dtype=np.int64)

    common_lots = (10, 25, 50, 100, 250, 500, 1000)
    mid_tick = 10_000  # $100.00 at $0.01 tick
    now_ms = 1_748_736_000_000
    idx = 0
    snap_depth = min(50, max(1, rows // 8))

    for side_flag in (True, False):
        for d in range(1, snap_depth + 1):
            if idx >= rows:
                break
            ts[idx] = now_ms
            seq[idx] = idx + 1
            is_snapshot[idx] = True
            is_bid[idx] = side_flag
            price_ticks[idx] = mid_tick - d if side_flag else mid_tick + d
            qty_lots[idx] = common_lots[(idx + d) % len(common_lots)] * 4
            idx += 1

    r_off = rng.integers(1, 51, size=rows + 64).tolist()
    r_lot = rng.integers(0, len(common_lots), size=rows + 64).tolist()
    r_out = rng.integers(0, 200, size=rows + 64).tolist()  # ~0.5% outliers (1 in 200)
    r_act = rng.integers(0, 10, size=rows + 64).tolist()
    ri = 0
    injected_lo = False
    injected_hi = False

    while idx < rows:
        now_ms += 10
        if ri >= rows:
            ri = 0
        if r_act[ri] == 0:
            mid_tick = max(9_960, min(10_040, mid_tick + (1 if (ri & 1) == 0 else -1)))
        for side_flag in (True, False):
            n_upd = 1 + (r_lot[ri % len(r_lot)] % 4)
            offs = sorted({r_off[(ri + k) % len(r_off)] for k in range(n_upd)})
            ri += n_upd
            for off in offs:
                if idx >= rows:
                    break
                is_outlier = r_out[ri % len(r_out)] == 0
                if not injected_lo and side_flag and idx > snap_depth * 2 + 10:
                    is_outlier = True
                    injected_lo = True
                elif not injected_hi and (not side_flag) and idx > snap_depth * 2 + 20:
                    is_outlier = True
                    injected_hi = True

                if is_outlier:
                    p = 1 if side_flag else 99_999_999  # $0.01 or $999,999.99 (span ~ 10^8)
                else:
                    p = mid_tick - off if side_flag else mid_tick + off
                q = 0 if r_act[ri % len(r_act)] < 2 else common_lots[r_lot[ri % len(r_lot)]]
                ri += 1
                ts[idx] = now_ms
                seq[idx] = idx + 1
                is_bid[idx] = side_flag
                price_ticks[idx] = p
                qty_lots[idx] = q
                idx += 1

    return pa.table(
        {
            "ts": pa.array(ts, type=pa.int64()),
            "seq": pa.array(seq, type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot, type=pa.bool_()),
            "side": pa.array(np.where(is_bid, "bid", "ask"), type=pa.string()),
            "price": pa.array(_ticks_to_f64(np, price_ticks, 2), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots, 2), type=pa.float64()),
        }
    )


def gen_negative_spreads(rows: int) -> Any:
    """Scenario 5: 6-col calendar spread crossing zero (-12.50..+8.75) with occasional crossed BBO."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["negative_spreads"])

    ts = np.empty(rows, dtype=np.int64)
    seq = np.empty(rows, dtype=np.int64)
    is_snapshot = np.zeros(rows, dtype=np.bool_)
    is_bid = np.empty(rows, dtype=np.bool_)
    price_ticks = np.empty(rows, dtype=np.int64)
    qty_lots = np.empty(rows, dtype=np.int64)

    common_lots = (1, 2, 5, 10, 20, 50, 100)
    lo_tick, hi_tick = -1250, 875  # -12.50 .. +8.75 at 0.01 tick
    mid_tick = -200  # starts at -2.00 and walks across 0.00 to positive territory
    now_ms = 1_748_736_000_000
    idx = 0
    snap_depth = min(40, max(1, rows // 8))

    for side_flag in (True, False):
        for d in range(1, snap_depth + 1):
            if idx >= rows:
                break
            p = max(lo_tick, min(hi_tick, mid_tick - d if side_flag else mid_tick + d))
            ts[idx] = now_ms
            seq[idx] = idx + 1
            is_snapshot[idx] = True
            is_bid[idx] = side_flag
            price_ticks[idx] = p
            qty_lots[idx] = common_lots[(idx + d) % len(common_lots)] * 2
            idx += 1

    r_off = rng.integers(1, 35, size=rows + 64).tolist()
    r_lot = rng.integers(0, len(common_lots), size=rows + 64).tolist()
    r_act = rng.integers(0, 10, size=rows + 64).tolist()
    r_cross = rng.integers(0, 50, size=rows + 64).tolist()
    ri = 0
    frame_idx = 0
    target_phase = max(1, rows // 6)

    while idx < rows:
        now_ms += 15
        frame_idx += 1
        if ri >= rows:
            ri = 0
        # Smooth drift spanning -12.50 through 0.00 up to +8.75 and back
        phase_mid = int(-200 + 850 * math.sin(2.0 * math.pi * idx / max(1, target_phase * 2)))
        mid_tick = max(lo_tick + 40, min(hi_tick - 40, phase_mid))
        crossed = r_cross[frame_idx % len(r_cross)] == 0

        for side_flag in (True, False):
            n_upd = 1 + (r_lot[ri % len(r_lot)] % 4)
            offs = sorted({r_off[(ri + k) % len(r_off)] for k in range(n_upd)})
            ri += n_upd
            for j, off in enumerate(offs):
                if idx >= rows:
                    break
                if crossed and j == 0:
                    # Occasional crossed BBO (best bid > best ask by 1-2 ticks, including at 0.00)
                    p = mid_tick + 1 if side_flag else mid_tick - 1
                else:
                    p = mid_tick - off if side_flag else mid_tick + off
                p = max(lo_tick, min(hi_tick, p))
                q = 0 if r_act[ri % len(r_act)] < 2 else common_lots[r_lot[ri % len(r_lot)]]
                ri += 1
                ts[idx] = now_ms
                seq[idx] = idx + 1
                is_bid[idx] = side_flag
                price_ticks[idx] = p
                qty_lots[idx] = q
                idx += 1

    # Explicitly guarantee boundary ticks (-12.50, 0.00, +8.75) appear if rows >= 10
    if rows >= 10:
        price_ticks[rows - 3] = lo_tick
        price_ticks[rows - 2] = 0
        price_ticks[rows - 1] = hi_tick

    return pa.table(
        {
            "ts": pa.array(ts, type=pa.int64()),
            "seq": pa.array(seq, type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot, type=pa.bool_()),
            "side": pa.array(np.where(is_bid, "bid", "ask"), type=pa.string()),
            "price": pa.array(_ticks_to_f64(np, price_ticks, 2), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots, 0), type=pa.float64()),
        }
    )


def gen_extra_cme_okx_cols(rows: int) -> Any:
    """Scenario 6: 10-col CME/OKX schema with orders: int64, flags: uint32, venue_tag: string (nullable)."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["extra_cme_okx_cols"])

    ts = np.empty(rows, dtype=np.int64)
    cts = np.empty(rows, dtype=np.int64)
    seq = np.empty(rows, dtype=np.int64)
    is_snapshot = np.zeros(rows, dtype=np.bool_)
    is_bid = np.empty(rows, dtype=np.bool_)
    price_ticks = np.empty(rows, dtype=np.int64)
    qty_lots = np.empty(rows, dtype=np.int64)
    orders = np.empty(rows, dtype=np.int64)
    flags = np.empty(rows, dtype=np.uint32)
    venue_tag: list[str | None] = [None] * rows

    common_lots = (1, 2, 5, 10, 25, 50, 100, 200)
    flag_vals = (0, 1, 2, 4, 8, 3)
    tags = (None, None, None, None, None, None, "implied", "iceberg", "block", "auction")
    mid_tick = 200_000  # 5000.00 at 0.25 ticks (stored at scale 2, step 25)
    now_ms = 1_748_736_000_000
    idx = 0
    snap_depth = min(100, max(1, rows // 8))

    for side_flag in (True, False):
        for d in range(1, snap_depth + 1):
            if idx >= rows:
                break
            q = common_lots[(idx + d) % len(common_lots)]
            ts[idx] = now_ms
            cts[idx] = now_ms + 2
            seq[idx] = idx + 1
            is_snapshot[idx] = True
            is_bid[idx] = side_flag
            price_ticks[idx] = mid_tick - d * 25 if side_flag else mid_tick + d * 25
            qty_lots[idx] = q
            orders[idx] = max(1, min(25, q // 4 + 1))
            flags[idx] = 1
            venue_tag[idx] = None if (idx % 2 == 0) else "implied"
            idx += 1

    r_off = rng.integers(1, 45, size=rows + 64).tolist()
    r_lot = rng.integers(0, len(common_lots), size=rows + 64).tolist()
    r_act = rng.integers(0, 10, size=rows + 64).tolist()
    r_flg = rng.integers(0, len(flag_vals), size=rows + 64).tolist()
    r_tag = rng.integers(0, len(tags), size=rows + 64).tolist()
    r_ord = rng.integers(1, 20, size=rows + 64).tolist()
    ri = 0

    while idx < rows:
        now_ms += 5
        if ri >= rows:
            ri = 0
        if r_act[ri] == 0:
            mid_tick += 25 if (ri & 1) == 0 else -25
        for side_flag in (True, False):
            n_upd = 1 + (r_lot[ri % len(r_lot)] % 5)
            offs = sorted({r_off[(ri + k) % len(r_off)] for k in range(n_upd)})
            ri += n_upd
            for off in offs:
                if idx >= rows:
                    break
                q = 0 if r_act[ri % len(r_act)] < 2 else common_lots[r_lot[ri % len(r_lot)]]
                ts[idx] = now_ms
                cts[idx] = now_ms + 2 + (ri & 3)
                seq[idx] = idx + 1
                is_bid[idx] = side_flag
                price_ticks[idx] = mid_tick - off * 25 if side_flag else mid_tick + off * 25
                qty_lots[idx] = q
                orders[idx] = 0 if q == 0 else r_ord[ri % len(r_ord)]
                flags[idx] = flag_vals[r_flg[ri % len(r_flg)]]
                venue_tag[idx] = tags[r_tag[ri % len(r_tag)]]
                ri += 1
                idx += 1

    schema = pa.schema(
        [
            pa.field("ts", pa.int64(), nullable=False),
            pa.field("cts", pa.int64(), nullable=False),
            pa.field("seq", pa.int64(), nullable=False),
            pa.field("is_snapshot", pa.bool_(), nullable=False),
            pa.field("side", pa.string(), nullable=False),
            pa.field("price", pa.float64(), nullable=False),
            pa.field("qty", pa.float64(), nullable=False),
            pa.field("orders", pa.int64(), nullable=False),
            pa.field("flags", pa.uint32(), nullable=False),
            pa.field("venue_tag", pa.string(), nullable=True),
        ]
    )
    return pa.table(
        {
            "ts": pa.array(ts, type=pa.int64()),
            "cts": pa.array(cts, type=pa.int64()),
            "seq": pa.array(seq, type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot, type=pa.bool_()),
            "side": pa.array(np.where(is_bid, "bid", "ask"), type=pa.string()),
            "price": pa.array(_ticks_to_f64(np, price_ticks, 2), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots, 0), type=pa.float64()),
            "orders": pa.array(orders, type=pa.int64()),
            "flags": pa.array(flags, type=pa.uint32()),
            "venue_tag": pa.array(venue_tag, type=pa.string()),
        },
        schema=schema,
    )


def gen_seeded_book_seek_1pct(rows: int) -> tuple[Any, int]:
    """Scenario 7: min(rows*2, 1_048_576) rows across >=8 parts, 1 initial snapshot + deltas only."""
    np, pa, _, _ = _require_core_deps()
    rng = np.random.default_rng(SCENARIO_SEEDS["seeded_book_seek_1pct"])

    total_rows = min(rows * 2, 1_048_576)
    part_rows = min(max(1, rows // 8), max(1, total_rows // 8))

    ts = np.empty(total_rows, dtype=np.int64)
    cts = np.empty(total_rows, dtype=np.int64)
    u = np.empty(total_rows, dtype=np.int64)
    seq = np.empty(total_rows, dtype=np.int64)
    is_snapshot = np.zeros(total_rows, dtype=np.bool_)
    is_bid = np.empty(total_rows, dtype=np.bool_)
    price_ticks = np.empty(total_rows, dtype=np.int64)
    qty_lots = np.empty(total_rows, dtype=np.int64)

    common_lots = (10, 25, 50, 100, 250, 500, 1000, 2500)
    mid_tick = 500_000  # $5000.00 at $0.01 tick
    origin = mid_tick - 4096
    book_cap = 8192
    bid_qty = [0] * book_cap
    ask_qty = [0] * book_cap

    now_ms = 1_748_736_000_000
    update_id = 1
    idx = 0
    snap_depth = min(200, max(2, total_rows // 16))

    # Single initial snapshot at t=0
    for side_flag in (True, False):
        book = bid_qty if side_flag else ask_qty
        for d in range(1, snap_depth + 1):
            if idx >= total_rows:
                break
            p = mid_tick - d if side_flag else mid_tick + d
            q = common_lots[(idx + d) % len(common_lots)] * 5
            book[p - origin] = q
            ts[idx] = now_ms
            cts[idx] = now_ms - 3
            u[idx] = update_id
            seq[idx] = idx + 1
            is_snapshot[idx] = True
            is_bid[idx] = side_flag
            price_ticks[idx] = p
            qty_lots[idx] = q
            idx += 1

    r_off = rng.integers(1, 40, size=total_rows + 64).tolist()
    r_lot = rng.integers(0, len(common_lots), size=total_rows + 64).tolist()
    r_act = rng.integers(0, 12, size=total_rows + 64).tolist()
    ri = 0

    while idx < total_rows:
        now_ms += 10
        update_id += 1
        if ri >= total_rows:
            ri = 0
        # Gentle drift while keeping many resting levels from earlier parts alive
        if r_act[ri] == 0:
            mid_tick = max(origin + 400, min(origin + book_cap - 400, mid_tick + (1 if (ri & 1) == 0 else -1)))

        for side_flag in (True, False):
            book = bid_qty if side_flag else ask_qty
            n_upd = 1 + (r_lot[ri % len(r_lot)] % 4)
            offs = sorted({r_off[(ri + k) % len(r_off)] for k in range(n_upd)})
            ri += n_upd
            for off in offs:
                if idx >= total_rows:
                    break
                p = mid_tick - off if side_flag else mid_tick + off
                slot = p - origin
                act = r_act[ri % len(r_act)]
                lot = common_lots[r_lot[ri % len(r_lot)]]
                ri += 1
                if act < 3:
                    nxt = 0  # cancel (exposes deeper resting levels from earlier parts as BBO!)
                elif act < 7:
                    nxt = book[slot] + lot
                else:
                    nxt = lot * (1 + (act % 5))
                book[slot] = nxt
                ts[idx] = now_ms
                cts[idx] = now_ms - 3 - (ri & 3)
                u[idx] = update_id
                seq[idx] = idx + 1
                is_bid[idx] = side_flag
                price_ticks[idx] = p
                qty_lots[idx] = nxt
                idx += 1

    table = pa.table(
        {
            "ts": pa.array(ts, type=pa.int64()),
            "cts": pa.array(cts, type=pa.int64()),
            "u": pa.array(u, type=pa.int64()),
            "seq": pa.array(seq, type=pa.int64()),
            "is_snapshot": pa.array(is_snapshot, type=pa.bool_()),
            "side": pa.array(np.where(is_bid, "bid", "ask"), type=pa.string()),
            "price": pa.array(_ticks_to_f64(np, price_ticks, 2), type=pa.float64()),
            "qty": pa.array(_ticks_to_f64(np, qty_lots, 2), type=pa.float64()),
        }
    )
    return table, part_rows


# ---------------------------------------------------------------------------
# Arrow table helpers, bit-exact verifier, and naive full-prefix BBO engine
# ---------------------------------------------------------------------------


def read_arrow_table(path: Path, *, limit_rows: int | None = None) -> Any:
    _, pa, pa_ipc, pa_pq = _require_core_deps()
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        tbl = pa_pq.read_table(path)
    elif suffix in (".ipc", ".arrow", ".feather"):
        try:
            with pa.memory_map(str(path), "r") as source:
                tbl = pa_ipc.open_file(source).read_all()
        except pa.ArrowInvalid:
            with pa.memory_map(str(path), "r") as source:
                tbl = pa_ipc.open_stream(source).read_all()
    else:
        raise ValueError(f"Unsupported input file extension '{suffix}' for {path} (expected .ipc or .parquet)")
    if limit_rows is not None and limit_rows < tbl.num_rows:
        tbl = tbl.slice(0, limit_rows)
    return tbl


def write_uncompressed_ipc(table: Any, path: Path) -> int:
    _, pa, pa_ipc, _ = _require_core_deps()
    opts = pa_ipc.IpcWriteOptions(compression=None)
    with pa.OSFile(str(path), "wb") as sink:
        with pa_ipc.new_file(sink, table.schema, options=opts) as writer:
            writer.write_table(table)
    return path.stat().st_size


def _ts_column_as_int64(np: Any, pa: Any, col: Any) -> Any:
    arr = col.combine_chunks()
    if pa.types.is_timestamp(arr.type):
        arr = arr.cast(pa.int64())
    return arr.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def _detect_col(names: list[str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in names:
            return c
    return None


def prepare_dataset(
    name: str,
    table: Any,
    work_dir: Path,
    *,
    part_rows_override: int | None = None,
    is_seeded_seek_scenario: bool = False,
) -> DatasetSpec:
    np, pa, _, _ = _require_core_deps()
    ipc_path = work_dir / f"{name}.input.ipc"
    ipc_bytes = write_uncompressed_ipc(table, ipc_path)

    names = list(table.column_names)
    ts_col = _detect_col(names, ("ts", "timestamp"))
    side_col = _detect_col(names, ("side", "side_is_bid"))
    price_col = _detect_col(names, ("price",))
    qty_col = _detect_col(names, ("qty", "size", "amount"))
    symbol_col = _detect_col(names, ("symbol",))
    snapshot_col = _detect_col(names, ("is_snapshot",))

    if ts_col is None or side_col is None or price_col is None or qty_col is None:
        raise ValueError(
            f"Dataset '{name}' missing required L2 columns (found {names}; "
            "need ts/timestamp, side/side_is_bid, price, qty/size/amount)"
        )

    ts_i64 = _ts_column_as_int64(np, pa, table[ts_col])
    min_ts = int(ts_i64.min())
    max_ts = int(ts_i64.max())
    span = max_ts - min_ts
    lo_ts = min_ts + span // 2
    hi_ts = lo_ts + max(1, span // 100)
    mask = (ts_i64 >= lo_ts) & (ts_i64 <= hi_ts)
    slice_rows = int(np.count_nonzero(mask))
    if slice_rows == 0 and table.num_rows > 0:
        # Fallback to exact 50%..51% row-index timestamps if timestamps are sparse/clustered.
        i0 = table.num_rows // 2
        i1 = min(table.num_rows - 1, max(i0, i0 + max(1, table.num_rows // 100)))
        lo_ts = int(ts_i64[i0])
        hi_ts = int(ts_i64[i1])
        if lo_ts > hi_ts:
            lo_ts, hi_ts = hi_ts, lo_ts
        slice_rows = int(np.count_nonzero((ts_i64 >= lo_ts) & (ts_i64 <= hi_ts)))

    symbol_target: str | None = None
    symbol_rows: int | None = None
    if symbol_col is not None:
        sym_arr = table[symbol_col].combine_chunks()
        if pa.types.is_string_view(sym_arr.type) or pa.types.is_large_string(sym_arr.type):
            sym_arr = sym_arr.cast(pa.string())
        sym_list = sym_arr.to_pylist()
        if MULTI_SYMBOL_TARGET in sym_list:
            symbol_target = MULTI_SYMBOL_TARGET
        else:
            # Pick a representative non-null symbol
            for val in sym_list:
                if val is not None:
                    symbol_target = str(val)
                    break
        if symbol_target is not None:
            symbol_rows = sum(1 for v in sym_list if v == symbol_target)

    price_arr = table[price_col].combine_chunks()
    has_negative_prices = False
    if pa.types.is_floating(price_arr.type) or pa.types.is_signed_integer(price_arr.type):
        p_np = price_arr.to_numpy(zero_copy_only=False)
        has_negative_prices = bool(np.any(p_np < 0))
    elif pa.types.is_decimal(price_arr.type):
        has_negative_prices = any(v is not None and v < 0 for v in price_arr.to_pylist())

    has_nulls = any(table[c].null_count > 0 for c in names)
    known_core = {
        "ts",
        "timestamp",
        "cts",
        "local_timestamp",
        "receipt_timestamp",
        "u",
        "update_id",
        "seq",
        "sequence_number",
        "is_snapshot",
        "side",
        "side_is_bid",
        "price",
        "qty",
        "size",
        "amount",
    }
    extra_non_string_cols = False
    for field in table.schema:
        if field.name not in known_core and not (
            pa.types.is_string(field.type)
            or pa.types.is_large_string(field.type)
            or pa.types.is_string_view(field.type)
        ):
            extra_non_string_cols = True
            break

    return DatasetSpec(
        name=name,
        ipc_path=ipc_path,
        rows=table.num_rows,
        cols=table.num_columns,
        ipc_bytes=ipc_bytes,
        schema_desc=[(f.name, str(f.type), f.nullable) for f in table.schema],
        ts_col=ts_col,
        side_col=side_col,
        price_col=price_col,
        qty_col=qty_col,
        symbol_col=symbol_col,
        snapshot_col=snapshot_col,
        min_ts=min_ts,
        max_ts=max_ts,
        slice_lo_ts=lo_ts,
        slice_hi_ts=hi_ts,
        slice_1pct_rows=slice_rows,
        symbol_target=symbol_target,
        symbol_rows=symbol_rows,
        part_rows_override=part_rows_override,
        is_seeded_seek_scenario=is_seeded_seek_scenario,
        has_negative_prices=has_negative_prices,
        has_nulls=has_nulls,
        extra_non_string_cols=extra_non_string_cols,
    )


def _is_string_family(pa: Any, dtype: Any) -> bool:
    return bool(
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_string_view(dtype)
    )


def verify_tables_exact(expected: Any, actual: Any, *, context: str = "roundtrip") -> list[str]:
    """Verify exact lossless equality: row count, schema compatibility, IEEE-754 f64 bits, nulls."""
    np, pa, _, _ = _require_core_deps()
    notes: list[str] = []

    if actual.num_rows != expected.num_rows:
        raise VerificationError(
            f"[{context}] row count mismatch: actual={actual.num_rows} != expected={expected.num_rows}"
        )
    if actual.column_names != expected.column_names:
        raise VerificationError(
            f"[{context}] column names mismatch: actual={actual.column_names} != expected={expected.column_names}"
        )

    for col_name in expected.column_names:
        exp_arr = expected[col_name].combine_chunks()
        act_arr = actual[col_name].combine_chunks()
        exp_t = exp_arr.type
        act_t = act_arr.type

        if exp_t != act_t:
            if _is_string_family(pa, exp_t) and _is_string_family(pa, act_t):
                notes.append(f"{col_name}:{exp_t}->{act_t}")
            else:
                raise VerificationError(
                    f"[{context}] type mismatch on '{col_name}': actual={act_t} != expected={exp_t}"
                )

        if act_arr.null_count != exp_arr.null_count:
            raise VerificationError(
                f"[{context}] null_count mismatch on '{col_name}': actual={act_arr.null_count} != expected={exp_arr.null_count}"
            )

        if exp_arr.null_count > 0:
            exp_nulls = exp_arr.is_null().to_numpy(zero_copy_only=False)
            act_nulls = act_arr.is_null().to_numpy(zero_copy_only=False)
            if not np.array_equal(exp_nulls, act_nulls):
                raise VerificationError(f"[{context}] null bitmap mismatch on '{col_name}'")

        if exp_arr.null_count == len(exp_arr):
            continue

        if pa.types.is_float64(exp_t):
            valid_mask = ~exp_arr.is_null().to_numpy(zero_copy_only=False) if exp_arr.null_count else None
            e_np = exp_arr.to_numpy(zero_copy_only=False)
            a_np = act_arr.to_numpy(zero_copy_only=False)
            if valid_mask is not None:
                e_bits = np.asarray(e_np[valid_mask], dtype=np.float64).view(np.uint64)
                a_bits = np.asarray(a_np[valid_mask], dtype=np.float64).view(np.uint64)
            else:
                e_bits = np.asarray(e_np, dtype=np.float64).view(np.uint64)
                a_bits = np.asarray(a_np, dtype=np.float64).view(np.uint64)
            if not np.array_equal(e_bits, a_bits):
                diff_idx = int(np.flatnonzero(e_bits != a_bits)[0])
                raise VerificationError(
                    f"[{context}] Float64 IEEE-754 bit mismatch on '{col_name}' at index {diff_idx}: "
                    f"actual=0x{int(a_bits[diff_idx]):016x} != expected=0x{int(e_bits[diff_idx]):016x}"
                )
        elif pa.types.is_float32(exp_t):
            valid_mask = ~exp_arr.is_null().to_numpy(zero_copy_only=False) if exp_arr.null_count else None
            e_np = exp_arr.to_numpy(zero_copy_only=False)
            a_np = act_arr.to_numpy(zero_copy_only=False)
            if valid_mask is not None:
                e_bits = np.asarray(e_np[valid_mask], dtype=np.float32).view(np.uint32)
                a_bits = np.asarray(a_np[valid_mask], dtype=np.float32).view(np.uint32)
            else:
                e_bits = np.asarray(e_np, dtype=np.float32).view(np.uint32)
                a_bits = np.asarray(a_np, dtype=np.float32).view(np.uint32)
            if not np.array_equal(e_bits, a_bits):
                raise VerificationError(f"[{context}] Float32 IEEE-754 bit mismatch on '{col_name}'")
        elif _is_string_family(pa, exp_t):
            e_norm = exp_arr.cast(pa.large_string()) if not pa.types.is_large_string(exp_t) else exp_arr
            a_norm = act_arr.cast(pa.large_string()) if not pa.types.is_large_string(act_t) else act_arr
            if not e_norm.equals(a_norm):
                raise VerificationError(f"[{context}] string value mismatch on '{col_name}'")
        else:
            if not exp_arr.equals(act_arr):
                raise VerificationError(f"[{context}] value mismatch on '{col_name}' ({exp_t})")

    return notes


def filter_table_time_range(table: Any, ts_col: str, lo_ts: int, hi_ts: int) -> Any:
    np, pa, _, _ = _require_core_deps()
    ts_i64 = _ts_column_as_int64(np, pa, table[ts_col])
    mask = pa.array((ts_i64 >= lo_ts) & (ts_i64 <= hi_ts))
    return table.filter(mask)


def filter_table_symbol(table: Any, symbol_col: str, target_symbol: str) -> Any:
    _, pa, _, _ = _require_core_deps()
    import pyarrow.compute as pc

    col = table[symbol_col].combine_chunks()
    if not pa.types.is_string(col.type):
        col = col.cast(pa.string())
    return table.filter(pc.equal(col, target_symbol))


def compute_reference_book_bbo(table: Any, spec: DatasetSpec) -> dict[str, Any]:
    """Replay L2 stream from row 0 through spec.slice_hi_ts for exact seed + BBO ground truth."""
    np, pa, _, _ = _require_core_deps()

    ts_arr = _ts_column_as_int64(np, pa, table[spec.ts_col]).tolist()
    if spec.side_col == "side_is_bid":
        bid_arr = table[spec.side_col].combine_chunks().to_pylist()
    else:
        side_s = table[spec.side_col].combine_chunks().to_pylist()
        bid_arr = [s == "bid" for s in side_s]
    px_arr = table[spec.price_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    qty_arr = table[spec.qty_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    snap_arr = (
        table[spec.snapshot_col].combine_chunks().to_pylist()
        if spec.snapshot_col is not None
        else [False] * len(ts_arr)
    )

    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    seed_before_lo: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None
    window_bbo: list[tuple[int, float | None, float | None, float | None, float | None]] = []

    n = len(ts_arr)
    i = 0
    while i < n:
        cur_ts = ts_arr[i]
        cur_snap = bool(snap_arr[i])
        if cur_ts > spec.slice_hi_ts:
            break
        if seed_before_lo is None and cur_ts >= spec.slice_lo_ts:
            seed_before_lo = (
                sorted(bids.items(), key=lambda kv: kv[0], reverse=True),
                sorted(asks.items(), key=lambda kv: kv[0]),
            )
        if cur_snap:
            bids.clear()
            asks.clear()
        j = i
        while j < n and ts_arr[j] == cur_ts and bool(snap_arr[j]) == cur_snap:
            px = px_arr[j]
            q = qty_arr[j]
            book = bids if bid_arr[j] else asks
            if q == 0.0:
                book.pop(px, None)
            else:
                book[px] = q
            j += 1
        if spec.slice_lo_ts <= cur_ts <= spec.slice_hi_ts:
            if bids:
                bb_px = max(bids)
                bb_q = bids[bb_px]
            else:
                bb_px, bb_q = None, None
            if asks:
                ba_px = min(asks)
                ba_q = asks[ba_px]
            else:
                ba_px, ba_q = None, None
            window_bbo.append((cur_ts, bb_px, bb_q, ba_px, ba_q))
        i = j

    if seed_before_lo is None:
        seed_before_lo = (
            sorted(bids.items(), key=lambda kv: kv[0], reverse=True),
            sorted(asks.items(), key=lambda kv: kv[0]),
        )

    return {
        "seed_before_lo": seed_before_lo,
        "window_bbo": window_bbo,
    }


def compute_reference_book_at_row(
    table: Any,
    spec: DatasetSpec,
    stop_row: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Compute exact resting L2 book state strictly before `stop_row`."""
    np, pa, _, _ = _require_core_deps()
    ts_arr = _ts_column_as_int64(np, pa, table[spec.ts_col])
    side_col = table[spec.side_col].combine_chunks()
    if spec.side_col == "side_is_bid":
        is_bid_arr = side_col.to_numpy(zero_copy_only=False).astype(np.bool_)
    else:
        is_bid_arr = np.asarray([s == "bid" for s in side_col.to_pylist()], dtype=np.bool_)
    price_arr = table[spec.price_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64)
    qty_arr = table[spec.qty_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64)
    snap_arr = (
        table[spec.snapshot_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.bool_)
        if spec.snapshot_col
        else None
    )
    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    n = min(stop_row, table.num_rows)
    last_snap_ts: int | None = None
    for idx in range(n):
        t = int(ts_arr[idx])
        if snap_arr is not None and bool(snap_arr[idx]):
            if last_snap_ts != t:
                bids.clear()
                asks.clear()
            last_snap_ts = t
        else:
            last_snap_ts = None
        px = float(price_arr[idx])
        qt = float(qty_arr[idx])
        book = bids if bool(is_bid_arr[idx]) else asks
        if qt == 0.0:
            book.pop(px, None)
        else:
            book[px] = qt
    return (
        sorted(bids.items(), key=lambda kv: kv[0], reverse=True),
        sorted(asks.items(), key=lambda kv: kv[0]),
    )


def _f64_bits_equal(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if math.isnan(a) and math.isnan(b):
        return True
    return struct.pack("<d", float(a)) == struct.pack("<d", float(b))


def verify_bbo_records(
    reference_bbo: list[tuple[int, float | None, float | None, float | None, float | None]],
    actual_rows: list[tuple[int, float | None, float | None, float | None, float | None]],
) -> None:
    # Per-event BBO streams (e.g. `lobz bbo` / `lobz.bbo()`) emit one row per
    # level update; collapse consecutive rows sharing the same `ts` to the
    # end-of-frame state to match `build_reference_bbo` (and per-frame streams).
    if len(actual_rows) > len(reference_bbo) and actual_rows:
        collapsed: list[tuple[int, float | None, float | None, float | None, float | None]] = []
        for row in actual_rows:
            if collapsed and collapsed[-1][0] == row[0]:
                collapsed[-1] = row
            else:
                collapsed.append(row)
        actual_rows = collapsed
    if len(actual_rows) != len(reference_bbo):
        raise VerificationError(
            f"[bbo_seek] frame count mismatch: actual={len(actual_rows)} != expected={len(reference_bbo)}"
        )
    for idx, (exp, act) in enumerate(zip(reference_bbo, actual_rows)):
        if exp[0] != act[0]:
            raise VerificationError(f"[bbo_seek] ts mismatch at frame {idx}: {act[0]} != {exp[0]}")
        for f_idx, label in ((1, "best_bid_px"), (2, "best_bid_qty"), (3, "best_ask_px"), (4, "best_ask_qty")):
            if not _f64_bits_equal(exp[f_idx], act[f_idx]):
                raise VerificationError(
                    f"[bbo_seek] {label} mismatch at frame {idx} (ts={exp[0]}): actual={act[f_idx]!r} != expected={exp[f_idx]!r}"
                )


def _extract_bbo_rows_from_arrow(table: Any) -> list[tuple[int, float | None, float | None, float | None, float | None]]:
    np, pa, _, _ = _require_core_deps()
    names = list(table.column_names)
    ts_c = _detect_col(names, ("ts", "timestamp"))
    bb_p = _detect_col(names, ("bid_price", "best_bid", "best_bid_price", "bid_px"))
    bb_q = _detect_col(names, ("bid_qty", "best_bid_qty", "bid_size", "best_bid_size"))
    ba_p = _detect_col(names, ("ask_price", "best_ask", "best_ask_price", "ask_px"))
    ba_q = _detect_col(names, ("ask_qty", "best_ask_qty", "ask_size", "best_ask_size"))
    if ts_c is None or bb_p is None or ba_p is None:
        raise VerificationError(f"[bbo_seek] unrecognized BBO Arrow schema: {names}")
    ts_vals = _ts_column_as_int64(np, pa, table[ts_c]).tolist()
    bb_p_vals = table[bb_p].combine_chunks().to_pylist()
    bb_q_vals = table[bb_q].combine_chunks().to_pylist() if bb_q else [None] * len(ts_vals)
    ba_p_vals = table[ba_p].combine_chunks().to_pylist()
    ba_q_vals = table[ba_q].combine_chunks().to_pylist() if ba_q else [None] * len(ts_vals)
    return list(zip(ts_vals, bb_p_vals, bb_q_vals, ba_p_vals, ba_q_vals))


def verify_seed_levels(
    reference_seed: tuple[list[tuple[float, float]], list[tuple[float, float]]],
    actual_bids: list[tuple[float, float]],
    actual_asks: list[tuple[float, float]],
) -> None:
    exp_bids, exp_asks = reference_seed
    got_bids = sorted([(float(p), float(q)) for p, q in actual_bids if float(q) != 0.0], key=lambda kv: kv[0], reverse=True)
    got_asks = sorted([(float(p), float(q)) for p, q in actual_asks if float(q) != 0.0], key=lambda kv: kv[0])
    if len(got_bids) != len(exp_bids) or len(got_asks) != len(exp_asks):
        raise VerificationError(
            f"[seed_seek] resting level count mismatch: "
            f"actual=({len(got_bids)} bids, {len(got_asks)} asks) != "
            f"expected=({len(exp_bids)} bids, {len(exp_asks)} asks)"
        )
    for side_name, exp_lvls, got_lvls in (("bid", exp_bids, got_bids), ("ask", exp_asks, got_asks)):
        for idx, ((ep, eq), (ap, aq)) in enumerate(zip(exp_lvls, got_lvls)):
            if not (_f64_bits_equal(ep, ap) and _f64_bits_equal(eq, aq)):
                raise VerificationError(
                    f"[seed_seek] {side_name} level {idx} mismatch: actual=({ap!r}, {aq!r}) != expected=({ep!r}, {eq!r})"
                )


def _extract_seed_levels_from_arrow(table: Any) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    np, _, _, _ = _require_core_deps()
    names = list(table.column_names)
    side_c = _detect_col(names, ("side", "side_is_bid"))
    px_c = _detect_col(names, ("price",))
    qty_c = _detect_col(names, ("qty", "size", "amount"))
    if side_c is None or px_c is None or qty_c is None:
        raise VerificationError(f"[seed_seek] unrecognized seed Arrow schema: {names}")
    sides = table[side_c].combine_chunks().to_pylist()
    pxs = table[px_c].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    qtys = table[qty_c].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for s, p, q in zip(sides, pxs, qtys):
        is_b = bool(s) if side_c == "side_is_bid" else (str(s) == "bid")
        if is_b:
            bids.append((p, q))
        else:
            asks.append((p, q))
    return bids, asks


# ---------------------------------------------------------------------------
# Self-contained lossless Python pcodec container (fallback if no pco-bench)
# ---------------------------------------------------------------------------


def _pcodec_py_pack(table: Any, out_path: Path, part_rows: int) -> None:
    np, pa, _, _ = _require_core_deps()
    import pcodec  # type: ignore[import-not-found]

    schema_bytes = table.schema.serialize().to_pybytes()
    header: dict[str, Any] = {
        "rows": table.num_rows,
        "part_rows": part_rows,
        "schema_len": len(schema_bytes),
        "parts": [],
    }
    payloads: list[bytes] = []

    for start in range(0, table.num_rows, part_rows):
        chunk = table.slice(start, min(part_rows, table.num_rows - start))
        part_meta: list[dict[str, Any]] = []
        for field in chunk.schema:
            arr = chunk[field.name].combine_chunks()
            null_bytes = b""
            if arr.null_count > 0:
                null_mask = arr.is_null().to_numpy(zero_copy_only=False)
                null_bytes = zlib.compress(np.packbits(null_mask).tobytes(), level=6)
                payloads.append(null_bytes)
            dtype = arr.type
            if pa.types.is_timestamp(dtype):
                arr_i64 = arr.cast(pa.int64())
                if arr_i64.null_count > 0:
                    arr_i64 = arr_i64.fill_null(0)
                raw = arr_i64.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                comp = bytes(pcodec.standalone.simple_compress(np.ascontiguousarray(raw), pcodec.ChunkConfig()))
                kind = "pco_ts"
            elif pa.types.is_integer(dtype) or pa.types.is_floating(dtype):
                arr_filled = arr
                if arr.null_count > 0:
                    arr_filled = arr.fill_null(0.0 if pa.types.is_floating(dtype) else 0)
                raw = arr_filled.to_numpy(zero_copy_only=False)
                if raw.dtype == np.int8 or raw.dtype == np.uint8:
                    comp = zlib.compress(raw.tobytes(), level=6)
                    kind = "zlib_raw"
                else:
                    comp = bytes(pcodec.standalone.simple_compress(np.ascontiguousarray(raw), pcodec.ChunkConfig()))
                    kind = "pco_num"
            elif pa.types.is_boolean(dtype):
                arr_filled = arr.fill_null(False) if arr.null_count > 0 else arr
                raw = arr_filled.to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
                comp = zlib.compress(np.packbits(raw).tobytes(), level=6)
                kind = "zlib_bool"
            elif _is_string_family(pa, dtype):
                vals = arr.cast(pa.string()).to_pylist()
                comp = zlib.compress(json.dumps(vals, separators=(",", ":")).encode("utf-8"), level=6)
                kind = "zlib_str"
            else:
                # Fallback via IPC single-column buffer
                sink = pa.BufferOutputStream()
                sub = pa.table({field.name: arr})
                with pa.ipc.new_stream(sink, sub.schema) as w:
                    w.write_table(sub)
                comp = zlib.compress(sink.getvalue().to_pybytes(), level=6)
                kind = "zlib_ipc"
            payloads.append(comp)
            part_meta.append(
                {
                    "name": field.name,
                    "kind": kind,
                    "len": len(comp),
                    "null_len": len(null_bytes),
                }
            )
        header["parts"].append({"rows": chunk.num_rows, "cols": part_meta})

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(b"PCOC")
        f.write(struct.pack("<II", len(hdr_bytes), len(schema_bytes)))
        f.write(hdr_bytes)
        f.write(schema_bytes)
        for p in payloads:
            f.write(p)


def _pcodec_py_unpack(in_path: Path) -> Any:
    np, pa, _, _ = _require_core_deps()
    import pcodec  # type: ignore[import-not-found]

    data = in_path.read_bytes()
    if data[:4] != b"PCOC":
        raise ValueError("Invalid PCOC container magic")
    hdr_len, schema_len = struct.unpack("<II", data[4:12])
    pos = 12
    header = json.loads(data[pos : pos + hdr_len].decode("utf-8"))
    pos += hdr_len
    schema = pa.ipc.read_schema(pa.py_buffer(data[pos : pos + schema_len]))
    pos += schema_len

    tables = []
    for part in header["parts"]:
        n_rows = int(part["rows"])
        arrays = []
        for field, cmeta in zip(schema, part["cols"]):
            null_mask = None
            if cmeta["null_len"] > 0:
                nb = zlib.decompress(data[pos : pos + cmeta["null_len"]])
                pos += cmeta["null_len"]
                null_mask = np.unpackbits(np.frombuffer(nb, dtype=np.uint8))[:n_rows].astype(bool)
            cb = data[pos : pos + cmeta["len"]]
            pos += cmeta["len"]
            kind = cmeta["kind"]
            dtype = field.type
            if kind == "pco_ts":
                arr_np = pcodec.standalone.simple_decompress(cb)
                arr = pa.array(arr_np, type=pa.int64(), mask=null_mask).cast(dtype)
            elif kind == "pco_num":
                arr_np = pcodec.standalone.simple_decompress(cb)
                arr = pa.array(arr_np, type=dtype, mask=null_mask)
            elif kind == "zlib_raw":
                np_dt = dtype.to_pandas_dtype()
                arr_np = np.frombuffer(zlib.decompress(cb), dtype=np_dt, count=n_rows)
                arr = pa.array(arr_np, type=dtype, mask=null_mask)
            elif kind == "zlib_bool":
                bits = np.unpackbits(np.frombuffer(zlib.decompress(cb), dtype=np.uint8))[:n_rows].astype(bool)
                arr = pa.array(bits, type=pa.bool_(), mask=null_mask)
            elif kind == "zlib_str":
                vals = json.loads(zlib.decompress(cb).decode("utf-8"))
                arr = pa.array(vals, type=dtype)
            else:
                raw_ipc = zlib.decompress(cb)
                sub = pa.ipc.open_stream(pa.py_buffer(raw_ipc)).read_all()
                arr = sub.column(0).combine_chunks()
            arrays.append(arr)
        tables.append(pa.Table.from_arrays(arrays, schema=schema))

    return pa.concat_tables(tables) if len(tables) > 1 else (tables[0] if tables else pa.Table.from_pylist([], schema=schema))


# ---------------------------------------------------------------------------
# Isolated worker entrypoint (invoked via `--_worker-spec <json>`)
# ---------------------------------------------------------------------------


def _run_worker(spec_path: Path) -> int:
    req = json.loads(spec_path.read_text(encoding="utf-8"))
    res_path = Path(req["result_path"])
    codec: str = req["codec"]
    op: str = req["op"]
    workers: int = int(req.get("workers", 1))
    part_rows: int = int(req.get("part_rows", 524_288))

    try:
        np, pa, pa_ipc, pa_pq = _require_core_deps()
        pa.set_cpu_count(workers)
        pa.set_io_thread_count(workers)

        extra: dict[str, Any] = {}

        if codec in ("parquet_zstd3", "parquet_zstd12", "parquet_zstd19"):
            lvl = int(codec.replace("parquet_zstd", ""))
            if op == "pack":
                t0 = time.perf_counter()
                tbl = read_arrow_table(Path(req["input"]))
                pa_pq.write_table(
                    tbl,
                    req["output"],
                    compression="zstd",
                    compression_level=lvl,
                    row_group_size=part_rows,
                    use_dictionary=True,
                    write_statistics=True,
                )
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                t0 = time.perf_counter()
                tbl = pa_pq.read_table(req["input"], use_threads=(workers > 1))
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_ts":
                ts_col = req["ts_col"]
                lo_i64 = int(req["from_ts"])
                hi_i64 = int(req["to_ts"])
                ts_type_str = req.get("ts_type", "int64")
                lo_val: Any = lo_i64
                hi_val: Any = hi_i64
                if ts_type_str.startswith("timestamp["):
                    unit = ts_type_str.split("[", 1)[1].split(",", 1)[0].split("]", 1)[0]
                    scale_div = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[unit]
                    if "tz=" in ts_type_str:
                        lo_val = datetime.fromtimestamp(lo_i64 / scale_div, tz=timezone.utc)
                        hi_val = datetime.fromtimestamp(hi_i64 / scale_div, tz=timezone.utc)
                    else:
                        lo_val = datetime.fromtimestamp(lo_i64 / scale_div, tz=timezone.utc).replace(tzinfo=None)
                        hi_val = datetime.fromtimestamp(hi_i64 / scale_div, tz=timezone.utc).replace(tzinfo=None)
                t0 = time.perf_counter()
                try:
                    tbl = pa_pq.read_table(
                        req["input"],
                        filters=[(ts_col, ">=", lo_val), (ts_col, "<=", hi_val)],
                        use_threads=(workers > 1),
                    )
                except Exception:  # noqa: BLE001
                    full = pa_pq.read_table(req["input"], use_threads=(workers > 1))
                    tbl = filter_table_time_range(full, ts_col, lo_i64, hi_i64)
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_sym":
                sym_col = req["symbol_col"]
                sym_val = req["symbol"]
                t0 = time.perf_counter()
                tbl = pa_pq.read_table(
                    req["input"],
                    filters=[(sym_col, "=", sym_val)],
                    use_threads=(workers > 1),
                )
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec == "lobz_py":
            import lobz as lobz_mod  # type: ignore[import-not-found]

            if op == "pack":
                # Preload Arrow table into memory to time zero-copy Arrow PyCapsule pack
                tbl = read_arrow_table(Path(req["input"]))
                pack_kwargs: dict[str, Any] = {
                    "rows": part_rows,
                    "workers": workers,
                    "max_bytes": int(req.get("max_bytes", 134_217_728)),
                }
                if req.get("use_seed"):
                    sig = inspect.signature(lobz_mod.pack)
                    if "seed" in sig.parameters:
                        pack_kwargs["seed"] = True
                t0 = time.perf_counter()
                lobz_mod.pack(tbl, req["output"], **pack_kwargs)
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                read_rows = max(2_097_152, part_rows)
                max_bytes = int(req.get("max_bytes", 134_217_728))
                t0 = time.perf_counter()
                stream = lobz_mod.scan(req["input"], workers=workers, rows=read_rows, max_bytes=max_bytes)
                tbl = pa.RecordBatchReader.from_stream(stream).read_all()
                elapsed = time.perf_counter() - t0
                if req.get("output"):
                    write_uncompressed_ipc(tbl, Path(req["output"]))
            elif op == "slice_ts":
                read_rows = max(2_097_152, part_rows)
                max_bytes = int(req.get("max_bytes", 134_217_728))
                t0 = time.perf_counter()
                stream = lobz_mod.scan(
                    req["input"],
                    from_ts=int(req["from_ts"]),
                    to_ts=int(req["to_ts"]),
                    workers=workers,
                    rows=read_rows,
                    max_bytes=max_bytes,
                )
                tbl = pa.RecordBatchReader.from_stream(stream).read_all()
                elapsed = time.perf_counter() - t0
                if req.get("output"):
                    write_uncompressed_ipc(tbl, Path(req["output"]))
            elif op == "slice_sym":
                read_rows = max(2_097_152, part_rows)
                max_bytes = int(req.get("max_bytes", 134_217_728))
                t0 = time.perf_counter()
                stream = lobz_mod.scan(
                    req["input"],
                    symbol=req["symbol"],
                    workers=workers,
                    rows=read_rows,
                    max_bytes=max_bytes,
                )
                tbl = pa.RecordBatchReader.from_stream(stream).read_all()
                elapsed = time.perf_counter() - t0
                if req.get("output"):
                    write_uncompressed_ipc(tbl, Path(req["output"]))
            elif op == "bbo_seek":
                bbo_fn = getattr(lobz_mod, "bbo", None)
                if not callable(bbo_fn):
                    raise UnsupportedScenarioError("lobz Python module does not expose lobz.bbo()")
                sig = inspect.signature(bbo_fn)
                kw: dict[str, Any] = {}
                if "from_ts" in sig.parameters:
                    kw["from_ts"] = int(req["from_ts"])
                if "to_ts" in sig.parameters:
                    kw["to_ts"] = int(req["to_ts"])
                if "workers" in sig.parameters:
                    kw["workers"] = workers
                t0 = time.perf_counter()
                res = bbo_fn(req["input"], **kw)
                if hasattr(res, "__arrow_c_stream__"):
                    bbo_tbl = pa.RecordBatchReader.from_stream(res).read_all()
                    elapsed = time.perf_counter() - t0
                    if req.get("output"):
                        write_uncompressed_ipc(bbo_tbl, Path(req["output"]))
                    extra["bbo_format"] = "arrow"
                else:
                    elapsed = time.perf_counter() - t0
                    extra["bbo_format"] = "json"
                    extra["bbo_rows"] = res
            elif op == "seed_seek":
                seed_fn = getattr(lobz_mod, "seed", None)
                if not callable(seed_fn):
                    raise UnsupportedScenarioError("lobz Python module does not expose lobz.seed()")
                sig = inspect.signature(seed_fn)
                kw = {}
                for ts_param in ("ts", "at_ts", "from_ts"):
                    if ts_param in sig.parameters:
                        kw[ts_param] = int(req["from_ts"])
                        break
                t0 = time.perf_counter()
                res = seed_fn(req["input"], **kw)
                if hasattr(res, "__arrow_c_stream__"):
                    seed_tbl = pa.RecordBatchReader.from_stream(res).read_all()
                    elapsed = time.perf_counter() - t0
                    if req.get("output"):
                        write_uncompressed_ipc(seed_tbl, Path(req["output"]))
                    extra["seed_format"] = "arrow"
                else:
                    elapsed = time.perf_counter() - t0
                    extra["seed_format"] = "json"
                    extra["seed_obj"] = res
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec in ("vortex", "vortex_compact"):
            import vortex  # type: ignore[import-not-found]

            if op == "pack":
                t0 = time.perf_counter()
                tbl = read_arrow_table(Path(req["input"]))
                if codec == "vortex_compact":
                    if hasattr(vortex, "io") and hasattr(vortex.io, "VortexWriteOptions"):
                        vortex.io.VortexWriteOptions.compact().write_path(tbl, req["output"])
                    elif hasattr(vortex, "io") and hasattr(vortex.io, "write"):
                        vortex.io.write(vortex.array(tbl), req["output"], compact=True)
                    else:
                        raise UnsupportedScenarioError("installed vortex-data version lacks compact write API")
                else:
                    if hasattr(vortex, "io") and hasattr(vortex.io, "write"):
                        vortex.io.write(vortex.array(tbl), req["output"])
                    elif hasattr(vortex, "file") and hasattr(vortex.file, "write"):
                        vortex.file.write(tbl, req["output"])
                    else:
                        raise UnsupportedScenarioError("installed vortex-data version lacks write API")
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                t0 = time.perf_counter()
                vf = vortex.open(req["input"])
                tbl = vf.to_arrow().read_all()
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_ts":
                ts_col = req["ts_col"]
                lo_i64 = int(req["from_ts"])
                hi_i64 = int(req["to_ts"])
                t0 = time.perf_counter()
                vf = vortex.open(req["input"])
                tbl = None
                try:
                    import vortex.expr as ve  # type: ignore[import-not-found]

                    if not req.get("ts_type", "int64").startswith("timestamp["):
                        expr = (ve.column(ts_col) >= lo_i64) & (ve.column(ts_col) <= hi_i64)
                        tbl = vf.to_arrow(expr=expr).read_all()
                except Exception:  # noqa: BLE001
                    tbl = None
                if tbl is None:
                    full = vf.to_arrow().read_all()
                    tbl = filter_table_time_range(full, ts_col, lo_i64, hi_i64)
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_sym":
                sym_col = req["symbol_col"]
                sym_val = req["symbol"]
                t0 = time.perf_counter()
                vf = vortex.open(req["input"])
                tbl = None
                try:
                    import vortex.expr as ve  # type: ignore[import-not-found]

                    expr = ve.column(sym_col) == sym_val
                    tbl = vf.to_arrow(expr=expr).read_all()
                except Exception:  # noqa: BLE001
                    tbl = None
                if tbl is None:
                    full = vf.to_arrow().read_all()
                    tbl = filter_table_symbol(full, sym_col, sym_val)
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec == "pcodec":
            if op == "pack":
                t0 = time.perf_counter()
                tbl = read_arrow_table(Path(req["input"]))
                _pcodec_py_pack(tbl, Path(req["output"]), part_rows)
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                t0 = time.perf_counter()
                tbl = _pcodec_py_unpack(Path(req["input"]))
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec == "tparquet":
            import tparquet  # type: ignore[import-not-found]

            if op == "pack":
                t0 = time.perf_counter()
                tbl = read_arrow_table(Path(req["input"]))
                write_fn = getattr(tparquet, "write_table", None) or getattr(tparquet, "write", None)
                if not callable(write_fn):
                    raise UnsupportedScenarioError("tparquet module does not expose write_table/write")
                write_fn(tbl, req["output"])
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                t0 = time.perf_counter()
                read_fn = getattr(tparquet, "read_table", None) or getattr(tparquet, "read", None)
                if not callable(read_fn):
                    raise UnsupportedScenarioError("tparquet module does not expose read_table/read")
                tbl = read_fn(req["input"])
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec == "aura":
            import aura  # type: ignore[import-not-found]

            if op == "pack":
                t0 = time.perf_counter()
                tbl = read_arrow_table(Path(req["input"]))
                wb_kwargs: dict[str, Any] = {
                    "ts": req["ts_col"],
                    "side": req["side_col"],
                    "price": req["price_col"],
                    "qty": req["qty_col"],
                }
                if req.get("snapshot_col"):
                    wb_kwargs["snapshot"] = req["snapshot_col"]
                else:
                    wb_kwargs["snapshot"] = False
                if req.get("symbol_col"):
                    wb_kwargs["key"] = req["symbol_col"]
                if req.get("side_col") == "side_is_bid":
                    wb_kwargs["side_values"] = (True, False)
                aura.write_book(req["output"], tbl, **wb_kwargs)
                elapsed = time.perf_counter() - t0
            elif op == "unpack":
                t0 = time.perf_counter()
                tbl = aura.read(req["input"], as_arrow=True, threads=workers)
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_ts":
                lo_i64 = int(req["from_ts"])
                hi_i64 = int(req["to_ts"])
                t0 = time.perf_counter()
                tbl = aura.read(
                    req["input"],
                    start=lo_i64,
                    end=hi_i64,
                    as_arrow=True,
                    threads=workers,
                )
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "slice_sym":
                sym_col = req["symbol_col"]
                sym_val = req["symbol"]
                t0 = time.perf_counter()
                tbl = aura.read(
                    req["input"],
                    where={sym_col: sym_val},
                    as_arrow=True,
                    threads=workers,
                )
                write_uncompressed_ipc(tbl, Path(req["output"]))
                elapsed = time.perf_counter() - t0
            elif op == "bbo_seek":
                lo_i64 = int(req["from_ts"])
                hi_i64 = int(req["to_ts"])
                t0 = time.perf_counter()
                res = aura.read(
                    req["input"],
                    depth=1,
                    start=lo_i64,
                    end=hi_i64,
                    threads=workers,
                )
                elapsed = time.perf_counter() - t0
                if req.get("output"):
                    bid_px = res["bid_px"][:, 0]
                    bid_qty = res["bid_qty"][:, 0]
                    ask_px = res["ask_px"][:, 0]
                    ask_qty = res["ask_qty"][:, 0]
                    bbo_tbl = pa.table(
                        {
                            "ts": pa.array(res["ts"], type=pa.int64()),
                            "best_bid": pa.array(
                                [None if (math.isnan(p) or q == 0.0) else float(p) for p, q in zip(bid_px, bid_qty)],
                                type=pa.float64(),
                            ),
                            "best_bid_qty": pa.array(
                                [None if (math.isnan(p) or q == 0.0) else float(q) for p, q in zip(bid_px, bid_qty)],
                                type=pa.float64(),
                            ),
                            "best_ask": pa.array(
                                [None if (math.isnan(p) or q == 0.0) else float(p) for p, q in zip(ask_px, ask_qty)],
                                type=pa.float64(),
                            ),
                            "best_ask_qty": pa.array(
                                [None if (math.isnan(p) or q == 0.0) else float(q) for p, q in zip(ask_px, ask_qty)],
                                type=pa.float64(),
                            ),
                        }
                    )
                    write_uncompressed_ipc(bbo_tbl, Path(req["output"]))
                extra["bbo_format"] = "arrow"
            else:
                raise UnsupportedScenarioError(f"unsupported op '{op}' for {codec}")

        elif codec in ("bookpack_fast", "bookpack_balanced"):
            from bookpack.reader import read_records  # type: ignore[import-not-found]

            if op == "unpack":
                t0 = time.perf_counter()
                ts_out: list[int] = []
                side_out: list[str] = []
                px_out: list[float] = []
                sz_out: list[float] = []
                u_out: list[int] = []
                for _meta, rec in read_records(req["input"], check=False, jobs=workers):
                    for row in rec:
                        ts_out.append(int(row[0]))
                        side_out.append(str(row[1]))
                        px_out.append(float(row[2]))
                        sz_out.append(float(row[3]))
                        u_out.append(int(row[4]))
                elapsed = time.perf_counter() - t0
                if req.get("output"):
                    ts_arr = pa.array(ts_out, type=pa.int64())
                    ts_type_str = req.get("ts_type", "int64")
                    if ts_type_str.startswith("timestamp["):
                        unit = ts_type_str.split("[", 1)[1].split(",", 1)[0].split("]", 1)[0]
                        tz = "UTC" if "tz=" in ts_type_str else None
                        ts_arr = ts_arr.cast(pa.timestamp(unit, tz=tz))
                    if req.get("side_is_bool"):
                        side_arr = pa.array([s == "bid" for s in side_out], type=pa.bool_())
                    else:
                        side_arr = pa.array(side_out, type=pa.string())
                    tbl = pa.table(
                        {
                            req["col_names"][0]: ts_arr,
                            req["col_names"][1]: side_arr,
                            req["col_names"][2]: pa.array(px_out, type=pa.float64()),
                            req["col_names"][3]: pa.array(sz_out, type=pa.float64()),
                            req["col_names"][4]: pa.array(u_out, type=pa.int64()),
                        }
                    )
                    write_uncompressed_ipc(tbl, Path(req["output"]))
                extra["rows"] = len(ts_out)
            else:
                raise UnsupportedScenarioError(f"unsupported worker op '{op}' for {codec}")
        else:
            raise UnsupportedScenarioError(f"unknown worker codec '{codec}'")

        res_path.write_text(
            json.dumps({"status": "ok", "elapsed_s": elapsed, "extra": extra}),
            encoding="utf-8",
        )
        return 0
    except UnsupportedScenarioError as exc:
        res_path.write_text(
            json.dumps({"status": "unsupported", "reason": str(exc)}),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        res_path.write_text(
            json.dumps({"status": "error", "reason": f"{type(exc).__name__}: {exc}"}),
            encoding="utf-8",
        )
        return 1


def _run_py_worker(
    work_dir: Path,
    payload: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
) -> tuple[SubprocResult, dict[str, Any]]:
    req_file = work_dir / f"worker_req_{os.getpid()}_{time.time_ns()}.json"
    res_file = work_dir / f"worker_res_{os.getpid()}_{time.time_ns()}.json"
    payload = dict(payload)
    payload["result_path"] = str(res_file)
    req_file.write_text(json.dumps(payload), encoding="utf-8")
    try:
        sub = run_subprocess_measured(
            [sys.executable, str(SCRIPT_PATH), "--_worker-spec", str(req_file)],
            env=env,
        )
        if res_file.exists():
            parsed = json.loads(res_file.read_text(encoding="utf-8"))
        else:
            parsed = {
                "status": "error",
                "reason": (sub.stderr or sub.stdout or f"worker exited with code {sub.returncode}").strip(),
            }
        return sub, parsed
    finally:
        for p in (req_file, res_file):
            if p.exists():
                p.unlink()


# ---------------------------------------------------------------------------
# Benchmark runner per (dataset, codec, workers)
# ---------------------------------------------------------------------------


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _is_bookpack_compatible(table: Any, spec: DatasetSpec) -> tuple[bool, str | None]:
    if table.num_columns != 5:
        return (
            False,
            f"Bookpack specialized bk1/f3 codec requires 5-column [ts, side, price, size, u] feed (got {table.num_columns} cols)",
        )
    if spec.has_negative_prices:
        return False, "Bookpack bk1/f3 codec does not support negative prices"
    if spec.has_nulls:
        return False, "Bookpack bk1/f3 codec does not support nullable columns"
    if spec.symbol_col is not None:
        return False, "Bookpack bk1/f3 codec does not support multi-symbol feeds"
    return True, None


def _write_bookpack_jsonl_gz(table: Any, spec: DatasetSpec, out_gz: Path) -> None:
    np, pa, _, _ = _require_core_deps()
    ts_l = _ts_column_as_int64(np, pa, table[spec.ts_col]).tolist()
    if spec.side_col == "side_is_bid":
        side_l = ["bid" if b else "ask" for b in table[spec.side_col].combine_chunks().to_pylist()]
    else:
        side_l = table[spec.side_col].combine_chunks().to_pylist()
    px_l = table[spec.price_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    sz_l = table[spec.qty_col].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64).tolist()
    u_col = _detect_col(list(table.column_names), ("u", "update_id", "seq", "sequence_number"))
    u_l = table[u_col].combine_chunks().to_pylist() if u_col else [0] * len(ts_l)

    with gzip.open(out_gz, "wt", encoding="ascii", compresslevel=1) as gz:
        for t, s, p, q, u_v in zip(ts_l, side_l, px_l, sz_l, u_l):
            gz.write(f'[{t},"{s}",{p!r},{q!r},{int(u_v)}]\n')


def _classify_cli_failure(codec: str, stderr: str, stdout: str) -> tuple[str, str]:
    msg = (stderr or stdout).strip()
    first_line = msg.splitlines()[0] if msg else "command failed"
    lowered = msg.lower()
    unsupported_markers = (
        "unsupported",
        "unexpected argument",
        "unrecognized",
        "negative",
        "span",
        "exceeds",
        "null",
        "extra column",
        "unknown column",
        "not supported",
        "invalid column",
        "decimal",
        "auraerror",
        "auratypeerror",
    )
    if any(m in lowered for m in unsupported_markers):
        return "unsupported", first_line
    return "failed", first_line


def _make_result_stub(
    spec: DatasetSpec,
    codec: str,
    workers: int,
    *,
    status: str,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "dataset": spec.name,
        "rows": spec.rows,
        "cols": spec.cols,
        "ipc_bytes": spec.ipc_bytes,
        "codec": codec,
        "workers": workers,
        "status": status,
        "reason": reason,
        "verified": False,
        "verification_notes": [],
        "archive_bytes": None,
        "archive_sha256": None,
        "bytes_per_row": None,
        "ratio_vs_ipc": None,
        "pack_median_s": None,
        "pack_mrows_s": None,
        "unpack_median_s": None,
        "unpack_mrows_s": None,
        "slice_1pct_median_s": None,
        "symbol_seek_median_s": None,
        "bbo_seek_median_s": None,
        "bbo_verified": None,
        "seed_seek_median_s": None,
        "seed_verified": None,
        "meta_median_s": None,
        "verify_median_s": None,
        "peak_rss_pack_mib": None,
        "peak_rss_unpack_mib": None,
        "peak_rss_slice_mib": None,
        "pack_trials_s": [],
        "unpack_trials_s": [],
        "timing_note": None,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def benchmark_one(
    *,
    spec: DatasetSpec,
    table: Any,
    expected_slice: Any,
    expected_sym: Any | None,
    ref_bbo: dict[str, Any] | None,
    codec: str,
    workers: int,
    part_rows: int,
    rounds: int,
    warmups: int,
    competitors: dict[str, dict[str, Any]],
    work_dir: Path,
) -> dict[str, Any]:
    eff_part_rows = spec.part_rows_override if spec.part_rows_override is not None else part_rows
    max_bytes = max(134_217_728, spec.ipc_bytes * 4)

    # 1. Check availability & single-threaded constraints
    if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single"):
        cinfo = competitors["lobz"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
        if codec == "lobz_seed" and not cinfo.get("supports_seed"):
            return _make_result_stub(
                spec,
                codec,
                workers,
                status="unsupported",
                reason="lobz CLI binary does not support `--seed` flag",
            )
        if codec == "lobz_fast" and not cinfo.get("supports_fast"):
            return _make_result_stub(
                spec,
                codec,
                workers,
                status="unsupported",
                reason="lobz CLI binary does not support `--fast` flag",
            )
        if codec == "lobz_single" and workers > 1:
            return _make_result_stub(
                spec,
                codec,
                workers,
                status="skipped",
                reason="single-part LOBP (--single) is single-threaded",
            )
    elif codec == "lobz_py":
        cinfo = competitors["lobz_py"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
    elif codec in ("vortex", "vortex_compact"):
        cinfo = competitors["vortex"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
        if workers > 1:
            return _make_result_stub(
                spec,
                codec,
                workers,
                status="skipped",
                reason="vortex uses its own internal Tokio thread pool (benchmarked once at workers=1)",
            )
    elif codec == "tparquet":
        cinfo = competitors["tparquet"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
    elif codec == "pcodec":
        cinfo = competitors["pcodec"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
        if workers > 1:
            return _make_result_stub(
                spec,
                codec,
                workers,
                status="skipped",
                reason="pcodec adapter is single-threaded (benchmarked at workers=1)",
            )
    elif codec == "aura":
        cinfo = competitors["aura"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
    elif codec in ("bookpack_fast", "bookpack_balanced"):
        cinfo = competitors["bookpack"]
        if not cinfo["available"]:
            return _make_result_stub(spec, codec, workers, status="skipped", reason=cinfo["reason"])
        compat, why = _is_bookpack_compatible(table, spec)
        if not compat:
            return _make_result_stub(spec, codec, workers, status="unsupported", reason=why)

    ext = CODEC_EXT[codec]
    archive_path = work_dir / f"{spec.name}.{codec}.w{workers}{ext}"
    restored_path = work_dir / f"{spec.name}.{codec}.w{workers}.restored.ipc"
    slice_path = work_dir / f"{spec.name}.{codec}.w{workers}.slice.ipc"
    sym_path = work_dir / f"{spec.name}.{codec}.w{workers}.sym.ipc"
    bbo_path = work_dir / f"{spec.name}.{codec}.w{workers}.bbo.ipc"
    seed_path = work_dir / f"{spec.name}.{codec}.w{workers}.seed.ipc"
    gz_path = work_dir / f"{spec.name}.bookpack.jsonl.gz"

    ts_type_str = dict((f[0], f[1]) for f in spec.schema_desc)[spec.ts_col]

    # 2. Define per-codec execution closures returning (elapsed_s, peak_rss_mib, status, reason, extra)
    def _exec_cli(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[float, float | None, str, str | None, dict[str, Any]]:
        sub = run_subprocess_measured(cmd, env=env)
        if sub.returncode != 0:
            st, rsn = _classify_cli_failure(codec, sub.stderr, sub.stdout)
            return sub.wall_s, sub.peak_rss_mib, st, rsn, {}
        return sub.wall_s, sub.peak_rss_mib, "ok", None, {"stdout": sub.stdout}

    def _exec_py(op: str, extra_req: dict[str, Any]) -> tuple[float, float | None, str, str | None, dict[str, Any]]:
        req = {
            "codec": codec,
            "op": op,
            "workers": workers,
            "part_rows": eff_part_rows,
            "max_bytes": max_bytes,
            **extra_req,
        }
        sub, parsed = _run_py_worker(work_dir, req)
        st = parsed.get("status", "error")
        if st == "unsupported":
            return sub.wall_s, sub.peak_rss_mib, "unsupported", parsed.get("reason"), {}
        if st != "ok" or sub.returncode != 0:
            rsn = parsed.get("reason") or sub.stderr.strip() or f"worker exited with code {sub.returncode}"
            st_cls, msg_cls = _classify_cli_failure(codec, rsn, "")
            return sub.wall_s, sub.peak_rss_mib, st_cls, msg_cls, {}
        return float(parsed["elapsed_s"]), sub.peak_rss_mib, "ok", None, parsed.get("extra", {})

    timing_note: str | None = None

    def do_pack() -> tuple[float, float | None, str, str | None, dict[str, Any]]:
        _safe_unlink(archive_path)
        if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single"):
            lobz_exe = competitors["lobz"]["path"]
            pack_rows_arg = max(spec.rows, eff_part_rows) if codec == "lobz_single" else eff_part_rows
            cmd = [
                lobz_exe,
                "pack",
                "--workers",
                str(1 if codec == "lobz_single" else workers),
                "--rows",
                str(pack_rows_arg),
                "--max-bytes",
                str(max_bytes),
            ]
            if codec == "lobz_fast":
                cmd.append("--fast")
            elif codec == "lobz_seed":
                cmd.append("--seed")
            elif codec == "lobz_single":
                cmd.append("--single")
            cmd.extend([str(spec.ipc_path), str(archive_path)])
            return _exec_cli(cmd)
        if codec == "pcodec" and competitors["pcodec"].get("backend") == "pco-bench":
            pco_exe = competitors["pcodec"]["path"]
            cmd = [pco_exe, "pack", "scaled", str(eff_part_rows), str(spec.ipc_path), str(archive_path)]
            return _exec_cli(cmd)
        if codec == "aura":
            if competitors["aura"].get("backend") == "cli":
                aura_exe = competitors["aura"]["path"]
                cmd = [aura_exe, "pack", str(spec.ipc_path), str(archive_path)]
                return _exec_cli(cmd)
            return _exec_py(
                "pack",
                {
                    "input": str(spec.ipc_path),
                    "output": str(archive_path),
                    "ts_col": spec.ts_col,
                    "side_col": spec.side_col,
                    "price_col": spec.price_col,
                    "qty_col": spec.qty_col,
                    "snapshot_col": spec.snapshot_col,
                    "symbol_col": spec.symbol_col,
                },
            )
        if codec in ("bookpack_fast", "bookpack_balanced"):
            if not gz_path.exists():
                _write_bookpack_jsonl_gz(table, spec, gz_path)
            for side in (archive_path, Path(f"{archive_path}.sum.json"), Path(f"{archive_path}.verified.json")):
                _safe_unlink(side)
            mode = "fast" if codec == "bookpack_fast" else "balanced"
            cmd = [
                sys.executable,
                "-m",
                "bookpack",
                "pack",
                "--mode",
                mode,
                "--verify-later",
                "--jobs",
                str(workers),
                str(gz_path),
                str(archive_path),
            ]
            return _exec_cli(cmd)
        if codec == "lobz_py":
            return _exec_py(
                "pack",
                {
                    "input": str(spec.ipc_path),
                    "output": str(archive_path),
                    "use_seed": spec.is_seeded_seek_scenario,
                },
            )
        return _exec_py("pack", {"input": str(spec.ipc_path), "output": str(archive_path)})

    def do_unpack(*, write_output: bool = True) -> tuple[float, float | None, str, str | None, dict[str, Any]]:
        _safe_unlink(restored_path)
        if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single"):
            lobz_exe = competitors["lobz"]["path"]
            unpack_rows_arg = max(spec.rows, eff_part_rows, 2_097_152)
            cmd = [
                lobz_exe,
                "unpack",
                "--workers",
                str(1 if codec == "lobz_single" else workers),
                "--rows",
                str(unpack_rows_arg),
                "--max-bytes",
                str(max_bytes),
                str(archive_path),
                str(restored_path),
            ]
            return _exec_cli(cmd)
        if codec == "pcodec" and competitors["pcodec"].get("backend") == "pco-bench":
            pco_exe = competitors["pcodec"]["path"]
            cmd = [pco_exe, "unpack", str(archive_path), str(restored_path)]
            return _exec_cli(cmd)
        if codec == "aura":
            if competitors["aura"].get("backend") == "cli":
                aura_exe = competitors["aura"]["path"]
                cmd = [aura_exe, "unpack", str(archive_path), str(restored_path)]
                return _exec_cli(cmd)
            return _exec_py("unpack", {"input": str(archive_path), "output": str(restored_path)})
        if codec in ("bookpack_fast", "bookpack_balanced"):
            return _exec_py(
                "unpack",
                {
                    "input": str(archive_path),
                    "output": str(restored_path) if write_output else "",
                    "col_names": list(table.column_names),
                    "ts_type": ts_type_str,
                    "side_is_bool": spec.side_col == "side_is_bid",
                },
            )
        if codec == "lobz_py":
            return _exec_py(
                "unpack",
                {
                    "input": str(archive_path),
                    "output": str(restored_path) if write_output else "",
                },
            )
        return _exec_py("unpack", {"input": str(archive_path), "output": str(restored_path)})

    def do_slice_ts(*, write_output: bool = True) -> tuple[float, float | None, str, str | None, dict[str, Any]] | None:
        _safe_unlink(slice_path)
        if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single"):
            lobz_exe = competitors["lobz"]["path"]
            unpack_rows_arg = max(spec.rows, eff_part_rows, 2_097_152)
            cmd = [
                lobz_exe,
                "unpack",
                "--workers",
                str(1 if codec == "lobz_single" else workers),
                "--rows",
                str(unpack_rows_arg),
                "--max-bytes",
                str(max_bytes),
                "--from-ts",
                str(spec.slice_lo_ts),
                "--to-ts",
                str(spec.slice_hi_ts),
                str(archive_path),
                str(slice_path),
            ]
            return _exec_cli(cmd)
        if codec in ("lobz_py", "parquet_zstd3", "parquet_zstd12", "parquet_zstd19", "vortex", "vortex_compact") or (
            codec == "aura" and competitors["aura"].get("backend") == "python"
        ):
            return _exec_py(
                "slice_ts",
                {
                    "input": str(archive_path),
                    "output": str(slice_path) if (write_output or codec != "lobz_py") else "",
                    "ts_col": spec.ts_col,
                    "ts_type": ts_type_str,
                    "from_ts": spec.slice_lo_ts,
                    "to_ts": spec.slice_hi_ts,
                },
            )
        return None

    def do_slice_sym(*, write_output: bool = True) -> tuple[float, float | None, str, str | None, dict[str, Any]] | None:
        if spec.symbol_col is None or spec.symbol_target is None:
            return None
        _safe_unlink(sym_path)
        if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single"):
            lobz_exe = competitors["lobz"]["path"]
            unpack_rows_arg = max(spec.rows, eff_part_rows, 2_097_152)
            cmd = [
                lobz_exe,
                "unpack",
                "--workers",
                str(1 if codec == "lobz_single" else workers),
                "--rows",
                str(unpack_rows_arg),
                "--max-bytes",
                str(max_bytes),
                "--symbol",
                spec.symbol_target,
                str(archive_path),
                str(sym_path),
            ]
            return _exec_cli(cmd)
        if codec in ("lobz_py", "parquet_zstd3", "parquet_zstd12", "parquet_zstd19", "vortex", "vortex_compact") or (
            codec == "aura" and competitors["aura"].get("backend") == "python"
        ):
            return _exec_py(
                "slice_sym",
                {
                    "input": str(archive_path),
                    "output": str(sym_path) if (write_output or codec != "lobz_py") else "",
                    "symbol_col": spec.symbol_col,
                    "symbol": spec.symbol_target,
                },
            )
        return None

    def do_bbo_seek(*, write_output: bool = True) -> tuple[float, float | None, str, str | None, dict[str, Any]] | None:
        if not spec.is_seeded_seek_scenario:
            return None
        _safe_unlink(bbo_path)
        if codec == "lobz_py" and competitors["lobz_py"].get("has_bbo"):
            return _exec_py(
                "bbo_seek",
                {
                    "input": str(archive_path),
                    "output": str(bbo_path) if write_output else "",
                    "from_ts": spec.slice_lo_ts,
                    "to_ts": spec.slice_hi_ts,
                },
            )
        if codec == "lobz_seed" and competitors["lobz"].get("supports_bbo_cmd"):
            lobz_exe = competitors["lobz"]["path"]
            cmd = [
                lobz_exe,
                "bbo",
                "--workers",
                str(workers),
                "--from-ts",
                str(spec.slice_lo_ts),
                "--to-ts",
                str(spec.slice_hi_ts),
                "-o",
                str(bbo_path),
                str(archive_path),
            ]
            return _exec_cli(cmd)
        if codec == "aura" and competitors["aura"].get("available"):
            return _exec_py(
                "bbo_seek",
                {
                    "input": str(archive_path),
                    "output": str(bbo_path) if write_output else "",
                    "from_ts": spec.slice_lo_ts,
                    "to_ts": spec.slice_hi_ts,
                },
            )
        return None

    def do_seed_seek(*, write_output: bool = True) -> tuple[float, float | None, str, str | None, dict[str, Any]] | None:
        if not spec.is_seeded_seek_scenario:
            return None
        _safe_unlink(seed_path)
        if codec == "lobz_py" and competitors["lobz_py"].get("has_seed"):
            return _exec_py(
                "seed_seek",
                {
                    "input": str(archive_path),
                    "output": str(seed_path) if write_output else "",
                    "from_ts": spec.slice_lo_ts,
                },
            )
        if codec == "lobz_seed" and competitors["lobz"].get("supports_seed_cmd"):
            lobz_exe = competitors["lobz"]["path"]
            cmd = [
                lobz_exe,
                "seed",
                "--ts",
                str(spec.slice_lo_ts),
                "-o",
                str(seed_path),
                str(archive_path),
            ]
            return _exec_cli(cmd)
        return None

    if codec == "lobz_py":
        timing_note = "in-memory Arrow PyCapsule pack/scan (no intermediate IPC serialization)"
    elif codec in ("bookpack_fast", "bookpack_balanced"):
        timing_note = "pack reads gzipped 5-col JSONL; unpack times in-memory read_records(check=False)"

    # 3. STRICT PRE-TIMING VERIFICATION GATE
    try:
        _, _, st_p, rsn_p, _ = do_pack()
        if st_p != "ok":
            return _make_result_stub(spec, codec, workers, status=st_p, reason=rsn_p)

        archive_bytes = archive_path.stat().st_size
        archive_sha = _sha256_file(archive_path)

        _, _, st_u, rsn_u, _ = do_unpack(write_output=True)
        if st_u != "ok":
            return _make_result_stub(spec, codec, workers, status=st_u, reason=rsn_u)

        restored_tbl = read_arrow_table(restored_path)
        ver_notes = verify_tables_exact(table, restored_tbl, context=f"{spec.name}/{codec}/full")
        _safe_unlink(restored_path)

        # Verify 1% time-range slice if supported
        slice_supported = False
        sl_res = do_slice_ts(write_output=True)
        if sl_res is not None:
            _, _, st_sl, rsn_sl, _ = sl_res
            if st_sl == "ok":
                got_sl = read_arrow_table(slice_path)
                verify_tables_exact(expected_slice, got_sl, context=f"{spec.name}/{codec}/slice_1pct")
                slice_supported = True
            elif st_sl == "failed":
                return _make_result_stub(spec, codec, workers, status="failed", reason=f"slice_1pct failed: {rsn_sl}")
            _safe_unlink(slice_path)

        # Verify symbol seek if supported
        sym_supported = False
        if expected_sym is not None:
            sy_res = do_slice_sym(write_output=True)
            if sy_res is not None:
                _, _, st_sy, rsn_sy, _ = sy_res
                if st_sy == "ok":
                    got_sy = read_arrow_table(sym_path)
                    verify_tables_exact(expected_sym, got_sy, context=f"{spec.name}/{codec}/slice_sym")
                    sym_supported = True
                elif st_sy == "failed":
                    return _make_result_stub(spec, codec, workers, status="failed", reason=f"slice_sym failed: {rsn_sy}")
                _safe_unlink(sym_path)

        # Verify seeded BBO reconstruction on seeded_book_seek_1pct
        bbo_supported = False
        bbo_verified: bool | None = None
        if spec.is_seeded_seek_scenario and ref_bbo is not None:
            bbo_res = do_bbo_seek(write_output=True)
            if bbo_res is not None:
                _, _, st_b, rsn_b, b_extra = bbo_res
                if st_b == "ok":
                    if bbo_path.exists():
                        bbo_tbl = read_arrow_table(bbo_path)
                        actual_bbo = _extract_bbo_rows_from_arrow(bbo_tbl)
                        verify_bbo_records(ref_bbo["window_bbo"], actual_bbo)
                        bbo_supported = True
                        bbo_verified = True
                    elif b_extra.get("bbo_format") == "json" and isinstance(b_extra.get("bbo_rows"), list):
                        raw_rows = b_extra["bbo_rows"]
                        actual_bbo = [
                            (
                                int(r["ts"]),
                                r.get("bid_price", r.get("best_bid")),
                                r.get("bid_qty", r.get("best_bid_qty")),
                                r.get("ask_price", r.get("best_ask")),
                                r.get("ask_qty", r.get("best_ask_qty")),
                            )
                            if isinstance(r, dict)
                            else (int(r[0]), r[1], r[2], r[3], r[4])
                            for r in raw_rows
                        ]
                        verify_bbo_records(ref_bbo["window_bbo"], actual_bbo)
                        bbo_supported = True
                        bbo_verified = True
                elif st_b == "failed":
                    return _make_result_stub(spec, codec, workers, status="failed", reason=f"bbo_seek failed: {rsn_b}")
                _safe_unlink(bbo_path)
            elif codec == "lobz_seed" and competitors["lobz_py"].get("has_bbo"):
                # Cross-verify lobz_seed archive via Python lobz.bbo if CLI lacks `lobz bbo`
                sub_x, parsed_x = _run_py_worker(
                    work_dir,
                    {
                        "codec": "lobz_py",
                        "op": "bbo_seek",
                        "workers": workers,
                        "part_rows": eff_part_rows,
                        "max_bytes": max_bytes,
                        "input": str(archive_path),
                        "output": str(bbo_path),
                        "from_ts": spec.slice_lo_ts,
                        "to_ts": spec.slice_hi_ts,
                    },
                )
                if sub_x.returncode == 0 and parsed_x.get("status") == "ok" and bbo_path.exists():
                    bbo_tbl = read_arrow_table(bbo_path)
                    verify_bbo_records(ref_bbo["window_bbo"], _extract_bbo_rows_from_arrow(bbo_tbl))
                    bbo_verified = True
                _safe_unlink(bbo_path)

        # Verify resting-book seed seek when exposed (`lobz.seed` / `lobz seed`)
        seed_supported = False
        seed_verified: bool | None = None
        if spec.is_seeded_seek_scenario and ref_bbo is not None:
            seed_res = do_seed_seek(write_output=True)
            if seed_res is not None:
                _, _, st_sd, rsn_sd, sd_extra = seed_res
                if st_sd == "ok":
                    if seed_path.exists():
                        sd_tbl = read_arrow_table(seed_path)
                        got_b, got_a = _extract_seed_levels_from_arrow(sd_tbl)
                        verify_seed_levels(ref_bbo["seed_before_lo"], got_b, got_a)
                        seed_supported = True
                        seed_verified = True
                    elif sd_extra.get("seed_format") == "json" and isinstance(sd_extra.get("seed_obj"), dict):
                        so = sd_extra["seed_obj"]
                        expected_seed = ref_bbo["seed_before_lo"]
                        if "seeds" in so and isinstance(so["seeds"], list) and so["seeds"]:
                            part_meta = so.get("part")
                            if isinstance(part_meta, dict) and "offset" in part_meta:
                                import lobz as _lobz_mod  # type: ignore[import-not-found]

                                part_offset = int(part_meta["offset"])
                                start_row = 0
                                for pm in _lobz_mod.info(str(archive_path)).get("parts", []):
                                    if int(pm["offset"]) == part_offset:
                                        break
                                    start_row += int(pm["rows"])
                                expected_seed = compute_reference_book_at_row(table, spec, start_row)
                            so = so["seeds"][0]
                        got_b = [(float(x[0]), float(x[1])) for x in so.get("bids", [])]
                        got_a = [(float(x[0]), float(x[1])) for x in so.get("asks", [])]
                        verify_seed_levels(expected_seed, got_b, got_a)
                        seed_supported = True
                        seed_verified = True
                elif st_sd == "failed":
                    return _make_result_stub(spec, codec, workers, status="failed", reason=f"seed_seek failed: {rsn_sd}")
                _safe_unlink(seed_path)

        # 4. TIMED WARMUPS + ROUNDS (strictly isolated child subprocesses)
        pack_trials: list[float] = []
        unpack_trials: list[float] = []
        slice_trials: list[float] = []
        sym_trials: list[float] = []
        bbo_trials: list[float] = []
        seed_trials: list[float] = []
        meta_trials: list[float] = []
        verify_trials: list[float] = []
        pack_rss: list[float] = []
        unpack_rss: list[float] = []
        slice_rss: list[float] = []

        total_iters = max(0, warmups) + max(1, rounds)
        for it in range(total_iters):
            is_warm = it < warmups

            pt, prss, st_p2, rsn_p2, _ = do_pack()
            if st_p2 != "ok":
                return _make_result_stub(spec, codec, workers, status="failed", reason=f"pack failed during timing: {rsn_p2}")
            if not is_warm:
                pack_trials.append(pt)
                if prss is not None:
                    pack_rss.append(prss)

            ut, urss, st_u2, rsn_u2, _ = do_unpack(write_output=(codec not in ("lobz_py", "bookpack_fast", "bookpack_balanced")))
            if st_u2 != "ok":
                return _make_result_stub(spec, codec, workers, status="failed", reason=f"unpack failed during timing: {rsn_u2}")
            if not is_warm:
                unpack_trials.append(ut)
                if urss is not None:
                    unpack_rss.append(urss)
            _safe_unlink(restored_path)

            if slice_supported:
                sl = do_slice_ts(write_output=(codec != "lobz_py"))
                if sl is not None and sl[2] == "ok" and not is_warm:
                    slice_trials.append(sl[0])
                    if sl[1] is not None:
                        slice_rss.append(sl[1])
                _safe_unlink(slice_path)

            if sym_supported:
                sy = do_slice_sym(write_output=(codec != "lobz_py"))
                if sy is not None and sy[2] == "ok" and not is_warm:
                    sym_trials.append(sy[0])
                _safe_unlink(sym_path)

            if bbo_supported:
                bb = do_bbo_seek(write_output=(codec != "lobz_py"))
                if bb is not None and bb[2] == "ok" and not is_warm:
                    bbo_trials.append(bb[0])
                _safe_unlink(bbo_path)

            if seed_supported:
                sd = do_seed_seek(write_output=(codec != "lobz_py"))
                if sd is not None and sd[2] == "ok" and not is_warm:
                    seed_trials.append(sd[0])
                _safe_unlink(seed_path)

            # Bonus lobz CLI telemetry: `lobz meta` and `lobz verify`
            if codec in ("lobz", "lobz_fast", "lobz_seed", "lobz_single") and not is_warm:
                lobz_exe = competitors["lobz"]["path"]
                w_eff = str(1 if codec == "lobz_single" else workers)
                r_eff = str(max(spec.rows, eff_part_rows, 2_097_152))
                mt, _, st_m, _, _ = _exec_cli(
                    [lobz_exe, "meta", "--workers", w_eff, "--rows", r_eff, "--max-bytes", str(max_bytes), str(archive_path)]
                )
                if st_m == "ok":
                    meta_trials.append(mt)
                vt, _, st_v, _, _ = _exec_cli(
                    [lobz_exe, "verify", "--workers", w_eff, "--rows", r_eff, "--max-bytes", str(max_bytes), str(archive_path)]
                )
                if st_v == "ok":
                    verify_trials.append(vt)

        pack_med = statistics.median(pack_trials)
        unpack_med = statistics.median(unpack_trials)
        res = _make_result_stub(spec, codec, workers, status="ok", reason=None)
        res.update(
            {
                "verified": True,
                "verification_notes": ver_notes,
                "archive_bytes": archive_bytes,
                "archive_sha256": archive_sha,
                "bytes_per_row": archive_bytes / spec.rows if spec.rows > 0 else 0.0,
                "ratio_vs_ipc": spec.ipc_bytes / archive_bytes if archive_bytes > 0 else 0.0,
                "pack_median_s": pack_med,
                "pack_mrows_s": (spec.rows / pack_med / 1e6) if pack_med > 0 else 0.0,
                "unpack_median_s": unpack_med,
                "unpack_mrows_s": (spec.rows / unpack_med / 1e6) if unpack_med > 0 else 0.0,
                "slice_1pct_median_s": statistics.median(slice_trials) if slice_trials else None,
                "symbol_seek_median_s": statistics.median(sym_trials) if sym_trials else None,
                "bbo_seek_median_s": statistics.median(bbo_trials) if bbo_trials else None,
                "bbo_verified": bbo_verified,
                "seed_seek_median_s": statistics.median(seed_trials) if seed_trials else None,
                "seed_verified": seed_verified,
                "meta_median_s": statistics.median(meta_trials) if meta_trials else None,
                "verify_median_s": statistics.median(verify_trials) if verify_trials else None,
                "peak_rss_pack_mib": max(pack_rss) if pack_rss else None,
                "peak_rss_unpack_mib": max(unpack_rss) if unpack_rss else None,
                "peak_rss_slice_mib": max(slice_rss) if slice_rss else None,
                "pack_trials_s": [round(x, 6) for x in pack_trials],
                "unpack_trials_s": [round(x, 6) for x in unpack_trials],
                "timing_note": timing_note,
            }
        )
        return res

    except VerificationError as exc:
        return _make_result_stub(spec, codec, workers, status="failed", reason=str(exc))
    finally:
        for p in (
            archive_path,
            restored_path,
            slice_path,
            sym_path,
            bbo_path,
            seed_path,
            Path(f"{archive_path}.sum.json"),
            Path(f"{archive_path}.verified.json"),
        ):
            _safe_unlink(p)


# ---------------------------------------------------------------------------
# Report rendering (GitHub-Flavored Markdown & JSON)
# ---------------------------------------------------------------------------


def _fmt_opt(val: float | None, fmt: str = ".3f", dash: str = "—") -> str:
    if val is None:
        return dash
    return format(val, fmt)


def render_markdown_report(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    cfg = report["config"]
    lines: list[str] = []

    lines.append("# lobz Reproducible Benchmark Report")
    lines.append("")
    git_desc = (
        f"`{prov['git_short_sha']}`{' (dirty)' if prov['git_dirty'] else ''}"
        if prov.get("git_short_sha")
        else "unknown"
    )
    ram_str = f"{prov['ram_gib']} GiB" if prov.get("ram_gib") is not None else "unknown"
    lines.append(f"- **Timestamp (UTC):** {prov['timestamp_utc']}")
    lines.append(f"- **Git revision:** {git_desc}")
    lines.append(
        f"- **Host:** {prov['os']} | CPU: {prov['cpu']} ({prov['cpu_count']} logical cores) | RAM: {ram_str}"
    )
    lines.append(
        f"- **Toolchains:** Rust `{prov.get('rustc_version') or 'unavailable'}` | Python `{prov['python_version']}`"
    )
    lines.append(
        f"- **Config:** mode=`{cfg['mode']}`, workers=`{cfg['workers']}`, "
        f"part_rows=`{cfg['part_rows']:,}`, warmups=`{cfg['warmups']}`, rounds=`{cfg['rounds']}`"
    )
    lines.append("")

    # Competitor availability table
    lines.append("## Environment & Competitor Detection")
    lines.append("")
    lines.append("| Tool / Codec | Available | Version | Notes / Reason |")
    lines.append("|---|---:|---|---|")
    for name, info in report["competitors"].items():
        avail = "yes" if info["available"] else "no"
        ver = f"`{info['version']}`" if info.get("version") else "—"
        note = info.get("reason") or (info.get("path") or info.get("backend") or "ready")
        lines.append(f"| `{name}` | {avail} | {ver} | {note} |")
    lines.append("")

    # Per-dataset benchmark tables
    results_by_ds: dict[str, list[dict[str, Any]]] = {}
    for row in report["results"]:
        results_by_ds.setdefault(row["dataset"], []).append(row)

    for ds in report["datasets"]:
        ds_name = ds["name"]
        ipc_mb = ds["ipc_bytes"] / 1e6
        lines.append(f"## Dataset: `{ds_name}`")
        lines.append("")
        meta_bits = [
            f"**Rows:** {ds['rows']:,}",
            f"**Cols:** {ds['cols']}",
            f"**Uncompressed Arrow IPC:** {ipc_mb:.2f} MB ({ds['ipc_bytes'] / max(1, ds['rows']):.2f} B/row)",
            f"**1% time slice:** {ds['slice_1pct_rows']:,} rows",
        ]
        if ds.get("symbol_target"):
            meta_bits.append(f"**Symbol seek (`{ds['symbol_target']}`):** {ds['symbol_rows']:,} rows")
        if ds.get("part_rows_override"):
            meta_bits.append(f"**Scenario part_rows:** {ds['part_rows_override']:,}")
        lines.append(" · ".join(meta_bits))
        lines.append("")

        lines.append(
            "| Codec | Workers | Status | Size (MB) | B/row | Ratio vs IPC | "
            "Pack (s) | Pack (M/s) | Unpack (s) | Unpack (M/s) | 1% Slice (s) | "
            "Sym / BBO Seek (s) | Peak RSS P/U (MiB) |"
        )
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        notes_foot: list[str] = []
        for r in results_by_ds.get(ds_name, []):
            st = r["status"]
            if st == "ok":
                size_mb = f"{r['archive_bytes'] / 1e6:.3f}"
                bpr = _fmt_opt(r["bytes_per_row"], ".3f")
                ratio = f"{r['ratio_vs_ipc']:.2f}×"
                p_s = _fmt_opt(r["pack_median_s"], ".3f")
                p_m = _fmt_opt(r["pack_mrows_s"], ".2f")
                u_s = _fmt_opt(r["unpack_median_s"], ".3f")
                u_m = _fmt_opt(r["unpack_mrows_s"], ".2f")
                sl_s = _fmt_opt(r["slice_1pct_median_s"], ".4f")
                if r.get("bbo_seek_median_s") is not None:
                    bbo_tag = " (ok)" if r.get("bbo_verified") else ""
                    seek_s = f"{r['bbo_seek_median_s']:.4f} BBO{bbo_tag}"
                elif r.get("symbol_seek_median_s") is not None:
                    seek_s = f"{r['symbol_seek_median_s']:.4f} sym"
                else:
                    seek_s = "—"
                rss_str = f"{_fmt_opt(r['peak_rss_pack_mib'], '.0f')} / {_fmt_opt(r['peak_rss_unpack_mib'], '.0f')}"
                st_cell = "PASS"
                if r.get("timing_note"):
                    notes_foot.append(f"- `{r['codec']}` (w={r['workers']}): {r['timing_note']}")
                if r.get("verification_notes"):
                    notes_foot.append(
                        f"- `{r['codec']}` (w={r['workers']}) schema normalization: {', '.join(r['verification_notes'])}"
                    )
            else:
                size_mb = bpr = ratio = p_s = p_m = u_s = u_m = sl_s = seek_s = rss_str = "—"
                st_cell = st.upper()
                if r.get("reason"):
                    notes_foot.append(f"- `{r['codec']}` (w={r['workers']}, {st}): {r['reason']}")

            lines.append(
                f"| `{r['codec']}` | {r['workers']} | {st_cell} | {size_mb} | {bpr} | {ratio} | "
                f"{p_s} | {p_m} | {u_s} | {u_m} | {sl_s} | {seek_s} | {rss_str} |"
            )

        lines.append("")
        if notes_foot:
            lines.append("<details><summary>Notes, skips & unsupported reasons</summary>")
            lines.append("")
            lines.extend(notes_foot)
            lines.append("")
            lines.append("</details>")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI parsing & orchestration
# ---------------------------------------------------------------------------


def _parse_csv_choice(raw: str, allowed: tuple[str, ...], flag_name: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(allowed)
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if not items:
        raise SystemExit(f"Empty value for {flag_name}")
    invalid = [x for x in items if x not in allowed]
    if invalid:
        raise SystemExit(f"Invalid {flag_name} choice(s): {invalid}. Allowed: {', '.join(allowed)}")
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _parse_workers(raw: str) -> list[int]:
    out: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            w = int(tok)
        except ValueError as exc:
            raise SystemExit(f"Invalid --workers integer: {tok!r}") from exc
        if w < 1:
            raise SystemExit(f"--workers entries must be >= 1 (got {w})")
        if w not in out:
            out.append(w)
    if not out:
        raise SystemExit("--workers must specify at least one positive integer")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_bench.py",
        description="Reproducible lossless L2 order-book codec benchmark suite for lobz and competitors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument(
        "--synthetic",
        action="store_true",
        help="Run deterministic seeded synthetic L2 benchmark scenarios (zero downloads required).",
    )
    mode.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="Input Arrow IPC (.ipc/.arrow) and/or Parquet (.parquet) market-data files.",
    )

    parser.add_argument(
        "--scenarios",
        default="all",
        help=f"Comma-separated synthetic scenarios or 'all'. Choices: {','.join(ALL_SCENARIOS)}",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500_000,
        help="Target row count for synthetic scenarios (seeded_book_seek_1pct uses min(rows*2, 1_048_576)).",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Optional row cap applied to each file passed to --inputs.",
    )
    parser.add_argument(
        "--codecs",
        default="all",
        help=f"Comma-separated codecs or 'all'. Choices: {','.join(ALL_CODECS)}",
    )
    parser.add_argument(
        "--workers",
        default="1,4",
        help="Comma-separated worker/thread counts to benchmark (e.g. '1,4').",
    )
    parser.add_argument(
        "--part-rows",
        type=int,
        default=524_288,
        help="Rows per part / Parquet row_group_size.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of measured timing rounds per operation (median reported).",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="Number of unmeasured warmup iterations before timing.",
    )
    parser.add_argument(
        "--lobz-bin",
        type=Path,
        default=None,
        help="Explicit path to the lobz CLI binary (default: ./target/release/lobz or PATH).",
    )
    parser.add_argument(
        "--pco-bench-bin",
        type=Path,
        default=None,
        help="Explicit path to pco-bench CLI binary (optional; falls back to Python pcodec if installed).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Write full structured JSON results and provenance to this path.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Write GitHub-Flavored Markdown benchmark report to this path.",
    )
    parser.add_argument(
        "--_worker-spec",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def _generate_synthetic_scenario(name: str, rows: int) -> tuple[Any, int | None, bool]:
    if name == "deep_deltas":
        return gen_deep_deltas(rows), None, False
    if name == "topn_snapshots":
        return gen_topn_snapshots(rows), None, False
    if name == "multi_symbol_50":
        return gen_multi_symbol_50(rows), None, False
    if name == "wide_outlier_span":
        return gen_wide_outlier_span(rows), None, False
    if name == "negative_spreads":
        return gen_negative_spreads(rows), None, False
    if name == "extra_cme_okx_cols":
        return gen_extra_cme_okx_cols(rows), None, False
    if name == "seeded_book_seek_1pct":
        tbl, part_rows_override = gen_seeded_book_seek_1pct(rows)
        return tbl, part_rows_override, True
    raise ValueError(f"Unknown synthetic scenario: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args._worker_spec is not None:
        return _run_worker(args._worker_spec)

    if not args.synthetic and not args.inputs:
        parser.error("one of the arguments --synthetic or --inputs is required")
    if args.rows < 1:
        parser.error("--rows must be >= 1")
    if args.part_rows < 1:
        parser.error("--part-rows must be >= 1")
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    if args.warmups < 0:
        parser.error("--warmups must be >= 0")
    if args.limit_rows is not None and args.limit_rows < 1:
        parser.error("--limit-rows must be >= 1")

    # Verify numpy + pyarrow are installed before doing work
    _require_core_deps()

    selected_codecs = _parse_csv_choice(args.codecs, ALL_CODECS, "--codecs")
    workers_list = _parse_workers(args.workers)
    selected_scenarios = (
        _parse_csv_choice(args.scenarios, ALL_SCENARIOS, "--scenarios") if args.synthetic else []
    )

    provenance = collect_provenance(REPO_ROOT)
    competitors = detect_competitors(
        lobz_bin=args.lobz_bin,
        pco_bench_bin=args.pco_bench_bin,
        repo_root=REPO_ROOT,
    )

    print("==> Environment & Competitor Detection", flush=True)
    for cname, cinfo in competitors.items():
        status_str = f"OK ({cinfo['version']})" if cinfo["available"] else f"MISSING ({cinfo['reason']})"
        print(f"    {cname:12s}: {status_str}", flush=True)

    datasets_meta: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lobz_bench_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        work_items: list[tuple[str, Any, int | None, bool]] = []
        if args.synthetic:
            for sc_name in selected_scenarios:
                t_gen = time.perf_counter()
                tbl, part_override, is_seeded = _generate_synthetic_scenario(sc_name, args.rows)
                print(
                    f"==> Generated synthetic '{sc_name}': {tbl.num_rows:,} rows × {tbl.num_columns} cols "
                    f"in {time.perf_counter() - t_gen:.2f}s",
                    flush=True,
                )
                work_items.append((sc_name, tbl, part_override, is_seeded))
        else:
            seen_names: set[str] = set()
            for in_path in args.inputs:
                if not in_path.exists():
                    raise SystemExit(f"Input file not found: {in_path}")
                tbl = read_arrow_table(in_path, limit_rows=args.limit_rows)
                ds_label = in_path.stem
                if ds_label in seen_names:
                    ds_label = in_path.name
                if ds_label in seen_names:
                    suffix_n = 2
                    while f"{ds_label}_{suffix_n}" in seen_names:
                        suffix_n += 1
                    ds_label = f"{ds_label}_{suffix_n}"
                seen_names.add(ds_label)
                print(
                    f"==> Loaded input '{in_path.name}' as '{ds_label}': {tbl.num_rows:,} rows × {tbl.num_columns} cols",
                    flush=True,
                )
                work_items.append((ds_label, tbl, None, False))

        for ds_name, table, part_override, is_seeded in work_items:
            ds_dir = tmp_root / ds_name
            ds_dir.mkdir(parents=True, exist_ok=True)
            spec = prepare_dataset(
                ds_name,
                table,
                ds_dir,
                part_rows_override=part_override,
                is_seeded_seek_scenario=is_seeded,
            )
            datasets_meta.append(
                {
                    "name": spec.name,
                    "rows": spec.rows,
                    "cols": spec.cols,
                    "ipc_bytes": spec.ipc_bytes,
                    "schema": spec.schema_desc,
                    "min_ts": spec.min_ts,
                    "max_ts": spec.max_ts,
                    "slice_lo_ts": spec.slice_lo_ts,
                    "slice_hi_ts": spec.slice_hi_ts,
                    "slice_1pct_rows": spec.slice_1pct_rows,
                    "symbol_target": spec.symbol_target,
                    "symbol_rows": spec.symbol_rows,
                    "part_rows_override": spec.part_rows_override,
                    "is_seeded_seek_scenario": spec.is_seeded_seek_scenario,
                }
            )

            expected_slice = filter_table_time_range(table, spec.ts_col, spec.slice_lo_ts, spec.slice_hi_ts)
            expected_sym = (
                filter_table_symbol(table, spec.symbol_col, spec.symbol_target)
                if (spec.symbol_col is not None and spec.symbol_target is not None)
                else None
            )
            ref_bbo = compute_reference_book_bbo(table, spec) if spec.is_seeded_seek_scenario else None

            print(
                f"\n=== Benchmarking '{spec.name}' ({spec.rows:,} rows, {spec.cols} cols, "
                f"{spec.ipc_bytes / 1e6:.2f} MB IPC) ===",
                flush=True,
            )

            for codec in selected_codecs:
                for w in workers_list:
                    res = benchmark_one(
                        spec=spec,
                        table=table,
                        expected_slice=expected_slice,
                        expected_sym=expected_sym,
                        ref_bbo=ref_bbo,
                        codec=codec,
                        workers=w,
                        part_rows=args.part_rows,
                        rounds=args.rounds,
                        warmups=args.warmups,
                        competitors=competitors,
                        work_dir=ds_dir,
                    )
                    all_results.append(res)
                    if res["status"] == "ok":
                        print(
                            f"  {codec:18s} w={w}  {res['archive_bytes'] / 1e6:7.3f} MB "
                            f"({res['bytes_per_row']:6.3f} B/row, {res['ratio_vs_ipc']:5.2f}x)  "
                            f"pack={res['pack_median_s']:.3f}s ({res['pack_mrows_s']:.2f}M/s)  "
                            f"unpack={res['unpack_median_s']:.3f}s ({res['unpack_mrows_s']:.2f}M/s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  {codec:18s} w={w}  [{res['status'].upper()}] {res['reason']}",
                            flush=True,
                        )

            # Remove normalized IPC immediately after dataset finishes to keep /tmp lean
            _safe_unlink(spec.ipc_path)

    report = {
        "schema_version": 1,
        "provenance": provenance,
        "config": {
            "mode": "synthetic" if args.synthetic else "inputs",
            "scenarios": selected_scenarios if args.synthetic else None,
            "inputs": [str(p) for p in args.inputs] if args.inputs else None,
            "rows": args.rows if args.synthetic else None,
            "limit_rows": args.limit_rows,
            "codecs": selected_codecs,
            "workers": workers_list,
            "part_rows": args.part_rows,
            "rounds": args.rounds,
            "warmups": args.warmups,
        },
        "competitors": competitors,
        "datasets": datasets_meta,
        "results": all_results,
    }

    md_text = render_markdown_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.out_json}", flush=True)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
        print(f"Wrote Markdown report: {args.out_md}", flush=True)

    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

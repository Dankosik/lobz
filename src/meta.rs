//! Compact metadata codec for L2 frame headers (timestamps, latencies, side
//! counts, update IDs, and sequence counters) built on Pcodec.

use crate::{
    codec::{
        EncodeMode, Frame, gcd, read_pco, read_varint, take, unzig_i64, write_varint, zig_i64,
    },
    error::{Error, Result},
};
use pco::{
    ChunkConfig, DeltaSpec, ModeSpec,
    standalone::{FileDecompressor, simple_compress},
};
use strength_reduce::StrengthReducedU64;

fn write_lane_level(
    out: &mut Vec<u8>,
    values: &mut [i64],
    time: bool,
    delta: bool,
    level: Option<usize>,
) -> Result<()> {
    let Some(&first) = values.first() else {
        return Ok(());
    };
    if values.iter().all(|&x| x == first) {
        out.push(0);
        write_varint(out, zig_i64(first));
        return Ok(());
    }
    let mut unit = 1i64;
    if time {
        let mut common = 0;
        for &v in values.iter() {
            common = gcd(common, v.unsigned_abs());
            if common == 1 {
                break;
            }
        }
        if common > 1
            && let Ok(scaled_unit) = i64::try_from(common)
        {
            unit = scaled_unit;
            for x in values.iter_mut() {
                *x /= unit;
            }
        }
    }
    let varint_buf = if values.len() <= 256 {
        let mut raw = Vec::with_capacity(values.len() * 2 + 8);
        write_varint(&mut raw, unit as u64);
        if delta {
            let mut prev = 0i64;
            for &x in values.iter() {
                write_varint(&mut raw, zig_i64(x.wrapping_sub(prev)));
                prev = x;
            }
        } else {
            for &x in values.iter() {
                write_varint(&mut raw, zig_i64(x));
            }
        }
        Some(raw)
    } else {
        None
    };

    if values.len() <= 16
        && let Some(raw) = varint_buf
    {
        out.push(if delta { 3 } else { 1 });
        out.extend_from_slice(&raw);
        return Ok(());
    }

    let mut cfg = ChunkConfig::default()
        .with_delta_spec(if delta {
            DeltaSpec::Auto
        } else {
            DeltaSpec::NoOp
        })
        .with_mode_spec(if time {
            ModeSpec::Auto
        } else {
            ModeSpec::Classic
        });
    if let Some(lvl) = level {
        cfg = cfg.with_compression_level(lvl);
    }
    let bytes = simple_compress(values, &cfg)?;
    if let Some(raw) = varint_buf
        && raw.len() <= 12 + bytes.len()
    {
        out.push(if delta { 3 } else { 1 });
        out.extend_from_slice(&raw);
        return Ok(());
    }
    let len = u32::try_from(bytes.len())
        .map_err(|_| Error::LimitExceeded("metadata lane exceeds u32 length"))?;
    out.push(2);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&unit.to_le_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

fn write_lane(out: &mut Vec<u8>, values: &mut [i64], time: bool, delta: bool) -> Result<()> {
    write_lane_level(out, values, time, delta, None)
}

fn count(src: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(src)?) as usize)
}

fn read_lane(src: &mut &[u8], values: &mut [i64]) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let mode = take::<1>(src)?[0];
    match mode {
        0 => {
            let val = unzig_i64(read_varint(src)?);
            values.fill(val);
            Ok(())
        }
        1 | 3 => {
            let unit_u = read_varint(src)?;
            let unit = i64::try_from(unit_u)
                .ok()
                .filter(|&u| u >= 1)
                .ok_or_else(|| Error::corrupt("invalid metadata time unit"))?;
            if mode == 3 {
                let mut prev = 0i64;
                for x in values.iter_mut() {
                    prev = prev.wrapping_add(unzig_i64(read_varint(src)?));
                    *x = prev;
                }
            } else {
                for x in values.iter_mut() {
                    *x = unzig_i64(read_varint(src)?);
                }
            }
            if unit > 1 {
                for x in values {
                    *x = x
                        .checked_mul(unit)
                        .ok_or_else(|| Error::corrupt("metadata scale overflow"))?;
                }
            }
            Ok(())
        }
        2 => {
            let length = count(src)?;
            let unit = i64::from_le_bytes(take(src)?);
            if unit < 1 {
                return Err(Error::corrupt("invalid metadata time unit"));
            }
            let (blob, rest) = src
                .split_at_checked(length)
                .ok_or_else(|| Error::corrupt("truncated metadata column"))?;
            *src = rest;
            let (file, body) = FileDecompressor::new(blob)?;
            read_pco(&file, body, values)?;
            if unit > 1 {
                for x in values {
                    *x = x
                        .checked_mul(unit)
                        .ok_or_else(|| Error::corrupt("metadata scale overflow"))?;
                }
            }
            Ok(())
        }
        _ => Err(Error::corrupt("invalid metadata lane encoding tag")),
    }
}

fn interval(rows: &[Frame]) -> u64 {
    let mut sample: Vec<_> = rows
        .array_windows::<2>()
        .take(8192)
        .filter_map(|[prev, next]| next.ts.checked_sub(prev.ts).filter(|&v| v > 0))
        .collect();
    sample.sort_unstable();
    sample
        .chunk_by(|x, y| x == y)
        .max_by_key(|s| s.len())
        .map_or(1, |s| s[0])
}

fn tag(src: &mut &[u8]) -> Result<u8> {
    Ok(take::<1>(src)?[0])
}

const N: usize = 16;
const PROBE_THRESHOLD: usize = 32_768;
const PROBE_WINDOW: usize = 4_096;

fn grouped_level(
    values: &[i64],
    groups: &[u8],
    time: bool,
    delta: bool,
    level: Option<usize>,
) -> Result<Vec<u8>> {
    let mut counts = [0usize; N];
    for &g in groups {
        counts[usize::from(g)] += 1;
    }
    let mut offsets = [0usize; N];
    let mut total = 0usize;
    for (off, &cnt) in offsets.iter_mut().zip(&counts) {
        *off = total;
        total += cnt;
    }
    let mut flat = vec![0i64; total];
    let mut cursors = offsets;
    for (&g, &x) in groups.iter().zip(values) {
        let idx = usize::from(g);
        flat[cursors[idx]] = x;
        cursors[idx] += 1;
    }
    let mut dst = Vec::new();
    for (off, cnt) in offsets.into_iter().zip(counts) {
        write_lane_level(&mut dst, &mut flat[off..off + cnt], time, delta, level)?;
    }
    Ok(dst)
}

fn grouped_self_level<const K: usize>(
    values: &[i64],
    groups: &[u8],
    time: bool,
    delta: bool,
    level: Option<usize>,
) -> Result<Vec<u8>> {
    let mut counts = [0usize; K];
    for &g in groups {
        counts[usize::from(g)] += 1;
    }
    let mut offsets = [0usize; K];
    let mut total = 0usize;
    for (off, &cnt) in offsets.iter_mut().zip(&counts) {
        *off = total;
        total += cnt;
    }
    let mut flat = vec![0i64; total];
    let mut cursors = offsets;
    for (&g, &x) in groups.iter().zip(values) {
        let idx = usize::from(g);
        flat[cursors[idx]] = x;
        cursors[idx] += 1;
    }
    let mut dst = Vec::new();
    for (off, cnt) in offsets.into_iter().zip(counts) {
        let blen = u32::try_from(cnt)
            .map_err(|_| Error::LimitExceeded("causal metadata bucket exceeds u32"))?;
        dst.extend_from_slice(&blen.to_le_bytes());
        write_lane_level(&mut dst, &mut flat[off..off + cnt], time, delta, level)?;
    }
    Ok(dst)
}

fn read_buckets<const K: usize>(src: &mut &[u8], total_expected: usize) -> Result<[Vec<i64>; K]> {
    let mut buckets: [Vec<i64>; K] = std::array::from_fn(|_| Vec::new());
    let mut sum = 0usize;
    for b in &mut buckets {
        let blen = count(src)?;
        sum = sum
            .checked_add(blen)
            .filter(|&s| s <= total_expected)
            .ok_or_else(|| Error::corrupt("causal metadata bucket lengths exceed frame count"))?;
        b.resize(blen, 0);
        read_lane(src, b)?;
    }
    if sum != total_expected {
        return Err(Error::corrupt("causal metadata bucket length sum mismatch"));
    }
    Ok(buckets)
}

fn select_mode(
    out: &mut Vec<u8>,
    rows: &[Frame],
    encoding: EncodeMode,
    modes: &[u8],
    mut encode: impl FnMut(&[Frame], u8, Option<usize>) -> Result<Option<Vec<u8>>>,
) -> Result<()> {
    let mut best_mode = modes[0];
    let mut best_bytes: Option<Vec<u8>> = None;

    // Keep Fast's v1 selection, including its 3% tie break, byte-for-byte.
    let probe = rows.len() > PROBE_THRESHOLD && modes.len() > 1;
    if probe && encoding == EncodeMode::Fast {
        debug_assert!(modes.len() <= 4);
        let w0_start = rows.len() / 6;
        let w1_start = (2 * rows.len()) / 3;
        let w0 = &rows[w0_start..w0_start + PROBE_WINDOW];
        let w1 = &rows[w1_start..w1_start + PROBE_WINDOW];
        let mut probe_lens = [usize::MAX; 4];
        let mut min_probe = usize::MAX;
        for (idx, &m) in modes.iter().enumerate() {
            if let (Some(b0), Some(b1)) = (encode(w0, m, Some(6))?, encode(w1, m, Some(6))?) {
                let len = b0.len() + b1.len();
                probe_lens[idx] = len;
                min_probe = min_probe.min(len);
            }
        }
        let cutoff = min_probe.saturating_mul(103) / 100;
        for (idx, &m) in modes.iter().enumerate() {
            if probe_lens[idx] <= cutoff
                && let Some(bytes) = encode(rows, m, None)?
                && best_bytes
                    .as_ref()
                    .is_none_or(|cur| bytes.len() < cur.len())
            {
                best_mode = m;
                best_bytes = Some(bytes);
            }
        }
    } else if probe {
        // Optimal samples one window away from the initial snapshot.
        // A later clock reset can invalidate the winner, so retain the
        // full selection below if that transform fails.
        let start = rows.len() / 6;
        let probe = &rows[start..start + PROBE_WINDOW];
        let mut min_probe = usize::MAX;
        for &m in modes {
            if let Some(bytes) = encode(probe, m, Some(4))?
                && bytes.len() < min_probe
            {
                best_mode = m;
                min_probe = bytes.len();
            }
        }
        best_bytes = encode(rows, best_mode, None)?;
    }
    if best_bytes.is_none() {
        for &m in modes {
            if let Some(bytes) = encode(rows, m, None)?
                && best_bytes
                    .as_ref()
                    .is_none_or(|cur| bytes.len() < cur.len())
            {
                best_mode = m;
                best_bytes = Some(bytes);
            }
        }
    }

    out.push(best_mode);
    if let Some(bytes) = best_bytes {
        out.extend_from_slice(&bytes);
    }
    Ok(())
}

fn spread(src: &mut &[u8], values: &mut [i64], groups: &[u8]) -> Result<()> {
    let mut offsets = [0usize; N];
    for &g in groups {
        offsets[usize::from(g)] += 1;
    }
    let mut lanes = vec![0i64; values.len()];
    let mut pos = 0;
    for off in &mut offsets {
        let end = pos + *off;
        read_lane(src, &mut lanes[pos..end])?;
        *off = pos;
        pos = end;
    }
    for (x, &g) in values.iter_mut().zip(groups) {
        let offset = &mut offsets[usize::from(g)];
        *x = lanes[*offset];
        *offset += 1;
    }
    Ok(())
}

fn lag_group(r: &Frame) -> u8 {
    let n = u64::from(r.bids) + u64::from(r.asks);
    n.ilog2().min(7) as u8
}

fn count_group(total: u64) -> u8 {
    if total < 8 {
        total as u8
    } else {
        (5 + total.ilog2()).min(15) as u8
    }
}

fn dt_group(rows: &[Frame], i: usize) -> u8 {
    if i == 0 {
        return 0;
    }
    let dt = rows[i].ts.wrapping_sub(rows[i - 1].ts);
    if dt == 0 {
        0
    } else {
        (1 + dt.ilog2()).min(15) as u8
    }
}

// For closely spaced clock ticks the previous receipt time may be a
// better predictor than the minimum lag in the part. Store the residual
// even on clock resets. Wrapping makes negative jumps unambiguous.
fn queue_lag(
    rows: &[Frame],
    values: &mut [i64],
    groups: &mut Vec<u8>,
    level: Option<usize>,
) -> Result<Vec<u8>> {
    let floor = rows
        .iter()
        .map(|r| r.cts.wrapping_sub(r.ts) as i64)
        .min()
        .unwrap_or(0);
    groups.clear();
    let mut previous = 0u64;
    for (i, (v, r)) in values.iter_mut().zip(rows).enumerate() {
        let predicted = if i == 0 {
            0
        } else {
            floor.max(previous.wrapping_sub(r.ts) as i64)
        };
        *v = (r.cts.wrapping_sub(r.ts) as i64).wrapping_sub(predicted);
        groups.push(dt_group(rows, i));
        previous = r.cts;
    }
    let mut out = floor.to_le_bytes().to_vec();
    out.extend(grouped_level(values, groups, true, false, level)?);
    Ok(out)
}

fn read_queue_lag(
    data: &mut &[u8],
    rows: &mut [Frame],
    values: &mut [i64],
    groups: &mut Vec<u8>,
) -> Result<()> {
    let floor = i64::from_le_bytes(take(data)?);
    groups.clear();
    groups.extend((0..rows.len()).map(|i| dt_group(rows, i)));
    spread(data, values, groups)?;
    let mut previous = 0u64;
    for (i, (r, &residual)) in rows.iter_mut().zip(values.iter()).enumerate() {
        let predicted = if i == 0 {
            0
        } else {
            floor.max(previous.wrapping_sub(r.ts) as i64)
        };
        r.cts = r.ts.wrapping_add_signed(predicted.wrapping_add(residual));
        previous = r.cts;
    }
    Ok(())
}

#[inline]
fn div_round_i128(num: i128, den: i128) -> i128 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    }
}

fn elapsed_group(rows: &[Frame], i: usize, step: StrengthReducedU64) -> u8 {
    if i == 0 {
        return 0;
    }
    let delta = rows[i].cts.wrapping_sub(rows[i - 1].cts);
    (delta.saturating_mul(8) / step).min(15) as u8
}

fn sequence_group(rows: &[Frame], i: usize, step: StrengthReducedU64, total: u64) -> u8 {
    let elapsed = elapsed_group(rows, i, step) / 4;
    let count = match total {
        0..=1 => 0,
        2..=3 => 1,
        4..=8 => 2,
        _ => 3,
    };
    4 * elapsed + count
}

fn forecast(rows: &[Frame], i: usize) -> u64 {
    if i < 2 {
        return 0;
    }
    let first = rows[i.saturating_sub(33)];
    let prev = rows[i - 1];
    let span = prev.cts.wrapping_sub(first.cts);
    let elapsed = rows[i].cts.wrapping_sub(prev.cts);
    let ds = prev.seq.wrapping_sub(first.seq);
    if span == 0 || elapsed > span || ds > i64::MAX as u64 {
        return 0;
    }
    ((u128::from(ds) * u128::from(elapsed)) / u128::from(span)) as u64
}

// Mode 3 splits both sets of mode 2 buckets at repeated timestamps.
fn write_side_counts<const B: usize, const A: usize>(
    buf: &mut Vec<u8>,
    slice: &[Frame],
    vals: &mut [i64],
    groups: &mut Vec<u8>,
    level: Option<usize>,
) -> Result<()> {
    let mut pb = 0u32;
    let mut pa = 0u32;
    for (i, (x, r)) in vals.iter_mut().zip(slice).enumerate() {
        let repeat = u32::from(B == 16 && i > 0 && r.ts == slice[i - 1].ts);
        *x = i64::from(r.bids);
        groups.push((pb.min(3) + 4 * u32::from(pa > 0) + 8 * repeat) as u8);
        pb = r.bids;
        pa = r.asks;
    }
    buf.extend(grouped_self_level::<B>(vals, groups, false, false, level)?);
    groups.clear();
    pa = 0;
    for (i, (x, r)) in vals.iter_mut().zip(slice).enumerate() {
        let repeat = u32::from(B == 16 && i > 0 && r.ts == slice[i - 1].ts);
        *x = i64::from(r.asks);
        groups.push((r.bids.min(2) + 3 * pa.min(2) + 9 * repeat) as u8);
        pa = r.asks;
    }
    buf.extend(grouped_self_level::<A>(vals, groups, false, false, level)?);
    Ok(())
}

fn read_side_counts<const B: usize, const A: usize>(
    data: &mut &[u8],
    rows: &mut [Frame],
) -> Result<()> {
    let bid_buckets = read_buckets::<B>(data, rows.len())?;
    let ask_buckets = read_buckets::<A>(data, rows.len())?;
    let mut bc = [0usize; B];
    let mut ac = [0usize; A];
    let mut pb = 0u32;
    let mut pa = 0u32;
    let mut previous_ts = None;
    for r in rows {
        let repeat = u32::from(B == 16 && previous_ts == Some(r.ts));
        previous_ts = Some(r.ts);
        let gb = (pb.min(3) + 4 * u32::from(pa > 0) + 8 * repeat) as usize;
        let bv = *bid_buckets[gb]
            .get(bc[gb])
            .ok_or_else(|| Error::corrupt("causal bid bucket underflow"))?;
        bc[gb] += 1;
        r.bids = u32::try_from(bv).map_err(|_| Error::corrupt("negative bid count"))?;
        let ga = (r.bids.min(2) + 3 * pa.min(2) + 9 * repeat) as usize;
        let av = *ask_buckets[ga]
            .get(ac[ga])
            .ok_or_else(|| Error::corrupt("causal ask bucket underflow"))?;
        ac[ga] += 1;
        r.asks = u32::try_from(av).map_err(|_| Error::corrupt("negative ask count"))?;
        if r.asks == 0 && r.bids == 0 {
            return Err(Error::corrupt("empty L2 frame"));
        }
        pb = r.bids;
        pa = r.asks;
    }
    Ok(())
}

pub(crate) fn pack(rows: &[Frame], encoding: EncodeMode) -> Result<Vec<u8>> {
    let n_u32 =
        u32::try_from(rows.len()).map_err(|_| Error::LimitExceeded("frame count exceeds u32"))?;
    let mut out = n_u32.to_le_bytes().to_vec();
    let step = interval(rows);
    let step_div = StrengthReducedU64::new(step);
    out.extend_from_slice(&step.to_le_bytes());

    let mut v = vec![0i64; rows.len()];
    let mut phases = Vec::new();
    let mut groups = Vec::with_capacity(rows.len());

    // 1. Primary timestamps (0: delta, 1: tick+phase, 2: centered grid PLL, 3: step-PLL)
    let ts_modes: &[u8] = if step > 1 && !rows.is_empty() && i64::try_from(step).is_ok() {
        &[0, 1, 2, 3]
    } else {
        &[0, 1]
    };
    select_mode(&mut out, rows, encoding, ts_modes, |slice, mode, level| {
        let vals = &mut v[..slice.len()];
        let mut buf = Vec::new();
        match mode {
            0 => {
                let mut prev = 0u64;
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = r.ts.wrapping_sub(prev) as i64;
                    prev = r.ts;
                }
                write_lane_level(&mut buf, vals, true, false, level)?;
                Ok(Some(buf))
            }
            1 => {
                let mut prev = 0u64;
                let origin = slice.first().map_or(0, |r| r.ts.wrapping_sub(step / 2));
                buf.extend_from_slice(&origin.to_le_bytes());
                if phases.len() < slice.len() {
                    phases.resize(slice.len(), 0);
                }
                let ph = &mut phases[..slice.len()];
                for ((x, p), r) in vals.iter_mut().zip(ph.iter_mut()).zip(slice) {
                    let (tick, phase) =
                        StrengthReducedU64::div_rem(r.ts.wrapping_sub(origin), step_div);
                    *x = tick.wrapping_sub(prev) as i64;
                    prev = tick;
                    *p = phase as i64;
                }
                write_lane_level(&mut buf, vals, false, false, level)?;
                write_lane_level(&mut buf, ph, true, false, level)?;
                Ok(Some(buf))
            }
            2 => {
                let origin = slice[0].ts;
                let s = i128::from(step);
                if phases.len() < slice.len() {
                    phases.resize(slice.len(), 0);
                }
                let rems = &mut phases[..slice.len()];
                let mut prev_t = 0i128;
                for ((x, rem_out), r) in vals.iter_mut().zip(rems.iter_mut()).zip(slice) {
                    let rel = i128::from(r.ts) - i128::from(origin);
                    let t = div_round_i128(rel, s);
                    let rem = rel - t * s;
                    let dt = t - prev_t;
                    prev_t = t;
                    let (Ok(dt64), Ok(rem64)) = (i64::try_from(dt), i64::try_from(rem)) else {
                        return Ok(None);
                    };
                    *x = dt64;
                    *rem_out = rem64;
                }
                buf.extend_from_slice(&origin.to_le_bytes());
                write_lane_level(&mut buf, vals, false, false, level)?;
                write_lane_level(&mut buf, rems, true, true, level)?;
                Ok(Some(buf))
            }
            _ => {
                let origin = slice[0].ts;
                let s = i128::from(step);
                if phases.len() < slice.len() {
                    phases.resize(slice.len(), 0);
                }
                let errs = &mut phases[..slice.len()];
                let mut prev_ts = origin;
                for ((x, err_out), r) in vals.iter_mut().zip(errs.iter_mut()).zip(slice) {
                    let d = i128::from(r.ts.wrapping_sub(prev_ts) as i64);
                    prev_ts = r.ts;
                    let k = div_round_i128(d, s);
                    let err = d - k * s;
                    let (Ok(k64), Ok(e64)) = (i64::try_from(k), i64::try_from(err)) else {
                        return Ok(None);
                    };
                    *x = k64;
                    *err_out = e64;
                }
                buf.extend_from_slice(&origin.to_le_bytes());
                write_lane_level(&mut buf, vals, false, false, level)?;
                write_lane_level(&mut buf, errs, true, false, level)?;
                Ok(Some(buf))
            }
        }
    })?;
    drop(phases);

    // 2. Side counts and snapshot flag. Mode 3 splits mode 2 by repeated timestamps.
    for r in rows {
        if r.snap > 1 || (r.bids == 0 && r.asks == 0) {
            return Err(Error::invalid_input(
                "invalid frame counts or snapshot flag",
            ));
        }
    }
    let long_optimal = encoding == EncodeMode::Optimal && rows.len() > PROBE_THRESHOLD;
    let sides: &[u8] = if !long_optimal {
        &[0, 1, 2]
    } else if rows.windows(2).any(|p| p[0].ts == p[1].ts) {
        &[3]
    } else {
        // Without repeats, mode 3 is mode 2 plus 17 empty length fields.
        &[2]
    };
    select_mode(&mut out, rows, encoding, sides, |slice, mode, level| {
        let vals = &mut v[..slice.len()];
        groups.clear();
        let mut buf = Vec::new();
        match mode {
            0 => {
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = i64::from(r.bids) | (i64::from(r.snap) << 32);
                    groups.push(r.bids.min(2) as u8);
                }
                write_lane_level(&mut buf, vals, false, false, level)?;
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = i64::from(r.asks);
                }
                buf.extend(grouped_level(vals, &groups, false, false, level)?);
            }
            1 => {
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = i64::from(r.snap);
                }
                write_lane_level(&mut buf, vals, false, false, level)?;
                let mut prev_tot = 1u64;
                for (x, r) in vals.iter_mut().zip(slice) {
                    let n = u64::from(r.bids) + u64::from(r.asks);
                    *x = n as i64 - 1;
                    groups.push(count_group(prev_tot));
                    prev_tot = n;
                }
                buf.extend(grouped_self_level::<16>(
                    vals, &groups, false, false, level,
                )?);
                groups.clear();
                for (x, r) in vals.iter_mut().zip(slice) {
                    let n = u64::from(r.bids) + u64::from(r.asks);
                    *x = i64::from(r.bids);
                    groups.push(count_group(n));
                }
                buf.extend(grouped_level(vals, &groups, false, false, level)?);
            }
            _ => {
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = i64::from(r.snap);
                }
                write_lane_level(&mut buf, vals, false, false, level)?;
                if mode == 3 {
                    write_side_counts::<16, 18>(&mut buf, slice, vals, &mut groups, level)?;
                } else {
                    write_side_counts::<8, 9>(&mut buf, slice, vals, &mut groups, level)?;
                }
            }
        }
        Ok(Some(buf))
    })?;

    // 3. Latency (cts - ts): 0: single lane, 1: lag_group, 2: d_lag | dt_group, 3: queue lag
    let lag_const = rows.first().is_none_or(|first| {
        let lag0 = first.cts.wrapping_sub(first.ts);
        rows.iter().all(|r| r.cts.wrapping_sub(r.ts) == lag0)
    });
    let lag_modes: &[u8] = if lag_const {
        &[0]
    } else if encoding == EncodeMode::Fast {
        &[0, 1, 2]
    } else {
        &[0, 1, 2, 3]
    };
    select_mode(&mut out, rows, encoding, lag_modes, |slice, mode, level| {
        let vals = &mut v[..slice.len()];
        match mode {
            0 => {
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = r.cts.wrapping_sub(r.ts) as i64;
                }
                let mut buf = Vec::new();
                write_lane_level(&mut buf, vals, true, true, level)?;
                Ok(Some(buf))
            }
            1 => {
                groups.clear();
                for (x, r) in vals.iter_mut().zip(slice) {
                    *x = r.cts.wrapping_sub(r.ts) as i64;
                    groups.push(lag_group(r));
                }
                Ok(Some(grouped_level(vals, &groups, true, true, level)?))
            }
            3 => Ok(Some(queue_lag(slice, vals, &mut groups, level)?)),
            _ => {
                groups.clear();
                let mut prev_lag = 0i64;
                for (i, (x, r)) in vals.iter_mut().zip(slice).enumerate() {
                    let lag = r.cts.wrapping_sub(r.ts) as i64;
                    *x = lag.wrapping_sub(prev_lag);
                    prev_lag = lag;
                    groups.push(dt_group(slice, i));
                }
                Ok(Some(grouped_level(vals, &groups, true, false, level)?))
            }
        }
    })?;

    // 4. Update ID
    let mut prev = 0u64;
    for (x, r) in v.iter_mut().zip(rows) {
        *x = r.u.wrapping_sub(prev) as i64;
        prev = r.u;
    }
    write_lane(&mut out, &mut v, false, false)?;

    // 5. Sequence number. Modes 3 and 4 group dseq-total by size or by elapsed time and size.
    let seq_all_zero = rows.iter().all(|r| r.seq == 0);
    let seq_modes: &[u8] = if seq_all_zero {
        &[0]
    } else if long_optimal {
        &[0, 1, 2, 3, 4]
    } else {
        &[0, 1, 2, 3]
    };
    select_mode(&mut out, rows, encoding, seq_modes, |slice, mode, level| {
        let vals = &mut v[..slice.len()];
        let mut p = 0u64;
        for (x, r) in vals.iter_mut().zip(slice) {
            *x = r.seq.wrapping_sub(p) as i64;
            p = r.seq;
        }
        match mode {
            0 => {
                let mut buf = Vec::new();
                write_lane_level(&mut buf, vals, false, false, level)?;
                Ok(Some(buf))
            }
            1 | 2 => {
                groups.clear();
                groups.extend((0..slice.len()).map(|i| elapsed_group(slice, i, step_div)));
                if mode == 2 {
                    for (i, x) in vals.iter_mut().enumerate() {
                        *x = x.wrapping_sub_unsigned(forecast(slice, i));
                    }
                }
                Ok(Some(grouped_level(vals, &groups, false, false, level)?))
            }
            _ => {
                groups.clear();
                for (i, (x, r)) in vals.iter_mut().zip(slice).enumerate() {
                    let tot = u64::from(r.bids) + u64::from(r.asks);
                    *x = x.wrapping_sub_unsigned(tot);
                    groups.push(if mode == 4 {
                        sequence_group(slice, i, step_div, tot)
                    } else {
                        count_group(tot)
                    });
                }
                Ok(Some(grouped_level(vals, &groups, false, false, level)?))
            }
        }
    })?;
    Ok(out)
}

pub(crate) fn unpack(mut data: &[u8], max_rows: usize, version: u8) -> Result<Vec<Frame>> {
    let n = count(&mut data)?;
    if n > max_rows {
        return Err(Error::LimitExceeded("frame header count exceeds row limit"));
    }
    let step = u64::from_le_bytes(take(&mut data)?);
    if step == 0 {
        return Err(Error::corrupt("zero metadata clock period"));
    }
    let mut v = vec![0i64; n];
    let mut rows = vec![Frame::default(); n];

    // 1. Primary timestamps
    let mode = tag(&mut data)?;
    match mode {
        0 => {
            read_lane(&mut data, &mut v)?;
            let mut prev = 0u64;
            for (r, &x) in rows.iter_mut().zip(&v) {
                prev = prev.wrapping_add_signed(x);
                r.ts = prev;
            }
        }
        1 => {
            let origin = u64::from_le_bytes(take(&mut data)?);
            read_lane(&mut data, &mut v)?;
            let mut prev = 0u64;
            for (r, &x) in rows.iter_mut().zip(&v) {
                prev = prev.wrapping_add_signed(x);
                r.ts = prev;
            }
            read_lane(&mut data, &mut v)?;
            for (r, &phase) in rows.iter_mut().zip(&v) {
                if phase as u64 >= step {
                    return Err(Error::corrupt("timestamp phase exceeds clock period"));
                }
                r.ts =
                    r.ts.checked_mul(step)
                        .and_then(|val| val.checked_add(phase as u64))
                        .ok_or_else(|| Error::corrupt("timestamp arithmetic overflow"))?
                        .wrapping_add(origin);
            }
        }
        2 => {
            let origin = u64::from_le_bytes(take(&mut data)?);
            read_lane(&mut data, &mut v)?;
            let mut ticks = Vec::with_capacity(n);
            let mut prev_t = 0i128;
            for &dt in &v {
                prev_t = prev_t
                    .checked_add(i128::from(dt))
                    .ok_or_else(|| Error::corrupt("timestamp tick overflow"))?;
                ticks.push(prev_t);
            }
            read_lane(&mut data, &mut v)?;
            let s = i128::from(step);
            for ((r, &t), &rem) in rows.iter_mut().zip(&ticks).zip(&v) {
                let ts_i128 = t
                    .checked_mul(s)
                    .and_then(|val| val.checked_add(i128::from(origin)))
                    .and_then(|val| val.checked_add(i128::from(rem)))
                    .ok_or_else(|| Error::corrupt("timestamp arithmetic overflow"))?;
                r.ts = u64::try_from(ts_i128)
                    .map_err(|_| Error::corrupt("decoded timestamp out of u64 range"))?;
            }
        }
        3 => {
            let origin = u64::from_le_bytes(take(&mut data)?);
            read_lane(&mut data, &mut v)?;
            let ks = v.clone();
            read_lane(&mut data, &mut v)?;
            let s = i128::from(step);
            let mut prev_ts = origin;
            for ((r, &k), &err) in rows.iter_mut().zip(&ks).zip(&v) {
                let d_i128 = i128::from(k)
                    .checked_mul(s)
                    .and_then(|val| val.checked_add(i128::from(err)))
                    .ok_or_else(|| Error::corrupt("timestamp step arithmetic overflow"))?;
                let d = i64::try_from(d_i128)
                    .map_err(|_| Error::corrupt("timestamp step delta exceeds i64"))?;
                prev_ts = prev_ts.wrapping_add_signed(d);
                r.ts = prev_ts;
            }
        }
        _ => return Err(Error::corrupt("invalid clock encoding mode")),
    }

    // 2. Side counts & snapshot flag
    let mode = tag(&mut data)?;
    let mut groups = Vec::with_capacity(n);
    match mode {
        0 => {
            read_lane(&mut data, &mut v)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                if x as u64 >= 1u64 << 33 {
                    return Err(Error::corrupt("invalid snapshot bit in frame count"));
                }
                r.snap = (x >> 32) as u8;
                r.bids = x as u32;
                groups.push(r.bids.min(2) as u8);
            }
            spread(&mut data, &mut v, &groups)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                r.asks = u32::try_from(x).map_err(|_| Error::corrupt("negative ask count"))?;
                if r.asks == 0 && r.bids == 0 {
                    return Err(Error::corrupt("empty L2 frame"));
                }
            }
        }
        1 => {
            read_lane(&mut data, &mut v)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                if !(0..=1).contains(&x) {
                    return Err(Error::corrupt("invalid snapshot flag"));
                }
                r.snap = x as u8;
            }
            let buckets = read_buckets::<16>(&mut data, n)?;
            let mut cursors = [0usize; 16];
            let mut totals = Vec::with_capacity(n);
            let mut prev_tot = 1u64;
            for _ in 0..n {
                let g = usize::from(count_group(prev_tot));
                let val = *buckets[g]
                    .get(cursors[g])
                    .ok_or_else(|| Error::corrupt("causal total bucket underflow"))?;
                cursors[g] += 1;
                if val < 0 || val as u64 >= (1u64 << 33) {
                    return Err(Error::corrupt("invalid total count in frame header"));
                }
                let tot = val as u64 + 1;
                totals.push(tot);
                groups.push(count_group(tot));
                prev_tot = tot;
            }
            spread(&mut data, &mut v, &groups)?;
            for (i, (r, &x)) in rows.iter_mut().zip(&v).enumerate() {
                r.bids = u32::try_from(x).map_err(|_| Error::corrupt("negative bid count"))?;
                let rem = totals[i]
                    .checked_sub(u64::from(r.bids))
                    .ok_or_else(|| Error::corrupt("bid count exceeds frame total"))?;
                r.asks = u32::try_from(rem).map_err(|_| Error::corrupt("ask count overflow"))?;
                if r.asks == 0 && r.bids == 0 {
                    return Err(Error::corrupt("empty L2 frame"));
                }
            }
        }
        2 | 3 if mode == 2 || version == 2 => {
            read_lane(&mut data, &mut v)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                if !(0..=1).contains(&x) {
                    return Err(Error::corrupt("invalid snapshot flag"));
                }
                r.snap = x as u8;
            }
            if mode == 3 {
                read_side_counts::<16, 18>(&mut data, &mut rows)?;
            } else {
                read_side_counts::<8, 9>(&mut data, &mut rows)?;
            }
        }
        _ => return Err(Error::corrupt("invalid frame count mode")),
    }

    // 3. Latency (cts - ts)
    match tag(&mut data)? {
        0 => {
            read_lane(&mut data, &mut v)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                r.cts = r.ts.wrapping_add_signed(x);
            }
        }
        1 => {
            groups.clear();
            groups.extend(rows.iter().map(lag_group));
            spread(&mut data, &mut v, &groups)?;
            for (r, &x) in rows.iter_mut().zip(&v) {
                r.cts = r.ts.wrapping_add_signed(x);
            }
        }
        2 => {
            groups.clear();
            groups.extend((0..n).map(|i| dt_group(&rows, i)));
            spread(&mut data, &mut v, &groups)?;
            let mut prev_lag = 0i64;
            for (r, &x) in rows.iter_mut().zip(&v) {
                prev_lag = prev_lag.wrapping_add(x);
                r.cts = r.ts.wrapping_add_signed(prev_lag);
            }
        }
        3 if version == 2 => read_queue_lag(&mut data, &mut rows, &mut v, &mut groups)?,
        _ => return Err(Error::corrupt("invalid lag encoding mode")),
    }

    // 4. Update ID
    read_lane(&mut data, &mut v)?;
    let mut prev = 0u64;
    for (r, &x) in rows.iter_mut().zip(&v) {
        prev = prev.wrapping_add_signed(x);
        r.u = prev;
    }

    // 5. Sequence number
    let mode = tag(&mut data)?;
    match mode {
        0 => read_lane(&mut data, &mut v)?,
        1 | 2 => {
            let step_div = StrengthReducedU64::new(step);
            groups.clear();
            groups.extend((0..n).map(|i| elapsed_group(&rows, i, step_div)));
            spread(&mut data, &mut v, &groups)?;
        }
        3 => {
            groups.clear();
            groups.extend(
                rows.iter()
                    .map(|r| count_group(u64::from(r.bids) + u64::from(r.asks))),
            );
            spread(&mut data, &mut v, &groups)?;
        }
        4 if version == 2 => {
            let step_div = StrengthReducedU64::new(step);
            groups.clear();
            groups.extend(rows.iter().enumerate().map(|(i, r)| {
                sequence_group(&rows, i, step_div, u64::from(r.bids) + u64::from(r.asks))
            }));
            spread(&mut data, &mut v, &groups)?;
        }
        _ => return Err(Error::corrupt("invalid sequence encoding mode")),
    }
    prev = 0;
    match mode {
        0 | 1 => {
            for (i, x) in v.into_iter().enumerate() {
                prev = prev.wrapping_add_signed(x);
                rows[i].seq = prev;
            }
        }
        2 => {
            for (i, x) in v.into_iter().enumerate() {
                prev = prev.wrapping_add(forecast(&rows, i));
                prev = prev.wrapping_add_signed(x);
                rows[i].seq = prev;
            }
        }
        3 | 4 => {
            for (i, x) in v.into_iter().enumerate() {
                let tot = u64::from(rows[i].bids) + u64::from(rows[i].asks);
                prev = prev.wrapping_add(tot).wrapping_add_signed(x);
                rows[i].seq = prev;
            }
        }
        _ => unreachable!(),
    }
    if !data.is_empty() {
        return Err(Error::corrupt("trailing metadata bytes"));
    }
    Ok(rows)
}

/// Encodes per-frame `(delta_bids, delta_asks)` counts for a Snapshot-Diff block.
pub(crate) fn pack_diff_counts(diff_frames: &[Frame]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut db: Vec<i64> = diff_frames.iter().map(|f| i64::from(f.bids)).collect();
    let mut da: Vec<i64> = diff_frames.iter().map(|f| i64::from(f.asks)).collect();
    write_lane(&mut out, &mut db, false, false)?;
    write_lane(&mut out, &mut da, false, false)?;
    Ok(out)
}

/// Decodes and validates per-frame `(delta_bids, delta_asks)` counts for a
/// Snapshot-Diff block, returning `(diff_counts, total_diff_rows)`.
pub(crate) fn unpack_diff_counts(
    mut data: &[u8],
    frame_count: usize,
    max_diff_rows: usize,
) -> Result<(Vec<(u32, u32)>, usize)> {
    let mut db = vec![0i64; frame_count];
    let mut da = vec![0i64; frame_count];
    read_lane(&mut data, &mut db)?;
    read_lane(&mut data, &mut da)?;
    if !data.is_empty() {
        return Err(Error::corrupt("trailing snapshot diff count bytes"));
    }
    let mut total = 0usize;
    let mut out = Vec::with_capacity(frame_count);
    for (b, a) in db.into_iter().zip(da) {
        let bu =
            u32::try_from(b).map_err(|_| Error::corrupt("negative snapshot diff bid count"))?;
        let au =
            u32::try_from(a).map_err(|_| Error::corrupt("negative snapshot diff ask count"))?;
        total = total
            .checked_add(bu as usize)
            .and_then(|t| t.checked_add(au as usize))
            .filter(|&t| t <= max_diff_rows)
            .ok_or_else(|| Error::corrupt("snapshot diff row count exceeds block budget"))?;
        out.push((bu, au));
    }
    Ok((out, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_optimal_side_counts_follow_timestamp_repeats() -> Result<()> {
        let mut rows = vec![
            Frame {
                bids: 1,
                ..Frame::default()
            };
            PROBE_THRESHOLD + 1
        ];
        // A constant timestamp delta has a two-byte lane after the clock mode.
        // The frame count, clock period and clock mode occupy 4 + 8 + 1 bytes.
        let count_offset = 4 + 8 + 1 + 2;
        let short = pack(&rows[..PROBE_THRESHOLD], EncodeMode::Optimal)?;
        assert_eq!(short[count_offset], 0);
        let fast = pack(&rows, EncodeMode::Fast)?;
        assert_eq!(fast[count_offset], 0);
        assert_eq!(unpack(&fast, rows.len(), 1)?, rows);
        let repeated = pack(&rows, EncodeMode::Optimal)?;
        assert_eq!(repeated[count_offset], 3);
        assert_eq!(unpack(&repeated, rows.len(), 2)?, rows);
        assert!(unpack(&repeated, rows.len(), 1).is_err());
        for (i, row) in rows.iter_mut().enumerate() {
            row.ts = i as u64 + 1;
            row.cts = row.ts;
        }
        let distinct = pack(&rows, EncodeMode::Optimal)?;
        assert_eq!(distinct[count_offset], 2);
        assert_eq!(unpack(&distinct, rows.len(), 2)?, rows);
        Ok(())
    }

    #[test]
    fn queue_lag_and_elapsed_size_residuals_require_v2() -> Result<()> {
        // One frame at ts=1, with one bid and no asks. Each lane is constant.
        let mut header = 1u32.to_le_bytes().to_vec();
        header.extend_from_slice(&1u64.to_le_bytes());
        header.extend_from_slice(&[0, 0, 2, 0, 0, 2, 0, 0]);
        let expected = [Frame {
            ts: 1,
            cts: 8,
            bids: 1,
            seq: 6,
            ..Frame::default()
        }];
        // First encode lag 7 with queue mode and dseq 6 directly. Then encode
        // lag directly and dseq minus one using the elapsed/size context.
        let mut queue = header.clone();
        queue.push(3);
        queue.extend_from_slice(&7i64.to_le_bytes());
        queue.extend_from_slice(&[0, 14, 0, 0, 0, 0, 12]);
        let mut residual = header;
        residual.extend_from_slice(&[0, 0, 14, 0, 0, 4, 0, 10]);
        for bytes in [queue, residual] {
            assert_eq!(unpack(&bytes, 1, 2)?, expected);
            assert!(unpack(&bytes, 1, 1).is_err());
        }
        Ok(())
    }

    #[test]
    fn lindley_drain_burst_and_reset() -> Result<()> {
        let rows: Vec<Frame> = [
            (100, 112),
            (101, 112),
            (102, 113),
            (110, 115),
            (120, 130),
            (120, 130),
            (99, 114),
            (u64::MAX, 1),
        ]
        .into_iter()
        .map(|(ts, cts)| Frame {
            ts,
            cts,
            bids: 1,
            ..Frame::default()
        })
        .collect();
        let mut v = vec![0; rows.len()];
        let mut groups = Vec::new();
        let encoded = queue_lag(&rows, &mut v, &mut groups, None)?;
        // The last frame has lag +2 through wrapping. The first six
        // predictions are 0, 11, 10, 3, 2 and 10 respectively.
        assert_eq!(&v[..6], &[12, 0, 1, 2, 8, 0]);
        let mut restored: Vec<_> = rows
            .iter()
            .map(|r| Frame {
                ts: r.ts,
                ..Frame::default()
            })
            .collect();
        read_queue_lag(&mut encoded.as_slice(), &mut restored, &mut v, &mut groups)?;
        assert!(rows.iter().zip(&restored).all(|(a, b)| a.cts == b.cts));
        assert!(read_queue_lag(&mut &encoded[..7], &mut restored, &mut v, &mut groups).is_err());
        Ok(())
    }

    #[test]
    fn correlated_clocks_counts_and_counters() -> Result<()> {
        let mut rows = Vec::new();
        let mut seq = 0u64;
        let mut prior = 0u64;
        let mut seed = 1u64;
        for i in 0..40_000u64 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let ts = i * 100 + 1000 + (seed >> 62);
            let n = 1u32 << ((seed >> 48) % 6);
            let bids = (seed as u32) % n;
            let cts = ts - 48 / u64::from(n);
            seq += (cts - prior) * (1 + i / 4000);
            rows.push(Frame {
                ts,
                cts,
                u: i,
                seq,
                bids,
                asks: n - bids,
                snap: 0,
            });
            prior = cts;
        }
        for (mode, version) in [(EncodeMode::Fast, 1), (EncodeMode::Optimal, 2)] {
            let b = pack(&rows, mode)?;
            assert_eq!(unpack(&b, rows.len(), version)?, rows);
        }
        Ok(())
    }

    #[test]
    fn exact_under_clock_resets_and_counter_wrap() -> Result<()> {
        let mut frames = vec![
            Frame {
                ts: u64::MAX,
                cts: 0,
                u: 1,
                seq: u64::MAX,
                snap: 1,
                bids: 500,
                asks: 500,
            },
            Frame {
                ts: 1,
                cts: 1,
                u: 2,
                seq: 0,
                snap: 0,
                bids: 0,
                asks: 1,
            },
            Frame {
                ts: 0,
                cts: u64::MAX,
                u: 0,
                seq: 1,
                snap: 1,
                bids: 1,
                asks: 0,
            },
        ];
        frames.extend((0..10_000u64).map(|i| Frame {
            ts: 1_700_000_000_000_000_000 + i * 10_000_000,
            cts: 1_700_000_000_001_000_000 + i * 10_000_000 + (i % 13) * 1_000,
            u: i + 1,
            seq: i * 57,
            snap: u8::from(i.is_multiple_of(1000)),
            bids: (i % 4) as u32,
            asks: 1 + (i % 7) as u32,
        }));
        for n in [0, 1, 3, frames.len()] {
            let b = pack(&frames[..n], EncodeMode::Optimal)?;
            assert_eq!(unpack(&b, n, 2)?, &frames[..n]);
            assert!(unpack(&b[..b.len() - 1], n, 2).is_err());
            if n > 0 {
                assert!(unpack(&b, n - 1, 2).is_err());
            }
            let mut bad = b;
            bad.push(0);
            assert!(unpack(&bad, n, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn pll_clocks_bursty_counts_dt_lag_and_tot_seq_roundtrip() -> Result<()> {
        // 1. Drifting clock + Hawkes bursts + dseq ≈ bids + asks
        let mut frames = Vec::with_capacity(4096);
        let mut ts = 1_700_000_000_000u64;
        let mut seq = 10_000u64;
        let mut lag = 120i64;
        let mut burst = false;
        for i in 0..4096u64 {
            let dt = if i % 7 == 0 { 0 } else { 100 + (i % 3) };
            ts += dt;
            lag = if dt == 0 {
                lag + 1
            } else {
                (lag + (i % 5) as i64 - 2).max(5)
            };
            if i % 64 == 0 {
                burst = !burst;
            }
            let (bids, asks) = if burst {
                (1 + (i % 8) as u32, 1 + ((i / 2) % 8) as u32)
            } else if i % 4 < 2 {
                (1, 0)
            } else {
                (0, 1)
            };
            seq += u64::from(bids + asks) + (i % 2);
            frames.push(Frame {
                ts,
                cts: ts.wrapping_add_signed(lag),
                u: i,
                seq,
                snap: u8::from(i == 0),
                bids,
                asks,
            });
        }
        let packed = pack(&frames, EncodeMode::Optimal)?;
        assert_eq!(unpack(&packed, frames.len(), 2)?, frames);

        // 2. Pure 1-sided alternating streaks exercising 1-sided Markov counts mode.
        let mut onesided = Vec::with_capacity(2048);
        for i in 0..2048u64 {
            let bid_run = (i / 16).is_multiple_of(2);
            onesided.push(Frame {
                ts: 1_700_000_000_000 + i * 100 + ((i / 5) % 9),
                cts: 1_700_000_000_050 + i * 100 + ((i / 5) % 9),
                u: i,
                seq: 0,
                snap: 0,
                bids: u32::from(bid_run),
                asks: u32::from(!bid_run),
            });
        }
        let packed2 = pack(&onesided, EncodeMode::Optimal)?;
        assert_eq!(unpack(&packed2, onesided.len(), 2)?, onesided);
        Ok(())
    }
}

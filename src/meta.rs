//! Compact metadata codec for L2 frame headers (timestamps, latencies, side
//! counts, update IDs, and sequence counters) built on Pcodec.

use crate::{
    codec::{Frame, gcd, read_pco, take},
    error::{Error, Result},
};
use pco::{
    ChunkConfig, DeltaSpec, ModeSpec,
    standalone::{FileDecompressor, simple_compress},
};

fn write_lane(out: &mut Vec<u8>, values: &mut [i64], time: bool, delta: bool) -> Result<()> {
    let Some(&first) = values.first() else {
        return Ok(());
    };
    if values.iter().all(|&x| x == first) {
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&first.to_le_bytes());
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
    let cfg = ChunkConfig::default()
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
    let bytes = simple_compress(values, &cfg)?;
    let len = u32::try_from(bytes.len())
        .map_err(|_| Error::LimitExceeded("metadata lane exceeds u32 length"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&unit.to_le_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

fn count(src: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(src)?) as usize)
}

fn read_lane(src: &mut &[u8], values: &mut [i64]) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let length = count(src)?;
    let unit = i64::from_le_bytes(take(src)?);
    if length == 0 {
        values.fill(unit);
        return Ok(());
    }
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

fn shortest(out: &mut Vec<u8>, base: &[u8], alternatives: &[Vec<u8>]) {
    let mut chosen = 0u8;
    let mut data = base;
    for (i, alternative) in alternatives.iter().enumerate() {
        if alternative.len() < data.len() {
            chosen = (i + 1) as u8;
            data = alternative.as_slice();
        }
    }
    out.push(chosen);
    out.extend_from_slice(data);
}

const N: usize = 16;

fn grouped(values: &[i64], groups: &[u8], time: bool, delta: bool) -> Result<Vec<u8>> {
    let mut buckets: [Vec<i64>; N] = std::array::from_fn(|_| Vec::new());
    for (&g, &x) in groups.iter().zip(values) {
        buckets[usize::from(g)].push(x);
    }
    let mut dst = Vec::new();
    for b in &mut buckets {
        write_lane(&mut dst, b, time, delta)?;
    }
    Ok(dst)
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

fn elapsed_group(rows: &[Frame], i: usize, step: u64) -> u8 {
    if i == 0 {
        return 0;
    }
    let delta = rows[i].cts.wrapping_sub(rows[i - 1].cts);
    (delta.saturating_mul(8) / step).min(15) as u8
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

pub(crate) fn pack(rows: &[Frame]) -> Result<Vec<u8>> {
    let n_u32 =
        u32::try_from(rows.len()).map_err(|_| Error::LimitExceeded("frame count exceeds u32"))?;
    let mut out = n_u32.to_le_bytes().to_vec();
    let step = interval(rows);
    out.extend_from_slice(&step.to_le_bytes());

    let mut v = vec![0i64; rows.len()];
    let mut prev = 0u64;
    let mut base = Vec::new();
    for (x, r) in v.iter_mut().zip(rows) {
        *x = r.ts.wrapping_sub(prev) as i64;
        prev = r.ts;
    }
    write_lane(&mut base, &mut v, true, false)?;

    let mut alt = Vec::new();
    prev = 0;
    let origin = rows.first().map_or(0, |r| r.ts.wrapping_sub(step / 2));
    alt.extend_from_slice(&origin.to_le_bytes());
    for (x, r) in v.iter_mut().zip(rows) {
        let tick = r.ts.wrapping_sub(origin) / step;
        *x = tick.wrapping_sub(prev) as i64;
        prev = tick;
    }
    write_lane(&mut alt, &mut v, false, false)?;
    for (x, r) in v.iter_mut().zip(rows) {
        *x = (r.ts.wrapping_sub(origin) % step) as i64;
    }
    write_lane(&mut alt, &mut v, true, false)?;
    shortest(&mut out, &base, &[alt]);

    let mut base = Vec::new();
    let mut groups = Vec::with_capacity(rows.len());
    for (x, r) in v.iter_mut().zip(rows) {
        if r.snap > 1 || (r.bids == 0 && r.asks == 0) {
            return Err(Error::invalid_input(
                "invalid frame counts or snapshot flag",
            ));
        }
        *x = i64::from(r.bids) | (i64::from(r.snap) << 32);
        groups.push(r.bids.min(2) as u8);
    }
    write_lane(&mut base, &mut v, false, false)?;
    for (x, r) in v.iter_mut().zip(rows) {
        *x = i64::from(r.asks);
    }
    base.extend(grouped(&v, &groups, false, false)?);

    let mut alt = Vec::new();
    groups.clear();
    for (x, r) in v.iter_mut().zip(rows) {
        let n = u64::from(r.bids) + u64::from(r.asks);
        *x = (n as i64 - 1) | (i64::from(r.snap) << 33);
        groups.push(count_group(n));
    }
    write_lane(&mut alt, &mut v, false, false)?;
    for (x, r) in v.iter_mut().zip(rows) {
        *x = i64::from(r.bids);
    }
    alt.extend(grouped(&v, &groups, false, false)?);
    shortest(&mut out, &base, &[alt]);

    let mut base = Vec::new();
    groups.clear();
    for (x, r) in v.iter_mut().zip(rows) {
        *x = r.cts.wrapping_sub(r.ts) as i64;
        groups.push(lag_group(r));
    }
    let alt = grouped(&v, &groups, true, true)?;
    write_lane(&mut base, &mut v, true, true)?;
    shortest(&mut out, &base, &[alt]);

    prev = 0;
    for (x, r) in v.iter_mut().zip(rows) {
        *x = r.u.wrapping_sub(prev) as i64;
        prev = r.u;
    }
    write_lane(&mut out, &mut v, false, false)?;

    let mut base = Vec::new();
    groups.clear();
    prev = 0;
    for (i, (x, r)) in v.iter_mut().zip(rows).enumerate() {
        *x = r.seq.wrapping_sub(prev) as i64;
        prev = r.seq;
        groups.push(elapsed_group(rows, i, step));
    }
    write_lane(&mut base, &mut v, false, false)?;
    if v.iter().all(|&x| x == 0) {
        shortest(&mut out, &base, &[]);
    } else {
        let alt = grouped(&v, &groups, false, false)?;
        for (i, x) in v.iter_mut().enumerate() {
            *x = x.wrapping_sub_unsigned(forecast(rows, i));
        }
        let predicted = grouped(&v, &groups, false, false)?;
        shortest(&mut out, &base, &[alt, predicted]);
    }
    Ok(out)
}

pub(crate) fn unpack(mut data: &[u8], max_rows: usize) -> Result<Vec<Frame>> {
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

    let mode = tag(&mut data)?;
    if mode > 1 {
        return Err(Error::corrupt("invalid clock encoding mode"));
    }
    let origin = if mode == 1 {
        u64::from_le_bytes(take(&mut data)?)
    } else {
        0
    };
    read_lane(&mut data, &mut v)?;
    let mut prev = 0u64;
    for (r, &x) in rows.iter_mut().zip(&v) {
        prev = prev.wrapping_add_signed(x);
        r.ts = prev;
    }
    if mode == 1 {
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

    let mode = tag(&mut data)?;
    if mode > 1 {
        return Err(Error::corrupt("invalid frame count mode"));
    }
    read_lane(&mut data, &mut v)?;
    let mut groups = Vec::with_capacity(n);
    let mut totals = Vec::new();
    for (r, &x) in rows.iter_mut().zip(&v) {
        if mode == 0 {
            if x as u64 >= 1u64 << 33 {
                return Err(Error::corrupt("invalid snapshot bit in frame count"));
            }
            r.snap = (x >> 32) as u8;
            r.bids = x as u32;
            groups.push(r.bids.min(2) as u8);
        } else {
            if x as u64 >= 1u64 << 34 {
                return Err(Error::corrupt("invalid total count in frame header"));
            }
            r.snap = (x >> 33) as u8;
            let total = (x as u64 & ((1u64 << 33) - 1)) + 1;
            totals.push(total);
            groups.push(count_group(total));
        }
    }
    spread(&mut data, &mut v, &groups)?;
    for (i, (r, &x)) in rows.iter_mut().zip(&v).enumerate() {
        if mode == 0 {
            r.asks = u32::try_from(x).map_err(|_| Error::corrupt("negative ask count"))?;
        } else {
            r.bids = u32::try_from(x).map_err(|_| Error::corrupt("negative bid count"))?;
            let rem = totals[i]
                .checked_sub(u64::from(r.bids))
                .ok_or_else(|| Error::corrupt("bid count exceeds frame total"))?;
            r.asks = u32::try_from(rem).map_err(|_| Error::corrupt("ask count overflow"))?;
        }
        if r.asks == 0 && r.bids == 0 {
            return Err(Error::corrupt("empty L2 frame"));
        }
    }
    drop(totals);

    match tag(&mut data)? {
        0 => read_lane(&mut data, &mut v)?,
        1 => {
            groups.clear();
            groups.extend(rows.iter().map(lag_group));
            spread(&mut data, &mut v, &groups)?;
        }
        _ => return Err(Error::corrupt("invalid lag encoding mode")),
    }
    for (r, &x) in rows.iter_mut().zip(&v) {
        r.cts = r.ts.wrapping_add_signed(x);
    }

    read_lane(&mut data, &mut v)?;
    prev = 0;
    for (r, &x) in rows.iter_mut().zip(&v) {
        prev = prev.wrapping_add_signed(x);
        r.u = prev;
    }

    let mode = tag(&mut data)?;
    match mode {
        0 => read_lane(&mut data, &mut v)?,
        1 | 2 => {
            groups.clear();
            groups.extend((0..n).map(|i| elapsed_group(&rows, i, step)));
            spread(&mut data, &mut v, &groups)?;
        }
        _ => return Err(Error::corrupt("invalid sequence encoding mode")),
    }
    prev = 0;
    for (i, x) in v.into_iter().enumerate() {
        if mode == 2 {
            prev = prev.wrapping_add(forecast(&rows, i));
        }
        prev = prev.wrapping_add_signed(x);
        rows[i].seq = prev;
    }
    if !data.is_empty() {
        return Err(Error::corrupt("trailing metadata bytes"));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let b = pack(&rows)?;
        assert_eq!(unpack(&b, rows.len())?, rows);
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
            let b = pack(&frames[..n])?;
            assert_eq!(unpack(&b, n)?, &frames[..n]);
            assert!(unpack(&b[..b.len() - 1], n).is_err());
            if n > 0 {
                assert!(unpack(&b, n - 1).is_err());
            }
            let mut bad = b;
            bad.push(0);
            assert!(unpack(&bad, n).is_err());
        }
        Ok(())
    }
}

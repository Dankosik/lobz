//! Self-contained synthetic L2 order-book benchmark (works even with `--no-default-features`).
//!
//! Run with:
//! ```sh
//! cargo run --release --example bench_synthetic
//! ```

use lobz::core::{
    BookSlice, EncodeMode, Scratch, decode_book, decode_events, decode_meta, encode_book,
    encode_book_with_mode,
};
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn range(&mut self, n: u64) -> u64 {
        (self.next() >> 16) % n
    }
}

struct SyntheticBook {
    ts: Vec<i64>,
    cts: Vec<i64>,
    u: Vec<i64>,
    is_bid: Vec<bool>,
    price: Vec<f64>,
    qty: Vec<f64>,
}

fn generate_book(target_rows: usize) -> SyntheticBook {
    let mut rng = Rng(0x10B2_2027_0101);
    let mut ts = Vec::with_capacity(target_rows);
    let mut cts = Vec::with_capacity(target_rows);
    let mut u = Vec::with_capacity(target_rows);
    let mut is_bid = Vec::with_capacity(target_rows);
    let mut price = Vec::with_capacity(target_rows);
    let mut qty = Vec::with_capacity(target_rows);

    let mut mid_tick: i64 = 100_000; // 1000.00 with 0.01 tick
    let mut now_ms: i64 = 1_748_736_000_000;
    let mut update_id: i64 = 1;
    let common_lots = [10u64, 25, 50, 100, 250, 500, 1000, 2500];
    let mut bid_qty = vec![0u64; 4096];
    let mut ask_qty = vec![0u64; 4096];
    let origin = mid_tick - 2048;

    // Initial 50-level snapshot per side.
    for d in 0..50i64 {
        let p = mid_tick - 1 - d;
        let q = common_lots[rng.range(common_lots.len() as u64) as usize] * 10;
        bid_qty[(p - origin) as usize] = q;
        ts.push(now_ms);
        cts.push(now_ms - 4);
        u.push(update_id);
        is_bid.push(true);
        price.push(p as f64 / 100.0);
        qty.push(q as f64 / 100.0);
    }
    for d in 0..50i64 {
        let p = mid_tick + 1 + d;
        let q = common_lots[rng.range(common_lots.len() as u64) as usize] * 10;
        ask_qty[(p - origin) as usize] = q;
        ts.push(now_ms);
        cts.push(now_ms - 4);
        u.push(update_id);
        is_bid.push(false);
        price.push(p as f64 / 100.0);
        qty.push(q as f64 / 100.0);
    }

    while ts.len() < target_rows {
        now_ms += 10 + (rng.range(5) as i64);
        update_id += 1;
        if rng.range(40) == 0 {
            mid_tick = (mid_tick + if rng.range(2) == 0 { 1 } else { -1 })
                .clamp(origin + 128, origin + 4096 - 128);
        }
        let lag = 3 + rng.range(6) as i64;
        let n_bids = (1 + rng.range(5)) as usize;
        let n_asks = (1 + rng.range(5)) as usize;

        for (side_bid, count) in [(true, n_bids), (false, n_asks)] {
            let mut offsets: Vec<i64> = Vec::from_fn(count, |_| (rng.range(25) as i64) + 1);
            offsets.sort_unstable();
            offsets.dedup();
            for off in offsets {
                if ts.len() >= target_rows {
                    break;
                }
                let p = if side_bid {
                    mid_tick - off
                } else {
                    mid_tick + off
                };
                let slot = (p - origin) as usize;
                let book = if side_bid { &mut bid_qty } else { &mut ask_qty };
                let old = book[slot];
                let lot = common_lots[rng.range(common_lots.len() as u64) as usize];
                let next = match rng.range(10) {
                    0 => 0,
                    1..=4 => old.saturating_add(lot),
                    5..=7 => old.saturating_sub(lot),
                    _ => lot * (1 + rng.range(20)),
                };
                book[slot] = next;
                ts.push(now_ms);
                cts.push(now_ms - lag);
                u.push(update_id);
                is_bid.push(side_bid);
                price.push(p as f64 / 100.0);
                qty.push(next as f64 / 100.0);
            }
        }
    }

    SyntheticBook {
        ts,
        cts,
        u,
        is_bid,
        price,
        qty,
    }
}

fn main() -> lobz::Result<()> {
    let rows = 500_000;
    let SyntheticBook {
        ts,
        cts,
        u,
        is_bid,
        price,
        qty,
    } = generate_book(rows);
    let raw_bytes = rows * (8 + 8 + 8 + 1 + 8 + 8);
    let slice = BookSlice {
        ts: &ts,
        cts: Some(&cts),
        u: Some(&u),
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    };

    // Warmup
    let compressed = encode_book(&slice)?;
    let restored = decode_book(&compressed, rows)?;
    assert_eq!(restored.ts, ts);
    assert_eq!(restored.cts, cts);
    assert_eq!(restored.u, u);
    assert_eq!(restored.is_bid, is_bid);
    assert!(
        restored
            .price
            .iter()
            .zip(&price)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(
        restored
            .qty
            .iter()
            .zip(&qty)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    let t0 = Instant::now();
    let encoded = encode_book(&slice)?;
    let pack_s = t0.elapsed().as_secs_f64();

    let mut scratch = Scratch::default();
    let t_fast = Instant::now();
    let encoded_fast = encode_book_with_mode(&slice, EncodeMode::Fast, &mut scratch)?;
    let pack_fast_s = t_fast.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let decoded = decode_book(&encoded, rows)?;
    let unpack_s = t1.elapsed().as_secs_f64();
    assert_eq!(decoded.ts.len(), rows);

    let mut ev_rows = 0usize;
    let mut ev_checksum = 0u64;
    let t_ev = Instant::now();
    let _hdr = decode_events(&encoded, rows, |ev| {
        ev_rows += 1;
        ev_checksum = ev_checksum
            .wrapping_add(ev.price_ticks as u64)
            .wrapping_add(ev.qty_lots);
        Ok(())
    })?;
    let ev_s = t_ev.elapsed().as_secs_f64();
    assert_eq!(ev_rows, rows);
    std::hint::black_box(ev_checksum);

    let t_meta = Instant::now();
    let meta = decode_meta(&encoded, rows)?;
    let meta_s = t_meta.elapsed().as_secs_f64();
    assert_eq!(meta.rows, rows);

    println!(
        "Synthetic L2 book: {rows} rows ({:.2} MB raw)",
        raw_bytes as f64 / 1e6
    );
    println!(
        "lobz optimal:      {} bytes ({:.3} B/row, {:.2}x ratio) | {:.3}s ({:.2}M rows/s)",
        encoded.len(),
        encoded.len() as f64 / rows as f64,
        raw_bytes as f64 / encoded.len() as f64,
        pack_s,
        rows as f64 / pack_s / 1e6,
    );
    println!(
        "lobz fast:         {} bytes ({:.3} B/row, {:.2}x ratio) | {:.3}s ({:.2}M rows/s)",
        encoded_fast.len(),
        encoded_fast.len() as f64 / rows as f64,
        raw_bytes as f64 / encoded_fast.len() as f64,
        pack_fast_s,
        rows as f64 / pack_fast_s / 1e6,
    );
    println!(
        "Decode book:       {:.3}s ({:.2}M rows/s)",
        unpack_s,
        rows as f64 / unpack_s / 1e6,
    );
    println!(
        "Decode events:     {:.3}s ({:.2}M rows/s, zero-alloc replay)",
        ev_s,
        rows as f64 / ev_s / 1e6,
    );
    println!(
        "Decode meta:       {:.4}s ({} frames, {:.1}x vs decode_book)",
        meta_s,
        meta.frames.len(),
        unpack_s / meta_s,
    );
    Ok(())
}

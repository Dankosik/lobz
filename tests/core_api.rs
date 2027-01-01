//! Integration and property tests for the Arrow-free `lobz::core` API.

use lobz::{
    Error, Result,
    core::{BookSlice, CORE_MAGIC, CORE_VERSION, decode_book, encode_book},
};
use proptest::prelude::*;

fn assert_f64_bits_eq(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "float bit mismatch at row {i}: {a} vs {b}"
        );
    }
}

#[test]
fn core_roundtrip_exercises_all_quantity_commands_and_ring_wrap() -> Result<()> {
    // Generate > 5,000 rows so the 4,096-entry recent-lot ring wraps around,
    // exercising removals, restores, unchanged levels, opposite lifetime moves,
    // repeated dictionary amounts, deltas, and ask-before-bid frames.
    let n = 6_000usize;
    let mut ts = Vec::with_capacity(n);
    let mut cts = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(n);
    let mut seq = Vec::with_capacity(n);
    let mut snap = Vec::with_capacity(n);
    let mut is_bid = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut qty = Vec::with_capacity(n);

    let mut rng = 0x55AA_1234_9876_0001_u64;
    let lots = [10u64, 25, 50, 100, 333, 1250, 7777];
    let mut levels = [0u64; 64];

    for i in 0..n {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let frame = (i / 6) as i64;
        let t = 1_748_736_000_000 + frame * 100;
        let bid = if frame % 5 == 0 {
            // Ask-first frame layout (like Tardis Bybit feeds)
            i % 6 >= 3
        } else {
            i % 6 < 3
        };
        let slot = ((rng >> 20) as usize) % 32;
        let idx = if bid { slot } else { 32 + slot };
        let old = levels[idx];
        let next = match (rng >> 32) % 9 {
            0 => 0,                                         // remove
            1 => old,                                       // unchanged
            2 => old.saturating_add(lots[i % lots.len()]),  // delta +
            3 => old.saturating_sub(lots[i % lots.len()]),  // delta -
            4 => lots[((rng >> 40) as usize) % lots.len()], // frequent lot
            5 => (rng >> 44) % 999_999 + 1,                 // literal
            _ => old.saturating_add(100),                   // lifetime pair
        };
        levels[idx] = next;

        ts.push(t);
        cts.push(t - ((rng >> 16) % 20) as i64);
        u.push(1000 + frame);
        seq.push(50_000 + frame * 17);
        snap.push(frame == 0);
        is_bid.push(bid);
        let px_ticks = if bid {
            10_000 - slot as u64
        } else {
            10_001 + slot as u64
        };
        price.push(px_ticks as f64 / 100.0);
        qty.push(next as f64 / 1000.0);
    }

    let encoded = encode_book(&BookSlice {
        ts: &ts,
        cts: Some(&cts),
        u: Some(&u),
        seq: Some(&seq),
        is_snapshot: Some(&snap),
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    })?;
    assert_eq!(&encoded[0..4], CORE_MAGIC);
    assert_eq!(encoded[4], CORE_VERSION);

    let decoded = decode_book(&encoded, n)?;
    assert_eq!(decoded.ts, ts);
    assert_eq!(decoded.cts, cts);
    assert_eq!(decoded.u, u);
    assert_eq!(decoded.seq, seq);
    assert_eq!(decoded.is_snapshot, snap);
    assert_eq!(decoded.is_bid, is_bid);
    assert_f64_bits_eq(&decoded.price, &price);
    assert_f64_bits_eq(&decoded.qty, &qty);

    // Enforcing max_rows strictly fails closed with LimitExceeded.
    assert!(matches!(
        decode_book(&encoded, n - 1),
        Err(Error::LimitExceeded(_))
    ));
    Ok(())
}

#[test]
fn core_rejects_header_mutations_truncation_and_trailing_bytes() -> Result<()> {
    let ts = [100i64, 100, 200, 200];
    let is_bid = [true, false, true, false];
    let price = [50.0, 50.5, 49.5, 51.0];
    let qty = [1.25, 2.5, 0.0, 3.75];
    let encoded = encode_book(&BookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    })?;

    // Every strict prefix must be rejected.
    for cut in 0..encoded.len() {
        assert!(
            decode_book(&encoded[..cut], 16).is_err(),
            "accepted prefix {cut}"
        );
    }
    // Appended trailing byte must fail CRC.
    let mut with_tail = encoded.clone();
    with_tail.push(0);
    assert!(matches!(
        decode_book(&with_tail, 16),
        Err(Error::CorruptData(_))
    ));

    // Flipping any byte must fail CRC.
    for pos in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[pos] ^= 0x01;
        assert!(
            decode_book(&flipped, 16).is_err(),
            "accepted bit flip at {pos}"
        );
    }

    // Recomputing CRC after mutating version or reserved flags must still fail.
    for (idx, val) in [(4usize, 2u8), (5, 1), (6, 1), (7, 1)] {
        let mut mutated = encoded[..encoded.len() - 4].to_vec();
        mutated[idx] = val;
        let crc = crc32fast::hash(&mutated);
        mutated.extend_from_slice(&crc.to_le_bytes());
        assert!(
            matches!(decode_book(&mutated, 16), Err(Error::CorruptData(_))),
            "accepted header mutation at byte {idx}"
        );
    }
    Ok(())
}

proptest! {
    #[test]
    fn prop_valid_books_roundtrip_bit_exact(
        rows in prop::collection::vec(
            (
                -1_000_000_000i64..1_000_000_000,
                -50i64..50,
                any::<bool>(),
                100u64..1000,
                0u64..5000,
            ),
            1..200
        )
    ) {
        let n = rows.len();
        let mut ts = Vec::with_capacity(n);
        let mut cts = Vec::with_capacity(n);
        let mut is_bid = Vec::with_capacity(n);
        let mut price = Vec::with_capacity(n);
        let mut qty = Vec::with_capacity(n);
        for (t, lag, bid, p, q) in rows {
            ts.push(t);
            cts.push(t.wrapping_add(lag));
            is_bid.push(bid);
            price.push(p as f64 / 100.0);
            qty.push(q as f64 / 100.0);
        }
        let encoded = encode_book(&BookSlice {
            ts: &ts,
            cts: Some(&cts),
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &is_bid,
            price: &price,
            qty: &qty,
        }).unwrap();
        let decoded = decode_book(&encoded, n).unwrap();
        prop_assert_eq!(decoded.ts, ts);
        prop_assert_eq!(decoded.cts, cts);
        prop_assert_eq!(decoded.is_bid, is_bid);
        for (a, b) in decoded.price.iter().zip(&price) {
            prop_assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in decoded.qty.iter().zip(&qty) {
            prop_assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn prop_arbitrary_bytes_never_panic_core_decoder(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = decode_book(&data, 4096);
    }
}

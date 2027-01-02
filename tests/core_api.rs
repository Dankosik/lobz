//! Integration and property tests for the Arrow-free `lobz::core` API.

use lobz::{
    Error, Result,
    core::{
        BookBbo, BookEvent, BookSlice, CORE_MAGIC, CORE_VERSION, EncodeMode, Frame, MAX_SCALE,
        MAX_TICKS, Scratch, TicksBookSlice, decode_book, decode_book_with, decode_events,
        decode_events_with, decode_events_with_bbo, decode_meta, decode_ticks, encode_book,
        encode_book_with_mode, encode_ticks, encode_ticks_with_mode,
    },
};
use proptest::prelude::*;
use std::collections::BTreeMap;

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
    std::assert_matches!(decode_book(&encoded, n - 1), Err(Error::LimitExceeded(_)));
    std::assert_matches!(
        decode_events(&encoded, n - 1, |_| Ok(())),
        Err(Error::LimitExceeded(_))
    );
    std::assert_matches!(decode_meta(&encoded, n - 1), Err(Error::LimitExceeded(_)));

    // Streaming `decode_events` must match `decode_book` bit-for-bit on both Optimal and Fast.
    let mut scratch = Scratch::default();
    let encoded_fast = encode_book_with_mode(
        &BookSlice {
            ts: &ts,
            cts: Some(&cts),
            u: Some(&u),
            seq: Some(&seq),
            is_snapshot: Some(&snap),
            is_bid: &is_bid,
            price: &price,
            qty: &qty,
        },
        EncodeMode::Fast,
        &mut scratch,
    )?;

    assert_eq!(encoded[4..8], [2, 0x80, 0, 0]);
    assert_eq!(encoded_fast[4..8], [1, 0, 0, 0]);
    // Alternate versions on a populated decoder, including a return to the larger layout.
    for block in [&encoded, &encoded_fast, &encoded] {
        let decoded_fast_or_opt = decode_book_with(block, n, &mut scratch)?;
        assert_eq!(decoded_fast_or_opt.ts, ts);
        assert_eq!(decoded_fast_or_opt.cts, cts);
        assert_eq!(decoded_fast_or_opt.u, u);
        assert_eq!(decoded_fast_or_opt.seq, seq);
        assert_eq!(decoded_fast_or_opt.is_snapshot, snap);
        assert_eq!(decoded_fast_or_opt.is_bid, is_bid);
        assert_f64_bits_eq(&decoded_fast_or_opt.price, &price);
        assert_f64_bits_eq(&decoded_fast_or_opt.qty, &qty);

        let mut events = Vec::with_capacity(n);
        let header = decode_events_with(block, n, &mut scratch, |ev| {
            events.push(ev);
            Ok(())
        })?;
        assert_eq!(header.rows, n);
        assert_eq!(events.len(), n);
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.ts, decoded_fast_or_opt.ts[i]);
            assert_eq!(ev.cts, decoded_fast_or_opt.cts[i]);
            assert_eq!(ev.u, decoded_fast_or_opt.u[i]);
            assert_eq!(ev.seq, decoded_fast_or_opt.seq[i]);
            assert_eq!(ev.is_snapshot, decoded_fast_or_opt.is_snapshot[i]);
            assert_eq!(ev.is_bid, decoded_fast_or_opt.is_bid[i]);
            assert_eq!(ev.p_scale, header.p_scale);
            assert_eq!(ev.q_scale, header.q_scale);
            assert_eq!(
                ev.price_f64().to_bits(),
                decoded_fast_or_opt.price[i].to_bits()
            );
            assert_eq!(ev.qty_f64().to_bits(), decoded_fast_or_opt.qty[i].to_bits());
            assert_eq!(
                header.price_f64(ev.price_ticks).to_bits(),
                decoded_fast_or_opt.price[i].to_bits()
            );
            assert_eq!(
                header.qty_f64(ev.qty_lots).to_bits(),
                decoded_fast_or_opt.qty[i].to_bits()
            );
        }

        // `decode_meta` frames must expand to the exact same per-row metadata.
        let meta = decode_meta(block, n)?;
        assert_eq!(meta.header(), header);
        let mut row = 0usize;
        for f in &meta.frames {
            for b_idx in 0..(f.bids as usize + f.asks as usize) {
                assert_eq!(ts[row], f.ts as i64);
                assert_eq!(cts[row], f.cts as i64);
                assert_eq!(u[row], f.u as i64);
                assert_eq!(seq[row], f.seq as i64);
                assert_eq!(snap[row], f.snap != 0);
                assert_eq!(is_bid[row], b_idx < f.bids as usize);
                row += 1;
            }
        }
        assert_eq!(row, n);
    }

    // Early callback termination stops cleanly and propagates caller error.
    let mut seen = 0usize;
    let err = decode_events(&encoded, n, |_| {
        seen += 1;
        if seen == 7 {
            return Err(Error::InvalidOptions("stop"));
        }
        Ok(())
    });
    assert!(matches!(err, Err(Error::InvalidOptions("stop"))));
    assert_eq!(seen, 7);
    Ok(())
}

#[test]
fn decode_events_with_bbo_matches_independent_book_dense_and_sparse() -> Result<()> {
    // Exercise both a dense grid (span <= 512) and a wide sparse grid (span = 200_001).
    for offsets in [
        vec![0usize, 1, 2, 5, 10],
        vec![0usize, 1, 64, 4097, 65_537, 200_000],
    ] {
        let mut ts = Vec::new();
        let mut is_bid = Vec::new();
        let mut price = Vec::new();
        let mut qty = Vec::new();

        let base = 10_000u64;
        // Sequence: insert bids & asks, shift best bid/ask, remove best, empty bid side,
        // redundant zero removal, re-insert, update nonzero->nonzero.
        let ops: Vec<(i64, bool, usize, f64)> = vec![
            (100, true, offsets[2], 10.0),
            (100, true, offsets[0], 5.0),
            (100, false, offsets[3], 8.0),
            (100, false, offsets[4], 12.0),
            (200, true, offsets[2], 0.0), // removes best bid -> falls back to offsets[0]
            (200, false, offsets[3], 3.5), // nonzero -> nonzero update at best ask
            (300, true, offsets[0], 0.0), // empties bid side -> None
            (300, true, offsets[0], 0.0), // redundant removal -> still None
            (400, true, offsets[1], 7.25), // re-insert bid
            (400, false, offsets[3], 0.0), // removes best ask -> falls back to offsets[4]
            (500, false, offsets[4], 0.0), // empties ask side -> None
        ];
        for (t, bid, off, q) in ops {
            ts.push(t);
            is_bid.push(bid);
            price.push((base + off as u64) as f64 / 100.0);
            qty.push(q);
        }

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

        let mut scratch = Scratch::default();
        let mut bids_book: BTreeMap<u64, u64> = BTreeMap::new();
        let mut asks_book: BTreeMap<u64, u64> = BTreeMap::new();
        let mut observed: Vec<(BookEvent, BookBbo)> = Vec::new();
        let hdr = decode_events_with_bbo(&encoded, ts.len(), &mut scratch, |ev, bbo| {
            observed.push((ev, bbo));
            Ok(())
        })?;
        assert_eq!(observed.len(), ts.len());

        for (ev, bbo) in observed {
            let side_map = if ev.is_bid {
                &mut bids_book
            } else {
                &mut asks_book
            };
            if ev.qty_lots == 0 {
                side_map.remove(&ev.price_ticks);
            } else {
                side_map.insert(ev.price_ticks, ev.qty_lots);
            }
            let exp_bid = bids_book.keys().next_back().copied();
            let exp_ask = asks_book.keys().next().copied();
            assert_eq!(bbo.best_bid_ticks, exp_bid);
            assert_eq!(bbo.best_ask_ticks, exp_ask);
            assert_eq!(
                bbo.best_bid_f64(ev.p_scale).map(f64::to_bits),
                exp_bid.map(|t| hdr.price_f64(t).to_bits())
            );
            assert_eq!(
                bbo.best_ask_f64(ev.p_scale).map(f64::to_bits),
                exp_ask.map(|t| hdr.price_f64(t).to_bits())
            );
            let exp_spread = match (exp_bid, exp_ask) {
                (Some(b), Some(a)) => Some(a as i64 - b as i64),
                _ => None,
            };
            assert_eq!(bbo.spread_ticks(), exp_spread);
        }
    }
    Ok(())
}

#[test]
fn decode_meta_validates_bounds_and_skips_rans_payload() -> Result<()> {
    let ts = [100i64, 100, 200, 200, 300, 300];
    let cts = [98i64, 98, 197, 197, 295, 295];
    let u = [1i64, 1, 2, 2, 3, 3];
    let seq = [10i64, 10, 20, 20, 30, 30];
    let snap = [true, true, false, false, false, false];
    let is_bid = [true, false, true, false, true, false];
    let price = [50.0, 50.5, 49.5, 51.0, 50.0, 50.5];
    let qty = [1.25, 2.5, 0.0, 3.75, 4.0, 1.0];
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

    let meta = decode_meta(&encoded, 16)?;
    assert_eq!(meta.rows, 6);
    assert_eq!(meta.p_scale, 1);
    assert_eq!(meta.q_scale, 2);
    assert_eq!(meta.price_lo, 495);
    assert_eq!(meta.price_step, 5);
    assert_eq!(meta.price_span, 4);
    assert_eq!(
        meta.frames,
        vec![
            Frame {
                ts: 100,
                cts: 98,
                u: 1,
                seq: 10,
                snap: 1,
                bids: 1,
                asks: 1,
            },
            Frame {
                ts: 200,
                cts: 197,
                u: 2,
                seq: 20,
                snap: 0,
                bids: 1,
                asks: 1,
            },
            Frame {
                ts: 300,
                cts: 295,
                u: 3,
                seq: 30,
                snap: 0,
                bids: 1,
                asks: 1,
            },
        ]
    );

    // Mutate header `rows` (bytes 8..12) to mismatch frame total and recompute valid CRC -> must fail.
    let mut bad_rows = encoded[..encoded.len() - 4].to_vec();
    bad_rows[8..12].copy_from_slice(&7u32.to_le_bytes());
    let crc = crc32fast::hash(&bad_rows);
    bad_rows.extend_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        decode_meta(&bad_rows, 16),
        Err(Error::CorruptData(_))
    ));

    // Truncate after the meta section and recompute valid CRC -> must fail envelope check.
    let body_flags = encoded[12];
    let meta_len_pos = 12 + 3 + 8 + 8 + 4;
    let meta_len =
        u32::from_le_bytes(encoded[meta_len_pos..meta_len_pos + 4].try_into().unwrap()) as usize;
    let after_meta = meta_len_pos + 4 + meta_len;
    let mut trunc_after_meta = encoded[..after_meta].to_vec();
    let crc = crc32fast::hash(&trunc_after_meta);
    trunc_after_meta.extend_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        decode_meta(&trunc_after_meta, 16),
        Err(Error::CorruptData(_))
    ));

    // Corrupt a byte inside the frequency-table payload (preserving framing + recomputed CRC):
    // full `decode_book` must reject it, while `decode_meta` still succeeds (proving it skips rANS).
    let after_diff = if body_flags & 1 != 0 {
        let diff_len =
            u32::from_le_bytes(encoded[after_meta..after_meta + 4].try_into().unwrap()) as usize;
        after_meta + 4 + diff_len
    } else {
        after_meta
    };
    let vocab_len =
        u32::from_le_bytes(encoded[after_diff..after_diff + 4].try_into().unwrap()) as usize;
    let freq_len_pos = after_diff + 4 + vocab_len;
    let freq_len =
        u32::from_le_bytes(encoded[freq_len_pos..freq_len_pos + 4].try_into().unwrap()) as usize;
    assert!(freq_len > 2);
    let mut corrupt_freq = encoded[..encoded.len() - 4].to_vec();
    corrupt_freq[freq_len_pos + 4 + freq_len / 2] ^= 0xFF;
    let crc = crc32fast::hash(&corrupt_freq);
    corrupt_freq.extend_from_slice(&crc.to_le_bytes());

    assert!(matches!(
        decode_book(&corrupt_freq, 16),
        Err(Error::CorruptData(_))
    ));
    let meta_still_ok = decode_meta(&corrupt_freq, 16)?;
    assert_eq!(meta_still_ok, meta);
    Ok(())
}

#[test]
fn reused_scratch_switches_between_optimal_fast_and_errors_cleanly() -> Result<()> {
    let ts = [10i64, 10, 20, 20, 30, 30];
    let is_bid = [true, false, true, false, true, false];
    let price = [100.0, 100.5, 99.5, 101.0, 100.0, 100.5];
    let qty = [5.0, 6.0, 0.0, 7.5, 8.0, 2.0];
    let slice = BookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    };

    let fresh_opt = encode_book(&slice)?;
    let fresh_fast = encode_book_with_mode(&slice, EncodeMode::Fast, &mut Scratch::default())?;

    let mut scratch = Scratch::default();
    assert_eq!(
        encode_book_with_mode(&slice, EncodeMode::Fast, &mut scratch)?,
        fresh_fast
    );
    assert_eq!(
        encode_book_with_mode(&slice, EncodeMode::Optimal, &mut scratch)?,
        fresh_opt
    );
    // Intentionally fail on invalid input, then verify both Fast and Optimal still match fresh bytes.
    assert!(
        encode_book_with_mode(
            &BookSlice {
                ts: &[1],
                cts: None,
                u: None,
                seq: None,
                is_snapshot: None,
                is_bid: &[true],
                price: &[f64::NAN],
                qty: &[1.0],
            },
            EncodeMode::Fast,
            &mut scratch,
        )
        .is_err()
    );
    assert_eq!(
        encode_book_with_mode(&slice, EncodeMode::Fast, &mut scratch)?,
        fresh_fast
    );
    assert_eq!(
        encode_book_with_mode(&slice, EncodeMode::Optimal, &mut scratch)?,
        fresh_opt
    );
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
        assert!(
            decode_events(&encoded[..cut], 16, |_| Ok(())).is_err(),
            "decode_events accepted prefix {cut}"
        );
        assert!(
            decode_meta(&encoded[..cut], 16).is_err(),
            "decode_meta accepted prefix {cut}"
        );
    }
    // Appended trailing byte must fail CRC.
    let mut with_tail = encoded.clone();
    with_tail.push(0);
    std::assert_matches!(decode_book(&with_tail, 16), Err(Error::CorruptData(_)));
    std::assert_matches!(
        decode_events(&with_tail, 16, |_| Ok(())),
        Err(Error::CorruptData(_))
    );
    std::assert_matches!(decode_meta(&with_tail, 16), Err(Error::CorruptData(_)));

    // Flipping any byte must fail CRC.
    for pos in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[pos] ^= 0x01;
        assert!(
            decode_book(&flipped, 16).is_err(),
            "accepted bit flip at {pos}"
        );
        assert!(
            decode_meta(&flipped, 16).is_err(),
            "decode_meta accepted bit flip at {pos}"
        );
    }

    // Recomputing CRC after mutating version or reserved flags must still fail.
    let legacy = include_bytes!("fixtures/golden_core.lobc");
    for (source, other_version, flags) in [(encoded.as_slice(), 1, 0x80), (legacy.as_slice(), 2, 0)]
    {
        for (idx, val) in [
            (4usize, 0u8),
            (4, 3),
            (4, other_version),
            (5, flags ^ 0x80),
            (5, flags | 1),
            (6, 1),
            (7, 1),
        ] {
            let mut mutated = source[..source.len() - 4].to_vec();
            mutated[idx] = val;
            let crc = crc32fast::hash(&mutated);
            mutated.extend_from_slice(&crc.to_le_bytes());
            std::assert_matches!(
                decode_book(&mutated, 128),
                Err(Error::CorruptData(_)),
                "accepted header mutation at byte {idx}"
            );
            std::assert_matches!(decode_meta(&mutated, 128), Err(Error::CorruptData(_)));
        }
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
        let slice = BookSlice {
            ts: &ts,
            cts: Some(&cts),
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &is_bid,
            price: &price,
            qty: &qty,
        };
        let mut scratch = Scratch::default();
        for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
            let encoded = encode_book_with_mode(&slice, mode, &mut scratch).unwrap();
            let decoded = decode_book(&encoded, n).unwrap();
            prop_assert_eq!(&decoded.ts, &ts);
            prop_assert_eq!(&decoded.cts, &cts);
            prop_assert_eq!(&decoded.is_bid, &is_bid);
            for (a, b) in decoded.price.iter().zip(&price) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in decoded.qty.iter().zip(&qty) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }

            let mut ev_idx = 0usize;
            let hdr = decode_events_with(&encoded, n, &mut scratch, |ev| {
                assert_eq!(ev.ts, ts[ev_idx]);
                assert_eq!(ev.cts, cts[ev_idx]);
                assert_eq!(ev.is_bid, is_bid[ev_idx]);
                assert_eq!(ev.price_f64().to_bits(), price[ev_idx].to_bits());
                assert_eq!(ev.qty_f64().to_bits(), qty[ev_idx].to_bits());
                ev_idx += 1;
                Ok(())
            }).unwrap();
            prop_assert_eq!(ev_idx, n);
            let meta = decode_meta(&encoded, n).unwrap();
            prop_assert_eq!(meta.header(), hdr);
            let total_from_frames: usize = meta
                .frames
                .iter()
                .map(|f| f.bids as usize + f.asks as usize)
                .sum();
            prop_assert_eq!(total_from_frames, n);
        }
    }

    #[test]
    fn prop_arbitrary_bytes_never_panic_core_decoder(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = decode_book(&data, 4096);
        let _ = decode_ticks(&data, 4096);
        let _ = decode_events(&data, 4096, |_| Ok(()));
        let _ = decode_events_with_bbo(&data, 4096, &mut Scratch::default(), |_, _| Ok(()));
        let _ = decode_meta(&data, 4096);
    }
}

#[test]
fn snapshot_diff_auto_activates_roundtrips_and_rejects_corruption() -> Result<()> {
    // 60 frames of Top-20 periodic snapshots where 90%+ of levels are unchanged,
    // including tail truncation bounce-back and an empty-side transition.
    let mut ts = Vec::new();
    let mut is_bid = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();
    let mut snap = Vec::new();

    for f in 0..60usize {
        let t = 1_700_000_000_000 + f as i64 * 100;
        let shift = (f / 15) as i32;
        // Frame 30 briefly empties the bid side, then restores it on frame 31.
        let n_bids: usize = if f == 30 {
            0
        } else if f % 7 == 0 {
            18
        } else {
            20
        };
        for level in 0..n_bids {
            ts.push(t);
            is_bid.push(true);
            snap.push(true);
            let p = 50_000.0 + f64::from(shift) * 0.5 - (level as f64) * 0.5;
            price.push(p);
            let q = if level == 0 && f % 3 == 0 {
                1.5 + (f % 5) as f64 * 0.25
            } else {
                2.0 + (level % 4) as f64 * 0.5
            };
            qty.push(q);
        }
        let n_asks: usize = if f == 35 { 0 } else { 20 };
        for level in 0..n_asks {
            ts.push(t);
            is_bid.push(false);
            snap.push(true);
            let p = 50_000.5 + f64::from(shift) * 0.5 + (level as f64) * 0.5;
            price.push(p);
            let q = if level == 1 && f % 4 == 0 {
                3.25 + (f % 3) as f64 * 0.5
            } else {
                4.0 + (level % 3) as f64 * 0.25
            };
            qty.push(q);
        }
    }

    let slice = BookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: Some(&snap),
        is_bid: &is_bid,
        price: &price,
        qty: &qty,
    };

    let mut scratch = Scratch::default();
    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        let encoded = encode_book_with_mode(&slice, mode, &mut scratch)?;
        // Verify Snapshot-Diff flag bit 0 is set in body_flags (byte 12).
        assert_eq!(
            encoded[12] & 1,
            1,
            "expected snapshot-diff mode to activate"
        );

        let decoded = decode_book(&encoded, ts.len())?;
        assert_eq!(decoded.ts, ts);
        assert_eq!(decoded.is_bid, is_bid);
        assert_eq!(decoded.is_snapshot, snap);
        assert_f64_bits_eq(&decoded.price, &price);
        assert_f64_bits_eq(&decoded.qty, &qty);

        // decode_meta returns exact original frame bid/ask counts without touching rANS.
        let meta = decode_meta(&encoded, ts.len())?;
        assert_eq!(meta.rows, ts.len());
        assert_eq!(meta.frames.len(), 60);
        assert_eq!(meta.frames[30].bids, 0);
        assert_eq!(meta.frames[35].asks, 0);

        // decode_events_with_bbo matches exact top-of-book on every emitted row.
        let mut emitted = 0usize;
        let mut ev_prices = Vec::with_capacity(ts.len());
        let mut ev_qtys = Vec::with_capacity(ts.len());
        let mut bbos = Vec::with_capacity(ts.len());
        decode_events_with_bbo(&encoded, ts.len(), &mut scratch, |ev, bbo| {
            assert_eq!(ev.ts, ts[emitted]);
            assert_eq!(ev.is_bid, is_bid[emitted]);
            ev_prices.push(ev.price_f64());
            ev_qtys.push(ev.qty_f64());
            bbos.push((ev.p_scale, bbo));
            emitted += 1;
            Ok(())
        })?;
        assert_eq!(emitted, ts.len());
        assert_f64_bits_eq(&ev_prices, &price);
        assert_f64_bits_eq(&ev_qtys, &qty);
        // Check end-of-frame BBO matches actual frame top of book on every frame.
        let mut offset = 0usize;
        for frame in &meta.frames {
            let b = frame.bids as usize;
            let a = frame.asks as usize;
            let end = offset + b + a;
            let (p_scale, bbo) = bbos[end - 1];
            let exp_bid = if b > 0 { Some(price[offset]) } else { None };
            let exp_ask = if a > 0 { Some(price[offset + b]) } else { None };
            assert_eq!(bbo.best_bid_f64(p_scale), exp_bid);
            assert_eq!(bbo.best_ask_f64(p_scale), exp_ask);
            offset = end;
        }
    }

    // Mutate reserved bit in body_flags (byte 12 |= 2) + recompute CRC -> must fail closed.
    let encoded = encode_book(&slice)?;
    let mut bad_flag = encoded[..encoded.len() - 4].to_vec();
    bad_flag[12] |= 2;
    let crc = crc32fast::hash(&bad_flag);
    bad_flag.extend_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        decode_book(&bad_flag, ts.len()),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&bad_flag, ts.len()),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

#[test]
fn short_blocks_and_empty_rans_lanes_roundtrip() -> Result<()> {
    // 1-row block and constant-value 4-row block exercise empty/const rANS lanes and default clusters.
    let one = BookSlice {
        ts: &[1_700_000_000_000],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true],
        price: &[42.25],
        qty: &[10.0],
    };
    let enc_one = encode_book(&one)?;
    let dec_one = decode_book(&enc_one, 16)?;
    assert_eq!(dec_one.price, vec![42.25]);
    assert_eq!(dec_one.qty, vec![10.0]);

    let repeat = BookSlice {
        ts: &[10, 20, 30, 40],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, true, true, true],
        price: &[100.0; 4],
        qty: &[5.0; 4],
    };
    let enc_rep = encode_book(&repeat)?;
    let dec_rep = decode_book(&enc_rep, 16)?;
    assert_eq!(dec_rep.ts, vec![10, 20, 30, 40]);
    assert_eq!(dec_rep.price, vec![100.0; 4]);
    assert_eq!(dec_rep.qty, vec![5.0; 4]);
    Ok(())
}

#[test]
fn high_precision_scales_and_exact_ticks_api_roundtrip() -> Result<()> {
    // 1. Meme-coin f64 prices with 12 and 18 decimal places.
    let ts = [100i64, 100, 200, 200];
    let is_bid = [true, false, true, false];
    let meme_price = [
        0.000_000_009_123,
        0.000_000_009_124,
        0.000_000_009_122,
        0.000_000_009_125,
    ];
    let meme_qty = [1_250_000.0, 2_500_000.0, 0.0, 500_000.0];
    let meme_enc = encode_book(&BookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        price: &meme_price,
        qty: &meme_qty,
    })?;
    let meme_dec = decode_book(&meme_enc, 16)?;
    assert_f64_bits_eq(&meme_dec.price, &meme_price);
    assert_f64_bits_eq(&meme_dec.qty, &meme_qty);
    let meme_meta = decode_meta(&meme_enc, 16)?;
    assert_eq!(meme_meta.p_scale, 12);

    // 2. Exact integer TicksBookSlice with scale = 18 and values exceeding 2^53 (impossible in f64).
    let big_prices = [
        900_000_000_000_000_001u64,
        900_000_000_000_000_003,
        900_000_000_000_000_002,
        900_000_000_000_000_007,
    ];
    let big_qtys = [
        999_999_999_999_999_991u64,
        500_000_000_000_000_003,
        0,
        999_999_999_999_999_999,
    ];
    let ticks_slice = TicksBookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        p_scale: MAX_SCALE,
        q_scale: MAX_SCALE,
        price_ticks: &big_prices,
        qty_lots: &big_qtys,
    };
    let mut scratch = Scratch::default();
    for (mode, header) in [
        (EncodeMode::Optimal, [2, 0x80, 0, 0]),
        (EncodeMode::Fast, [1, 0, 0, 0]),
    ] {
        let enc = encode_ticks_with_mode(&ticks_slice, mode, &mut scratch)?;
        assert_eq!(enc[4..8], header);
        let dec = decode_ticks(&enc, 16)?;
        assert_eq!(dec.p_scale, 18);
        assert_eq!(dec.q_scale, 18);
        assert_eq!(dec.price_ticks, big_prices);
        assert_eq!(dec.qty_lots, big_qtys);
        assert_eq!(dec.ts, ts);
        assert_eq!(dec.is_bid, is_bid);
    }

    // 3. Invalid scales (> 18) and values (>= MAX_TICKS = 10^18) fail cleanly.
    let bad_scale = TicksBookSlice {
        p_scale: MAX_SCALE + 1,
        ..ticks_slice
    };
    assert!(matches!(
        encode_ticks(&bad_scale),
        Err(Error::InvalidInput(_))
    ));
    let bad_qty = TicksBookSlice {
        qty_lots: &[MAX_TICKS, 1, 2, 3],
        ..ticks_slice
    };
    assert!(matches!(
        encode_ticks(&bad_qty),
        Err(Error::InvalidInput(_))
    ));

    // Mutate wire p_scale to 19 + recompute CRC -> must fail closed.
    let enc = encode_ticks(&ticks_slice)?;
    let mut bad_wire = enc[..enc.len() - 4].to_vec();
    bad_wire[13] = 19;
    let crc = crc32fast::hash(&bad_wire);
    bad_wire.extend_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        decode_ticks(&bad_wire, 16),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

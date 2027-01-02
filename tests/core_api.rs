//! Integration and property tests for the Arrow-free `lobz::core` API.

use lobz::{
    Error, Result,
    core::{
        BookBbo, BookEvent, BookSeed, BookSeedLevel, BookSeedSlice, BookSlice, CORE_MAGIC,
        CORE_VERSION, EncodeMode, Frame, MAX_SCALE, MAX_SEED_LEVELS, MAX_TICKS, Scratch,
        TicksBookSlice, decode_book, decode_book_seed, decode_book_with, decode_events,
        decode_events_with, decode_events_with_bbo, decode_events_with_seed, decode_meta,
        decode_ticks, encode_book, encode_book_seeded, encode_book_with_mode, encode_ticks,
        encode_ticks_seeded, encode_ticks_with_mode,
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
        let mut bids_book: BTreeMap<i64, u64> = BTreeMap::new();
        let mut asks_book: BTreeMap<i64, u64> = BTreeMap::new();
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
                (Some(b), Some(a)) => Some(a - b),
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
        let _ = decode_book_seed(&data, 4096, MAX_SEED_LEVELS);
        let _ = decode_events(&data, 4096, |_| Ok(()));
        let _ = decode_events_with_bbo(&data, 4096, &mut Scratch::default(), |_, _| Ok(()));
        let _ = decode_events_with_seed(&data, 4096, &mut Scratch::default(), |_| Ok(()), |_, _| Ok(()));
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

    // Mutate mutually exclusive (SNAPSHOT_DIFF | BOOK_SEED) and reserved (1 << 3) bits in
    // body_flags (byte 12) + recompute CRC -> both must fail closed.
    let encoded = encode_book(&slice)?;
    for flag_mask in [1u8 << 1, 1u8 << 3] {
        let mut bad_flag = encoded[..encoded.len() - 4].to_vec();
        bad_flag[12] |= flag_mask;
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
    }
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
        900_000_000_000_000_001i64,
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

fn resign_lobc(body_without_crc: &[u8]) -> Vec<u8> {
    let mut out = body_without_crc.to_vec();
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

#[test]
fn price_table_wide_outlier_spans_optimal_fast_and_snapshot_diff() -> Result<()> {
    // 1. Delta feed with an outlier span = 10^8 ticks (> MAX_PRICE_SPAN = 2^20)
    //    plus enough distinct prices to exercise Pcodec Tag 0x02 inside ptable_bytes.
    let mut ts = Vec::new();
    let mut is_bid = Vec::new();
    let mut price = Vec::new();
    let mut qty = Vec::new();
    for i in 0..80usize {
        let t = 1_700_000_000_000 + (i as i64) * 10;
        ts.push(t);
        is_bid.push(true);
        // Tight cluster near 100.00 plus extreme far-away outlier at 1_000_001.00 (span = 10^8 ticks at scale 2).
        let p = if i == 0 {
            1.00
        } else if i == 79 {
            1_000_001.00
        } else {
            (10_000 + i) as f64 / 100.0
        };
        price.push(p);
        qty.push(if i % 7 == 0 {
            0.0
        } else {
            1.5 + (i % 5) as f64
        });
        ts.push(t);
        is_bid.push(false);
        price.push((10_100 + i) as f64 / 100.0);
        qty.push(2.25 + (i % 3) as f64);
    }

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

    let mut scratch = Scratch::default();
    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        let enc = encode_book_with_mode(&slice, mode, &mut scratch)?;
        assert_eq!(
            enc[12],
            1 << 2,
            "expected BODY_FLAG_PRICE_TABLE on wide span"
        );
        let meta = decode_meta(&enc, ts.len())?;
        assert!(meta.has_price_table);
        assert!(!meta.has_seed);
        assert_eq!(meta.price_step, 1);
        assert_eq!(meta.price_lo, 100);
        assert_eq!(decode_book_seed(&enc, ts.len(), MAX_SEED_LEVELS)?, None);

        let dec = decode_book(&enc, ts.len())?;
        assert_eq!(dec.ts, ts);
        assert_eq!(dec.is_bid, is_bid);
        assert_f64_bits_eq(&dec.price, &price);
        assert_f64_bits_eq(&dec.qty, &qty);

        let dec_ticks = decode_ticks(&enc, ts.len())?;
        assert_eq!(dec_ticks.price_ticks[0], 100);
        assert_eq!(dec_ticks.price_ticks[79 * 2], 100_000_100);

        let mut ev_prices = Vec::with_capacity(ts.len());
        let hdr = decode_events_with(&enc, ts.len(), &mut scratch, |ev| {
            ev_prices.push(ev.price_f64());
            Ok(())
        })?;
        assert_eq!(hdr, meta.header());
        assert_f64_bits_eq(&ev_prices, &price);
    }

    // 2. Periodic Top-12 snapshot stream with an extreme far-away level (span = 10^8 ticks):
    //    must activate BOTH BODY_FLAG_SNAPSHOT_DIFF (1<<0) and BODY_FLAG_PRICE_TABLE (1<<2).
    let mut s_ts = Vec::new();
    let mut s_bid = Vec::new();
    let mut s_snap = Vec::new();
    let mut s_price = Vec::new();
    let mut s_qty = Vec::new();
    for f in 0..40usize {
        let t = 2_000_000 + (f as i64) * 50;
        for lvl in 0..12usize {
            s_ts.push(t);
            s_bid.push(true);
            s_snap.push(true);
            let p = if lvl == 11 {
                0.01 // far-out deep stub bid -> span = 10^8 ticks
            } else {
                (5_000_000 - lvl) as f64 / 100.0
            };
            s_price.push(p);
            s_qty.push(if lvl == 0 && f % 4 == 0 {
                3.5 + (f % 3) as f64
            } else {
                10.0 + lvl as f64
            });
        }
        for lvl in 0..12usize {
            s_ts.push(t);
            s_bid.push(false);
            s_snap.push(true);
            let p = if lvl == 11 {
                1_000_000.01 // far-out deep stub ask -> span = 10^8 ticks
            } else {
                (5_000_001 + lvl) as f64 / 100.0
            };
            s_price.push(p);
            s_qty.push(8.0 + lvl as f64);
        }
    }
    let snap_slice = BookSlice {
        ts: &s_ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: Some(&s_snap),
        is_bid: &s_bid,
        price: &s_price,
        qty: &s_qty,
    };
    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        let enc = encode_book_with_mode(&snap_slice, mode, &mut scratch)?;
        assert_eq!(
            enc[12],
            (1 << 0) | (1 << 2),
            "expected SNAPSHOT_DIFF | PRICE_TABLE flags"
        );
        let dec = decode_book(&enc, s_ts.len())?;
        assert_f64_bits_eq(&dec.price, &s_price);
        assert_f64_bits_eq(&dec.qty, &s_qty);
        let meta = decode_meta(&enc, s_ts.len())?;
        assert!(meta.has_price_table);
        assert!(!meta.has_seed);
    }
    Ok(())
}

#[test]
fn negative_prices_calendar_spreads_single_price_and_rejects_neg_zero() -> Result<()> {
    let mut scratch = Scratch::default();

    // 1. Calendar spread crossing zero in BookSlice (Optimal & Fast) + live BBO verification.
    let ts = [100i64, 100, 200, 200, 300, 300, 400, 400, 500];
    let is_bid = [true, false, true, false, true, false, true, false, true];
    let price = [-12.50, -0.25, -0.50, 0.0, 0.0, 0.75, -12.50, 12.25, -0.50];
    let qty = [5.0, 4.0, 3.0, 6.0, 2.0, 7.0, 0.0, 8.0, 0.0];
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
    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        let enc = encode_book_with_mode(&slice, mode, &mut scratch)?;
        assert_eq!(enc[12], 1 << 2, "negative prices must enable PRICE_TABLE");
        let dec = decode_book(&enc, ts.len())?;
        assert_f64_bits_eq(&dec.price, &price);
        assert_f64_bits_eq(&dec.qty, &qty);

        let mut bids = BTreeMap::<i64, u64>::new();
        let mut asks = BTreeMap::<i64, u64>::new();
        let hdr = decode_events_with_bbo(&enc, ts.len(), &mut scratch, |ev, bbo| {
            let m = if ev.is_bid { &mut bids } else { &mut asks };
            if ev.qty_lots == 0 {
                m.remove(&ev.price_ticks);
            } else {
                m.insert(ev.price_ticks, ev.qty_lots);
            }
            let eb = bids.keys().next_back().copied();
            let ea = asks.keys().next().copied();
            assert_eq!(bbo.best_bid_ticks, eb);
            assert_eq!(bbo.best_ask_ticks, ea);
            assert_eq!(bbo.spread_ticks(), eb.zip(ea).map(|(b, a)| a - b));
            Ok(())
        })?;
        assert!(hdr.has_price_table);
        assert_eq!(hdr.price_lo, -1250);
    }

    // 2. Single negative price (price_span == 1, ptable_len == 0).
    let single_neg = BookSlice {
        ts: &[10, 20, 30],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, true, true],
        price: &[-42.25, -42.25, -42.25],
        qty: &[1.0, 2.0, 0.0],
    };
    let enc_single = encode_book(&single_neg)?;
    assert_eq!(enc_single[12], 1 << 2);
    // ptable_len is immediately after body_flags(1)+p_scale(1)+q_scale(1)+lo(8)+step(8)+span(4) = offset 12+23 = 35.
    assert_eq!(
        u32::from_le_bytes(enc_single[35..39].try_into().unwrap()),
        0,
        "price_span == 1 must write ptable_len == 0"
    );
    let dec_single = decode_book(&enc_single, 8)?;
    assert_f64_bits_eq(&dec_single.price, single_neg.price);
    let meta_single = decode_meta(&enc_single, 8)?;
    assert_eq!(meta_single.price_span, 1);
    assert_eq!(meta_single.price_lo, -4225);
    assert!(meta_single.has_price_table);

    // 3. Extreme signed i64 ticks near ±(MAX_TICKS - 1) via TicksBookSlice.
    let extreme_prices = [
        -((MAX_TICKS - 1) as i64),
        -1_000_000_000_000_000,
        0,
        (MAX_TICKS - 1) as i64,
    ];
    let extreme_qtys = [10u64, 20, 0, MAX_TICKS - 1];
    let ticks_in = TicksBookSlice {
        ts: &[1, 1, 2, 2],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false, true, false],
        p_scale: MAX_SCALE,
        q_scale: MAX_SCALE,
        price_ticks: &extreme_prices,
        qty_lots: &extreme_qtys,
    };
    let enc_ext = encode_ticks(&ticks_in)?;
    let dec_ext = decode_ticks(&enc_ext, 8)?;
    assert_eq!(dec_ext.price_ticks, extreme_prices);
    assert_eq!(dec_ext.qty_lots, extreme_qtys);

    // Reject |price_ticks| >= MAX_TICKS (including i64::MIN).
    for bad_tick in [MAX_TICKS as i64, -(MAX_TICKS as i64), i64::MIN, i64::MAX] {
        let bad = TicksBookSlice {
            ts: &[1],
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &[true],
            p_scale: 0,
            q_scale: 0,
            price_ticks: &[bad_tick],
            qty_lots: &[1],
        };
        assert!(matches!(encode_ticks(&bad), Err(Error::InvalidInput(_))));
    }

    // 4. Explicit -0.0 rejection on signed f64 prices across EVERY SIMD lane AND scalar remainder!
    for pos in 0..9usize {
        let mut p = vec![-1.5, 0.0, 2.5, -3.0, 4.0, -5.25, 6.0, -7.5, 8.0];
        p[pos] = -0.0;
        let bad = BookSlice {
            ts: &[1; 9],
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &[true; 9],
            price: &p,
            qty: &[1.0; 9],
        };
        assert!(
            matches!(encode_book(&bad), Err(Error::InvalidInput(_))),
            "failed to reject -0.0 at index {pos}"
        );
    }
    for bad_f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e18, -1e18] {
        let bad = BookSlice {
            ts: &[1, 2, 3, 4, 5],
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &[true; 5],
            price: &[1.0, -2.0, bad_f, 3.0, -4.0],
            qty: &[1.0; 5],
        };
        assert!(matches!(encode_book(&bad), Err(Error::InvalidInput(_))));
    }
    Ok(())
}

#[test]
fn book_seed_roundtrip_live_bbo_scale_alignment_and_price_table() -> Result<()> {
    let mut enc_scratch = Scratch::default();
    let mut dec_scratch = Scratch::default();

    // 1. Dense + Sparse (span > 16384 -> exercises sparse Level.last in Pass 2 + Dictionary)
    //    seeded LOBC roundtrip in BOTH Optimal and Fast modes, verifying exact untouched seed BBO!
    for (label, far_ask_ticks) in [("dense", 10_050i64), ("sparse", 10_000 + 25_000)] {
        let seed_bids = vec![
            BookSeedLevel {
                price_ticks: 9_980,
                qty_lots: 150,
            },
            BookSeedLevel {
                price_ticks: 9_990,
                qty_lots: 200,
            },
            BookSeedLevel {
                price_ticks: 10_000,
                qty_lots: 300,
            },
        ];
        let seed_asks = vec![
            BookSeedLevel {
                price_ticks: 10_010,
                qty_lots: 120,
            },
            BookSeedLevel {
                price_ticks: 10_020,
                qty_lots: 240,
            },
            BookSeedLevel {
                price_ticks: far_ask_ticks,
                qty_lots: 500,
            },
        ];
        let seed = BookSeed {
            p_scale: 2,
            q_scale: 1,
            continues_snapshot: true,
            bids: seed_bids.clone(),
            asks: seed_asks.clone(),
        };
        assert!(!seed.is_empty());
        assert_eq!(
            seed.best_bbo(),
            BookBbo {
                best_bid_ticks: Some(10_000),
                best_ask_ticks: Some(10_010),
            }
        );
        assert_eq!(seed_bids[0].price_f64(2), 99.80);
        assert_eq!(seed_bids[0].qty_f64(1), 15.0);

        // Event 0 modifies a DEEPER bid (99.80) leaving best bid (100.00) and best ask (100.10) untouched!
        // Event 1 removes best bid (100.00 -> 0) so BBO must fall back to untouched seed bid (99.90)!
        // Event 2 updates best ask (100.10 -> unchanged qty 120) -> exercises command 2 against seed!
        // Event 3 removes best ask (100.10 -> 0) so BBO falls back to untouched seed ask (100.20)!
        // Event 4 partially fills untouched seed bid (99.90 -> 150, delta -50 from seed qty 200)!
        let ts = [100i64, 200, 200, 300, 400];
        let is_bid = [true, true, false, false, true];
        let price_ticks = [9_980i64, 10_000, 10_010, 10_010, 9_990];
        let qty_lots = [180u64, 0, 120, 0, 150];
        let ticks_slice = TicksBookSlice {
            ts: &ts,
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &is_bid,
            p_scale: 2,
            q_scale: 1,
            price_ticks: &price_ticks,
            qty_lots: &qty_lots,
        };

        for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
            let enc =
                encode_ticks_seeded(&ticks_slice, Some(&seed.as_slice()), mode, &mut enc_scratch)?;
            assert_eq!(
                enc[12] & (1 << 1),
                1 << 1,
                "{label}: BOOK_SEED flag missing"
            );
            assert_eq!(enc[12] & (1 << 0), 0, "{label}: SNAPSHOT_DIFF must be off");

            let decoded_seed = decode_book_seed(&enc, ts.len(), MAX_SEED_LEVELS)?;
            assert_eq!(decoded_seed.as_ref(), Some(&seed), "{label}");

            let dec_ticks = decode_ticks(&enc, ts.len())?;
            assert_eq!(dec_ticks.price_ticks, price_ticks);
            assert_eq!(dec_ticks.qty_lots, qty_lots);

            let meta = decode_meta(&enc, ts.len())?;
            assert!(meta.has_seed);
            assert!(!meta.has_price_table);

            let order_log = std::cell::RefCell::new(Vec::<&'static str>::new());
            let mut got_seed: Option<BookSeed> = None;
            let mut got_bbos: Vec<BookBbo> = Vec::new();
            let hdr = decode_events_with_seed(
                &enc,
                ts.len(),
                &mut dec_scratch,
                |s| {
                    order_log.borrow_mut().push("seed");
                    got_seed = s;
                    Ok(())
                },
                |ev, bbo| {
                    order_log.borrow_mut().push("event");
                    got_bbos.push(bbo);
                    assert_eq!(ev.p_scale, 2);
                    assert_eq!(ev.q_scale, 1);
                    Ok(())
                },
            )?;
            assert_eq!(hdr, meta.header());
            assert_eq!(got_seed.as_ref(), Some(&seed));
            assert_eq!(
                order_log.into_inner(),
                vec!["seed", "event", "event", "event", "event", "event"]
            );
            // Verify live BBO on every single event (including event 0 from untouched seed!).
            assert_eq!(
                got_bbos,
                vec![
                    BookBbo {
                        best_bid_ticks: Some(10_000),
                        best_ask_ticks: Some(10_010),
                    },
                    BookBbo {
                        best_bid_ticks: Some(9_990),
                        best_ask_ticks: Some(10_010),
                    },
                    BookBbo {
                        best_bid_ticks: Some(9_990),
                        best_ask_ticks: Some(10_010),
                    },
                    BookBbo {
                        best_bid_ticks: Some(9_990),
                        best_ask_ticks: Some(10_020),
                    },
                    BookBbo {
                        best_bid_ticks: Some(9_990),
                        best_ask_ticks: Some(10_020),
                    },
                ],
                "{label}"
            );
        }
    }

    // 2. Empty seed canonicalizes to None (no flag set), and on_seed error aborts before events.
    let empty_seed = BookSeed::default();
    assert!(empty_seed.is_empty());
    let plain_slice = BookSlice {
        ts: &[1, 1],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false],
        price: &[100.0, 100.5],
        qty: &[1.0, 2.0],
    };
    let enc_empty_seed = encode_book_seeded(
        &plain_slice,
        Some(&empty_seed.as_slice()),
        EncodeMode::Optimal,
        &mut enc_scratch,
    )?;
    let enc_no_seed = encode_book_with_mode(&plain_slice, EncodeMode::Optimal, &mut enc_scratch)?;
    assert_eq!(enc_empty_seed, enc_no_seed);
    assert_eq!(
        decode_book_seed(&enc_empty_seed, 16, MAX_SEED_LEVELS)?,
        None
    );

    let mut events_after_err = 0usize;
    let err = decode_events_with_seed(
        &enc_empty_seed,
        16,
        &mut dec_scratch,
        |s| {
            assert!(s.is_none());
            Err(Error::InvalidOptions("abort_on_seed"))
        },
        |_, _| {
            events_after_err += 1;
            Ok(())
        },
    );
    assert!(matches!(err, Err(Error::InvalidOptions("abort_on_seed"))));
    assert_eq!(events_after_err, 0);

    // 3. Scale alignment in encode_book_seeded:
    //    3a. row_scale (3) > seed_scale (1) -> upscales seed to scale 3.
    let seed_lo_scale = BookSeedSlice {
        p_scale: 1,
        q_scale: 0,
        continues_snapshot: false,
        bids: &[BookSeedLevel {
            price_ticks: 995, // 99.5
            qty_lots: 10,     // 10
        }],
        asks: &[BookSeedLevel {
            price_ticks: 1005, // 100.5
            qty_lots: 20,      // 20
        }],
    };
    let hi_scale_rows = BookSlice {
        ts: &[10, 10],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false],
        price: &[99.625, 100.125], // p_scale = 3
        qty: &[1.25, 2.50],        // q_scale = 2
    };
    let enc_aligned_up = encode_book_seeded(
        &hi_scale_rows,
        Some(&seed_lo_scale),
        EncodeMode::Optimal,
        &mut enc_scratch,
    )?;
    let dec_aligned_up = decode_book(&enc_aligned_up, 16)?;
    assert_f64_bits_eq(&dec_aligned_up.price, hi_scale_rows.price);
    assert_f64_bits_eq(&dec_aligned_up.qty, hi_scale_rows.qty);
    let restored_seed_up = decode_book_seed(&enc_aligned_up, 16, MAX_SEED_LEVELS)?.unwrap();
    assert_eq!(restored_seed_up.p_scale, 3);
    assert_eq!(restored_seed_up.q_scale, 2);
    assert_eq!(
        restored_seed_up.bids,
        vec![BookSeedLevel {
            price_ticks: 99_500,
            qty_lots: 1_000,
        }]
    );
    assert_eq!(
        restored_seed_up.asks,
        vec![BookSeedLevel {
            price_ticks: 100_500,
            qty_lots: 2_000,
        }]
    );

    //    3b. seed_scale (4) > row_scale (0) -> aligns rows up to seed_scale 4.
    let seed_hi_scale = BookSeedSlice {
        p_scale: 4,
        q_scale: 3,
        continues_snapshot: false,
        bids: &[BookSeedLevel {
            price_ticks: 995_001, // 99.5001
            qty_lots: 1_234,      // 1.234
        }],
        asks: &[],
    };
    let lo_scale_rows = BookSlice {
        ts: &[10, 20],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false],
        price: &[100.0, 101.0],
        qty: &[5.0, 6.0],
    };
    let enc_aligned_dn = encode_book_seeded(
        &lo_scale_rows,
        Some(&seed_hi_scale),
        EncodeMode::Fast,
        &mut enc_scratch,
    )?;
    let dec_aligned_dn = decode_book(&enc_aligned_dn, 16)?;
    assert_f64_bits_eq(&dec_aligned_dn.price, lo_scale_rows.price);
    assert_f64_bits_eq(&dec_aligned_dn.qty, lo_scale_rows.qty);
    let restored_seed_dn = decode_book_seed(&enc_aligned_dn, 16, MAX_SEED_LEVELS)?.unwrap();
    assert_eq!(restored_seed_dn.p_scale, 4);
    assert_eq!(restored_seed_dn.q_scale, 3);
    assert_eq!(restored_seed_dn.bids, seed_hi_scale.bids);
    assert_eq!(restored_seed_dn.asks, []);

    // 4. Combined BOOK_SEED + PRICE_TABLE (negative seed prices + huge outlier + Pcodec seed levels).
    let big_seed_bids: Vec<BookSeedLevel> = (0..40i64)
        .map(|i| BookSeedLevel {
            price_ticks: -500 + i * 7 + (i % 3),
            qty_lots: 100_000 + (i as u64) * 1_337,
        })
        .collect();
    let big_seed_asks: Vec<BookSeedLevel> = (0..40i64)
        .map(|i| BookSeedLevel {
            price_ticks: 10 + i * 11 + (i % 5),
            qty_lots: 200_000 + (i as u64) * 2_501,
        })
        .collect();
    let combo_seed = BookSeed {
        p_scale: 2,
        q_scale: 2,
        continues_snapshot: true,
        bids: big_seed_bids,
        asks: big_seed_asks,
    };
    let combo_rows = BookSlice {
        ts: &[100, 100, 200, 200],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false, true, false],
        price: &[-5.00, 1_000_000.00, -4.93, 0.10],
        qty: &[0.0, 50.0, 123.45, 0.0],
    };
    for mode in [EncodeMode::Optimal, EncodeMode::Fast] {
        let enc_combo = encode_book_seeded(
            &combo_rows,
            Some(&combo_seed.as_slice()),
            mode,
            &mut enc_scratch,
        )?;
        assert_eq!(
            enc_combo[12],
            (1 << 1) | (1 << 2),
            "expected BOOK_SEED | PRICE_TABLE"
        );
        let dec_combo = decode_book(&enc_combo, 16)?;
        assert_f64_bits_eq(&dec_combo.price, combo_rows.price);
        assert_f64_bits_eq(&dec_combo.qty, combo_rows.qty);
        let got_combo_seed = decode_book_seed(&enc_combo, 16, MAX_SEED_LEVELS)?.unwrap();
        assert_eq!(got_combo_seed, combo_seed);
    }
    Ok(())
}

#[test]
fn fail_closed_validation_for_price_table_and_book_seed() -> Result<()> {
    let mut scratch = Scratch::default();

    // 1. Encoder input validation: mismatched ticks scales, unsorted/duplicate seed prices,
    //    qty == 0, qty >= MAX_TICKS, |price| >= MAX_TICKS, scale > 18, upscale overflow.
    let valid_ticks = TicksBookSlice {
        ts: &[10],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true],
        p_scale: 2,
        q_scale: 2,
        price_ticks: &[100],
        qty_lots: &[10],
    };
    let bad_seeds = [
        // scale mismatch with TicksBookSlice
        BookSeedSlice {
            p_scale: 3,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[BookSeedLevel {
                price_ticks: 90,
                qty_lots: 1,
            }],
            asks: &[],
        },
        // scale > MAX_SCALE
        BookSeedSlice {
            p_scale: 19,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[],
            asks: &[],
        },
        // duplicate prices
        BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[
                BookSeedLevel {
                    price_ticks: 90,
                    qty_lots: 1,
                },
                BookSeedLevel {
                    price_ticks: 90,
                    qty_lots: 2,
                },
            ],
            asks: &[],
        },
        // decreasing prices
        BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[],
            asks: &[
                BookSeedLevel {
                    price_ticks: 110,
                    qty_lots: 1,
                },
                BookSeedLevel {
                    price_ticks: 105,
                    qty_lots: 2,
                },
            ],
        },
        // qty_lots == 0
        BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[BookSeedLevel {
                price_ticks: 90,
                qty_lots: 0,
            }],
            asks: &[],
        },
        // qty_lots >= MAX_TICKS
        BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[BookSeedLevel {
                price_ticks: 90,
                qty_lots: MAX_TICKS,
            }],
            asks: &[],
        },
        // |price_ticks| >= MAX_TICKS
        BookSeedSlice {
            p_scale: 2,
            q_scale: 2,
            continues_snapshot: false,
            bids: &[BookSeedLevel {
                price_ticks: -(MAX_TICKS as i64),
                qty_lots: 1,
            }],
            asks: &[],
        },
    ];
    for s in &bad_seeds {
        assert!(matches!(
            encode_ticks_seeded(&valid_ticks, Some(s), EncodeMode::Optimal, &mut scratch),
            Err(Error::InvalidInput(_))
        ));
    }

    // Upscale overflow in encode_book_seeded (seed price 1_000_000 at scale 0 + row at scale 12 -> 10^18).
    let overflow_seed = BookSeedSlice {
        p_scale: 0,
        q_scale: 0,
        continues_snapshot: false,
        bids: &[BookSeedLevel {
            price_ticks: 1_000_000,
            qty_lots: 1,
        }],
        asks: &[],
    };
    let tiny_row = BookSlice {
        ts: &[1],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true],
        price: &[0.000_000_000_001],
        qty: &[1.0],
    };
    assert!(matches!(
        encode_book_seeded(
            &tiny_row,
            Some(&overflow_seed),
            EncodeMode::Optimal,
            &mut scratch
        ),
        Err(Error::InvalidInput(_))
    ));

    // 2. Wire-level fail-closed mutations on a valid seeded + PRICE_TABLE block.
    let base_seed = BookSeedSlice {
        p_scale: 2,
        q_scale: 2,
        continues_snapshot: false,
        bids: &[
            BookSeedLevel {
                price_ticks: -50,
                qty_lots: 100,
            },
            BookSeedLevel {
                price_ticks: -25,
                qty_lots: 200,
            },
            BookSeedLevel {
                price_ticks: 0,
                qty_lots: 300,
            },
        ],
        asks: &[
            BookSeedLevel {
                price_ticks: 25,
                qty_lots: 400,
            },
            BookSeedLevel {
                price_ticks: 50,
                qty_lots: 500,
            },
        ],
    };
    let base_rows = TicksBookSlice {
        ts: &[100, 100],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false],
        p_scale: 2,
        q_scale: 2,
        price_ticks: &[0, 25],
        qty_lots: &[150, 350],
    };
    let valid_enc = encode_ticks_seeded(
        &base_rows,
        Some(&base_seed),
        EncodeMode::Optimal,
        &mut scratch,
    )?;

    // Locate wire offsets inside `valid_enc`:
    // [0..12] LOBC header | [12] body_flags | [13] p_scale | [14] q_scale
    // [15..23] price_lo | [23..31] price_step | [31..35] price_span
    // [35..39] ptable_len | [39..39+ptable_len] ptable_bytes
    // [meta_len_pos..meta_len_pos+4] meta_len | meta_bytes
    // [seed_len_pos..seed_len_pos+4] seed_len | seed_bytes | vocab+model | crc(4)
    let ptable_len = u32::from_le_bytes(valid_enc[35..39].try_into().unwrap()) as usize;
    let meta_len_pos = 39 + ptable_len;
    let meta_len = u32::from_le_bytes(
        valid_enc[meta_len_pos..meta_len_pos + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let seed_len_pos = meta_len_pos + 4 + meta_len;
    let seed_len = u32::from_le_bytes(
        valid_enc[seed_len_pos..seed_len_pos + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let seed_start = seed_len_pos + 4;
    let after_seed = seed_start + seed_len;
    let body_no_crc = &valid_enc[..valid_enc.len() - 4];

    // 2a. Enforce max_seed_levels DoS bound on decode_book_seed (seed has 5 levels -> limit 4 fails).
    assert!(matches!(
        decode_book_seed(&valid_enc, 16, 4),
        Err(Error::LimitExceeded(_))
    ));
    // Also test limit 2 so pre-seed price_span (5) > rows (2) + max_seed_levels (2) fails before ptable!
    assert!(matches!(
        decode_book_seed(&valid_enc, 16, 2),
        Err(Error::LimitExceeded(_))
    ));
    assert!(decode_book_seed(&valid_enc, 16, 5)?.is_some());

    // 2b. Reserved body_flags bit (1 << 3) rejected.
    let mut bad_res_flag = body_no_crc.to_vec();
    bad_res_flag[12] |= 1 << 3;
    let bad_res_flag = resign_lobc(&bad_res_flag);
    assert!(matches!(
        decode_book(&bad_res_flag, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&bad_res_flag, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2c. Mutually exclusive SNAPSHOT_DIFF | BOOK_SEED rejected.
    let mut bad_mutex = body_no_crc.to_vec();
    bad_mutex[12] |= 1 << 0;
    let bad_mutex = resign_lobc(&bad_mutex);
    assert!(matches!(
        decode_book(&bad_mutex, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&bad_mutex, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2d. PRICE_TABLE with price_step != 1 rejected.
    let mut bad_step = body_no_crc.to_vec();
    bad_step[23..31].copy_from_slice(&2u64.to_le_bytes());
    let bad_step = resign_lobc(&bad_step);
    assert!(matches!(
        decode_book(&bad_step, 16),
        Err(Error::CorruptData(_))
    ));

    // 2e. seed_flags reserved bit (1 << 1) rejected.
    let mut bad_sflag = body_no_crc.to_vec();
    bad_sflag[seed_start] |= 1 << 1;
    let bad_sflag = resign_lobc(&bad_sflag);
    assert!(matches!(
        decode_book(&bad_sflag, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&bad_sflag, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&bad_sflag, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2f. Empty seed (bid_count = 0, ask_count = 0) with BOOK_SEED flag set rejected.
    let mut empty_wire_seed = body_no_crc[..seed_len_pos].to_vec();
    empty_wire_seed.extend_from_slice(&3u32.to_le_bytes());
    empty_wire_seed.extend_from_slice(&[0u8, 0, 0]); // flags=0, bids=0, asks=0
    empty_wire_seed.extend_from_slice(&body_no_crc[after_seed..]);
    let empty_wire_seed = resign_lobc(&empty_wire_seed);
    assert!(matches!(
        decode_book(&empty_wire_seed, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&empty_wire_seed, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2g. Zero-length seed_len == 0 with BOOK_SEED flag set rejected.
    let mut zero_seed_len = body_no_crc[..seed_len_pos].to_vec();
    zero_seed_len.extend_from_slice(&0u32.to_le_bytes());
    zero_seed_len.extend_from_slice(&body_no_crc[after_seed..]);
    let zero_seed_len = resign_lobc(&zero_seed_len);
    assert!(matches!(
        decode_book(&zero_seed_len, 16),
        Err(Error::CorruptData(_))
    ));

    // 2h. Trailing byte appended inside seed_bytes rejected.
    let mut trail_seed = body_no_crc[..seed_len_pos].to_vec();
    trail_seed.extend_from_slice(&((seed_len + 1) as u32).to_le_bytes());
    trail_seed.extend_from_slice(&body_no_crc[seed_start..after_seed]);
    trail_seed.push(0x00);
    trail_seed.extend_from_slice(&body_no_crc[after_seed..]);
    let trail_seed = resign_lobc(&trail_seed);
    assert!(matches!(
        decode_book(&trail_seed, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&trail_seed, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&trail_seed, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2i. Trailing byte appended inside ptable_bytes rejected.
    let mut trail_ptable = body_no_crc[..35].to_vec();
    trail_ptable.extend_from_slice(&((ptable_len + 1) as u32).to_le_bytes());
    trail_ptable.extend_from_slice(&body_no_crc[39..meta_len_pos]);
    trail_ptable.push(0x00);
    trail_ptable.extend_from_slice(&body_no_crc[meta_len_pos..]);
    let trail_ptable = resign_lobc(&trail_ptable);
    assert!(matches!(
        decode_book(&trail_ptable, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&trail_ptable, 16),
        Err(Error::CorruptData(_))
    ));

    // 2j. Tag 0x00 constant gap overflow in ptable_bytes rejected.
    let mut overflow_ptable = body_no_crc[..35].to_vec();
    let mut huge_const = vec![0x00u8]; // Tag 0x00
    let mut v = 500_000_000_000_000_000u64; // 5e17 * 4 > 10^18
    while v >= 0x80 {
        huge_const.push((v as u8) | 0x80);
        v >>= 7;
    }
    huge_const.push(v as u8);
    overflow_ptable.extend_from_slice(&(huge_const.len() as u32).to_le_bytes());
    overflow_ptable.extend_from_slice(&huge_const);
    overflow_ptable.extend_from_slice(&body_no_crc[meta_len_pos..]);
    let overflow_ptable = resign_lobc(&overflow_ptable);
    assert!(matches!(
        decode_book(&overflow_ptable, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&overflow_ptable, 16),
        Err(Error::CorruptData(_))
    ));

    // 2k. Corrupt rANS header: decode_events_with_seed MUST NOT call on_seed!
    let vocab_len =
        u32::from_le_bytes(body_no_crc[after_seed..after_seed + 4].try_into().unwrap()) as usize;
    let model_pos = after_seed + 4 + vocab_len;
    let mut bad_rans = body_no_crc.to_vec();
    bad_rans[model_pos] ^= 0xFF;
    let bad_rans = resign_lobc(&bad_rans);
    let mut on_seed_called = false;
    assert!(matches!(
        decode_events_with_seed(
            &bad_rans,
            16,
            &mut scratch,
            |_| {
                on_seed_called = true;
                Ok(())
            },
            |_, _| Ok(()),
        ),
        Err(Error::CorruptData(_))
    ));
    assert!(
        !on_seed_called,
        "on_seed must not run when pre-decode validation fails"
    );

    // 2l. !PRICE_TABLE with negative price_lo rejected.
    let plain_enc = encode_ticks(&valid_ticks)?;
    let mut neg_affine = plain_enc[..plain_enc.len() - 4].to_vec();
    neg_affine[15..23].copy_from_slice(&(-1i64).to_le_bytes());
    let neg_affine = resign_lobc(&neg_affine);
    assert!(matches!(
        decode_ticks(&neg_affine, 16),
        Err(Error::CorruptData(_))
    ));

    // 2m. !has_seed && PRICE_TABLE with price_span > rows rejected.
    let wide_2row = encode_ticks(&TicksBookSlice {
        ts: &[1, 2],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true, false],
        p_scale: 0,
        q_scale: 0,
        price_ticks: &[-10, 10],
        qty_lots: &[1, 2],
    })?;
    let mut bad_span = wide_2row[..wide_2row.len() - 4].to_vec();
    bad_span[31..35].copy_from_slice(&3u32.to_le_bytes()); // rows = 2, price_span = 3 -> corrupt!
    let bad_span = resign_lobc(&bad_span);
    assert!(matches!(
        decode_ticks(&bad_span, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&bad_span, 16),
        Err(Error::CorruptData(_))
    ));

    // 2n. Post-seed PRICE_TABLE DoS bound: rows=2, seed has 1 bid + 0 asks, but price_span=5 > 2+1+0.
    let mut post_seed_bad = body_no_crc[..seed_len_pos].to_vec();
    let one_bid_seed = [0u8, 1, 0, 0, 0, 10]; // flags=0, bids=1, asks=0, first_slot=0, tag=0, qty=10
    post_seed_bad.extend_from_slice(&(one_bid_seed.len() as u32).to_le_bytes());
    post_seed_bad.extend_from_slice(&one_bid_seed);
    post_seed_bad.extend_from_slice(&body_no_crc[after_seed..]);
    let post_seed_bad = resign_lobc(&post_seed_bad);
    assert!(matches!(
        decode_book(&post_seed_bad, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&post_seed_bad, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_meta(&post_seed_bad, 16),
        Err(Error::CorruptData(_))
    ));

    // 2o. Seed slot exceeding price_span (e.g. first_slot=4, count=2 => second slot >= 5 == price_span).
    let mut oob_slot_seed = body_no_crc[..seed_len_pos].to_vec();
    let bad_slots = [0u8, 2, 0, 4, 0, 0, 0, 10]; // flags=0, bids=2, asks=0, first=4, gap_tag=0, gap=0 -> slot 5 >= 5!
    oob_slot_seed.extend_from_slice(&(bad_slots.len() as u32).to_le_bytes());
    oob_slot_seed.extend_from_slice(&bad_slots);
    oob_slot_seed.extend_from_slice(&body_no_crc[after_seed..]);
    let oob_slot_seed = resign_lobc(&oob_slot_seed);
    assert!(matches!(
        decode_book(&oob_slot_seed, 16),
        Err(Error::CorruptData(_))
    ));
    assert!(matches!(
        decode_book_seed(&oob_slot_seed, 16, MAX_SEED_LEVELS),
        Err(Error::CorruptData(_))
    ));

    // 2p. PRICE_TABLE with price_span == 1 and ptable_len > 0 rejected.
    let single_neg_enc = encode_ticks(&TicksBookSlice {
        ts: &[1],
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &[true],
        p_scale: 0,
        q_scale: 0,
        price_ticks: &[-7],
        qty_lots: &[3],
    })?;
    let sn = &single_neg_enc[..single_neg_enc.len() - 4];
    let mut bad_span1 = sn[..35].to_vec();
    bad_span1.extend_from_slice(&1u32.to_le_bytes());
    bad_span1.push(0);
    bad_span1.extend_from_slice(&sn[39..]);
    let bad_span1 = resign_lobc(&bad_span1);
    assert!(matches!(
        decode_ticks(&bad_span1, 16),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

#[test]
fn truncated_compact_dict_and_freq_streams_fail_closed_without_oom() -> Result<()> {
    fn resign_lobc(body_no_crc: &[u8]) -> Vec<u8> {
        let mut out = body_no_crc.to_vec();
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    // Build a small valid LOBC block with 64 rows so dict_budget = 8 and freq_bytes exist.
    let n = 64usize;
    let ts = vec![1000i64; n];
    let is_bid: Vec<bool> = (0..n).map(|i| i < 32).collect();
    let price_ticks: Vec<i64> = (0..n).map(|i| 100 + (i as i64 % 32)).collect();
    let qty_lots: Vec<u64> = (0..n).map(|i| 10 + (i as u64 % 4)).collect();
    let valid = encode_ticks(&TicksBookSlice {
        ts: &ts,
        cts: None,
        u: None,
        seq: None,
        is_snapshot: None,
        is_bid: &is_bid,
        p_scale: 0,
        q_scale: 0,
        price_ticks: &price_ticks,
        qty_lots: &qty_lots,
    })?;
    let body = &valid[..valid.len() - 4];
    // Locate dict_len: 12 header + 1 body_flags + 2 scales + 8 lo + 8 step + 4 span = 35 -> meta_len
    let meta_len = u32::from_le_bytes(body[35..39].try_into().unwrap()) as usize;
    let dict_pos = 39 + meta_len;
    let dict_len = u32::from_le_bytes(body[dict_pos..dict_pos + 4].try_into().unwrap()) as usize;
    let freq_pos = dict_pos + 4 + dict_len;

    // 1. Corrupt `dict_bytes` (decode_compact_u32 mode 1): claim `len = 8` (within dict_budget=8)
    //    with only 1 trailing byte instead of 8 varints -> immediate CorruptData before alloc!
    let mut bad_dict_payload = vec![1u8];
    push_varint(&mut bad_dict_payload, 8);
    bad_dict_payload.push(0x01); // only 1 byte for 8 varints
    let mut bad_dict = Vec::new();
    bad_dict.extend_from_slice(&body[..dict_pos]);
    bad_dict.extend_from_slice(&(bad_dict_payload.len() as u32).to_le_bytes());
    bad_dict.extend_from_slice(&bad_dict_payload);
    bad_dict.extend_from_slice(&body[freq_pos..]);
    let bad_dict = resign_lobc(&bad_dict);
    assert!(matches!(
        decode_ticks(&bad_dict, n),
        Err(Error::CorruptData(_))
    ));

    // 2. Corrupt `freq_bytes` (read_compact_u16 mode 1): valid 8-byte header (n_clusters=0,
    //    default_clusters=[u16::MAX; 3]) followed by active_deltas mode=1 claiming 17_376 entries
    //    with only 2 bytes remaining -> immediate CorruptData before Vec::with_capacity(17_376)!
    let freq_len = u32::from_le_bytes(body[freq_pos..freq_pos + 4].try_into().unwrap()) as usize;
    let after_freq = freq_pos + 4 + freq_len;
    let mut bad_freq_payload = Vec::new();
    bad_freq_payload.extend_from_slice(&0u16.to_le_bytes()); // n_clusters = 0
    bad_freq_payload.extend_from_slice(&u16::MAX.to_le_bytes());
    bad_freq_payload.extend_from_slice(&u16::MAX.to_le_bytes());
    bad_freq_payload.extend_from_slice(&u16::MAX.to_le_bytes());
    bad_freq_payload.push(1); // mode 1 (varints)
    push_varint(&mut bad_freq_payload, 17_376); // max valid active_deltas length
    bad_freq_payload.extend_from_slice(&[0x00, 0x01]); // severely truncated
    let mut bad_freq = Vec::new();
    bad_freq.extend_from_slice(&body[..freq_pos]);
    bad_freq.extend_from_slice(&(bad_freq_payload.len() as u32).to_le_bytes());
    bad_freq.extend_from_slice(&bad_freq_payload);
    bad_freq.extend_from_slice(&body[after_freq..]);
    let bad_freq = resign_lobc(&bad_freq);
    assert!(matches!(
        decode_ticks(&bad_freq, n),
        Err(Error::CorruptData(_))
    ));
    Ok(())
}

#[test]
fn seeded_v2_history_decimal_tails_and_sparse_dense_roundtrip() -> Result<()> {
    // Exercise seeded levels across (1) dense affine grid, (2) sparse affine grid
    // (span > 4096 and span > 4 * rows), and (3) signed wide-span BODY_FLAG_PRICE_TABLE,
    // driving v2 history (first decrease from seed, reversals, absolute returns to seeded
    // quantity, repeats, removals, recreations) and v2 0xd1 decimal tails in both Optimal (v2)
    // and Fast (v1) on a reused Scratch.
    let cases: [(&str, i64, i64); 3] = [
        ("dense_affine", 10_000, 2),
        ("sparse_affine", 10_000, 50_000),
        ("signed_wide_ptable", -50_000, 2_000_000),
    ];
    let mut scratch = Scratch::default();

    for (label, base_p, spread) in cases {
        let seed_bids = vec![
            BookSeedLevel {
                price_ticks: base_p - 2,
                qty_lots: 100_000,
            },
            BookSeedLevel {
                price_ticks: base_p,
                qty_lots: 120_000,
            },
        ];
        let seed_asks = vec![
            BookSeedLevel {
                price_ticks: base_p + 1,
                qty_lots: 150_000,
            },
            BookSeedLevel {
                price_ticks: base_p + spread,
                qty_lots: 180_000,
            },
        ];
        let seed = BookSeedSlice {
            p_scale: 2,
            q_scale: 3,
            continues_snapshot: false,
            bids: &seed_bids,
            asks: &seed_asks,
        };

        let mut ts = Vec::new();
        let mut is_bid = Vec::new();
        let mut price_ticks = Vec::new();
        let mut qty_lots = Vec::new();

        // 48 frames x 4 rows = 192 rows: seeded levels immediately decrease, repeat,
        // reverse, return to the seeded quantity, clear to 0, and recreate on a
        // multiple-of-10 lot grid (with occasional non-10 exceptions).
        for f in 0..48u64 {
            let t = 1_760_000_000_000 + (f as i64) * 50;
            let q_bid0 = match f % 8 {
                0 | 1 => 90_000, // immediate decrease from seeded 120_000, then repeat
                2 => 140_000,    // increase (+50_000)
                3 => 170_000,    // +30_000
                4 => 120_000,    // absolute return to seeded 120_000
                5 => 100_000 + 790 * f,
                6 => 0, // clear level
                _ => 120_000 + u64::from(f == 7),
            };
            let q_ask0 = match f % 8 {
                0 => 130_000, // immediate decrease from seeded 150_000
                1 => 165_000,
                2 => 145_000,     // reverse -20_000
                3 | 4 => 150_000, // absolute return to seeded 150_000, then repeat
                5 => 180_000 + 310 * f,
                6 => 0,
                _ => 150_000 + u64::from(f == 7),
            };
            for (bid, p, q) in [
                (true, base_p, q_bid0),
                (true, base_p - 2, 100_000 + 10 * (f % 5)),
                (false, base_p + 1, q_ask0),
                (false, base_p + spread, 180_000 + 20 * (f % 4)),
            ] {
                ts.push(t);
                is_bid.push(bid);
                price_ticks.push(p);
                qty_lots.push(q);
            }
        }

        let input = TicksBookSlice {
            ts: &ts,
            cts: None,
            u: None,
            seq: None,
            is_snapshot: None,
            is_bid: &is_bid,
            p_scale: 2,
            q_scale: 3,
            price_ticks: &price_ticks,
            qty_lots: &qty_lots,
        };

        let v2 = encode_ticks_seeded(&input, Some(&seed), EncodeMode::Optimal, &mut scratch)?;
        let v1 = encode_ticks_seeded(&input, Some(&seed), EncodeMode::Fast, &mut scratch)?;
        assert_eq!(v2[4..8], [2, 0x80, 0, 0], "{label}: expected v2 header");
        assert_eq!(v1[4..8], [1, 0, 0, 0], "{label}: expected v1 header");
        assert_eq!(v2[12] & 0x02, 0x02, "{label}: expected BOOK_SEED in v2");
        assert_eq!(v1[12] & 0x02, 0x02, "{label}: expected BOOK_SEED in v1");

        // Alternate v2 -> v1 -> v2 on the same reused Scratch!
        for block in [v2.as_slice(), v1.as_slice(), v2.as_slice()] {
            let dec = lobz::core::decode_ticks_with(block, ts.len(), &mut scratch)?;
            assert_eq!(dec.ts, ts, "{label}");
            assert_eq!(dec.is_bid, is_bid, "{label}");
            assert_eq!(dec.price_ticks, price_ticks, "{label}");
            assert_eq!(dec.qty_lots, qty_lots, "{label}");

            let got_seed = decode_book_seed(block, ts.len(), MAX_SEED_LEVELS)?
                .expect("seeded block must decode seed");
            assert_eq!(got_seed.bids, seed_bids, "{label}");
            assert_eq!(got_seed.asks, seed_asks, "{label}");

            let mut ev_idx = 0usize;
            let mut saw_seed = false;
            decode_events_with_seed(
                block,
                ts.len(),
                &mut scratch,
                |s| {
                    let s = s.expect("expected BookSeed");
                    assert_eq!(s.bids, seed_bids, "{label}");
                    assert_eq!(s.asks, seed_asks, "{label}");
                    saw_seed = true;
                    Ok(())
                },
                |ev, _bbo| {
                    assert_eq!(ev.price_ticks, price_ticks[ev_idx], "{label}");
                    assert_eq!(ev.qty_lots, qty_lots[ev_idx], "{label}");
                    ev_idx += 1;
                    Ok(())
                },
            )?;
            assert!(saw_seed && ev_idx == ts.len(), "{label}");
        }
    }
    Ok(())
}

//! Self-contained 12-bit rANS entropy coder with deterministic integer quantization.
//!
//! Wire parameters (fixed by the lobz v1 specification):
//! - Probability scale: `SCALE = 1 << 12 = 4096`.
//! - Renormalization lower bound: `RANS_L = 1 << 16 = 65536`.
//! - Renormalization unit: 16-bit unsigned integer written little-endian.
//! - Alphabet size per active context: `2..=256` symbols, every symbol having
//!   strictly positive quantized frequency `>= 1` summing to `4096`.
//! - Encoder starts at `state = RANS_L`, encodes symbols in reverse order, and
//!   appends the final 32-bit `state` as four little-endian bytes.
//! - Decoder initializes `state` from the final four bytes, consumes 16-bit
//!   words backwards on renormalization, and requires `state == RANS_L` with zero
//!   remaining words at end-of-stream.

use crate::error::{Error, Result};
use std::num::NonZeroU8;

/// Precision of quantized symbol probabilities in bits (`1 << 12 = 4096`).
pub(crate) const SCALE_BITS: u32 = 12;
/// Total quantized probability mass per active context.
pub(crate) const SCALE: u32 = 1 << SCALE_BITS;
const SCALE_MASK: u32 = SCALE - 1;
/// Normalization lower bound and required initial/final sentinel state.
pub(crate) const RANS_L: u32 = 1 << 16;
/// Alphabets up to this size decode inline via a branchless CDF scan without
/// allocating a 4 KiB lookup table.
pub(crate) const SMALL_ALPHABET: usize = 16;
/// Number of hits before a larger `Binary` context promotes lazily to an O(1)
/// 4 KiB lookup table, keeping cold contexts out of cache and heap.
pub(crate) const LUT_PROMOTE_HITS: u8 = 32;

/// Quantizes raw symbol counts (`2..=256` entries, non-zero sum) into strictly
/// positive 12-bit frequencies summing to [`SCALE`] using exact integer
/// cumulative rounding (platform-independent, zero floating-point drift).
pub(crate) fn quantize_into(counts: &[u32], out: &mut Vec<u16>) -> Result<()> {
    let n = counts.len();
    if !(2..=256).contains(&n) {
        return Err(Error::invalid_input(
            "rANS alphabet size must be in 2..=256",
        ));
    }
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return Err(Error::invalid_input("rANS histogram cannot be empty"));
    }
    let free = u64::from(SCALE) - n as u64;
    out.clear();
    out.reserve(n);
    let mut cumulative = 0u64;
    let mut previous = 0u64;
    for &c in counts {
        cumulative += u64::from(c);
        let rounded = (free * cumulative + total / 2) / total;
        out.push((1 + rounded - previous) as u16);
        previous = rounded;
    }
    debug_assert_eq!(out.iter().map(|&f| u32::from(f)).sum::<u32>(), SCALE);
    Ok(())
}

#[derive(Clone, Copy)]
struct EncEntry {
    /// Exact 64-bit reciprocal `ceil(2^63 / freq)` for every `freq in 1..=4095`.
    /// For every `state < freq << 20`, `((state as u128 * rcp as u128) >> 63) as u32 == state / freq`.
    rcp: u64,
    cdf: u16,
    freq: u16,
}

/// Static encoder lookup table for one active context.
#[derive(Default)]
pub(crate) struct EncodeModel {
    entries: Vec<EncEntry>,
}

impl EncodeModel {
    pub(crate) fn set_frequencies(&mut self, freqs: &[u16]) -> Result<()> {
        let n = freqs.len();
        if !(2..=256).contains(&n) {
            return Err(Error::corrupt("invalid rANS alphabet size"));
        }
        self.entries.clear();
        self.entries.reserve(n);
        let mut cdf = 0u32;
        for &freq in freqs {
            if freq == 0 {
                return Err(Error::corrupt("zero rANS symbol frequency"));
            }
            let rcp = (1u64 << 63).div_ceil(u64::from(freq));
            self.entries.push(EncEntry {
                rcp,
                cdf: cdf as u16,
                freq,
            });
            cdf += u32::from(freq);
        }
        if cdf != SCALE {
            return Err(Error::corrupt("rANS frequencies do not sum to 4096"));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn from_frequencies(freqs: &[u16]) -> Result<Self> {
        let mut model = Self::default();
        model.set_frequencies(freqs)?;
        Ok(model)
    }
}

/// Hybrid decoder distribution for one active context.
///
/// - `Small` (`alphabet <= 16`): zero heap allocation, branchless CDF scan.
/// - `Binary` (`alphabet > 16`, cold): compact CDF slice with binary search.
/// - `Lookup` (`alphabet > 16`, hot): lazily promoted O(1) 4 KiB lookup table.
pub(crate) enum DecodeModel {
    Small {
        cdf: [u16; SMALL_ALPHABET + 1],
        len: NonZeroU8,
    },
    Binary {
        cdf: Box<[u16]>,
        hits: u8,
    },
    Lookup {
        cdf: Box<[u16]>,
        lut: Box<[u8; SCALE as usize]>,
    },
}

impl DecodeModel {
    /// Builds a decoder table from the transmitted `n - 1` prefix frequencies;
    /// the final symbol receives the remaining probability mass `SCALE - sum`.
    pub(crate) fn from_prefix_frequencies(prefix: &[u16]) -> Result<Self> {
        let last = prefix.len();
        if !(1..=255).contains(&last) {
            return Err(Error::corrupt("invalid rANS prefix length"));
        }
        let alphabet = last + 1;
        if alphabet <= SMALL_ALPHABET {
            let mut small = [SCALE as u16; SMALL_ALPHABET + 1];
            small[0] = 0;
            let mut cdf = 0u32;
            for (idx, &freq) in prefix.iter().enumerate() {
                if freq == 0 || cdf + u32::from(freq) >= SCALE {
                    return Err(Error::corrupt("invalid rANS symbol frequency"));
                }
                cdf += u32::from(freq);
                small[idx + 1] = cdf as u16;
            }
            let len = NonZeroU8::new(alphabet as u8)
                .ok_or_else(|| Error::corrupt("invalid rANS alphabet size"))?;
            return Ok(Self::Small { cdf: small, len });
        }

        let mut cdfs = Vec::with_capacity(alphabet + 1);
        cdfs.push(0u16);
        let mut cdf = 0u32;
        for &freq in prefix {
            if freq == 0 || cdf + u32::from(freq) >= SCALE {
                return Err(Error::corrupt("invalid rANS symbol frequency"));
            }
            cdf += u32::from(freq);
            cdfs.push(cdf as u16);
        }
        cdfs.push(SCALE as u16);
        Ok(Self::Binary {
            cdf: cdfs.into_boxed_slice(),
            hits: 0,
        })
    }

    #[cold]
    #[inline(never)]
    fn promote_to_lookup(&mut self) {
        let Self::Binary { cdf, .. } = self else {
            return;
        };
        let cdf = std::mem::take(cdf);
        let mut slots = vec![0u8; SCALE as usize];
        let alphabet = cdf.len().saturating_sub(1);
        let mut pos = 0usize;
        for sym in 0..alphabet {
            let end = usize::from(cdf[sym + 1]);
            slots[pos..end].fill(sym as u8);
            pos = end;
        }
        if let Ok(lut) = slots.into_boxed_slice().try_into() {
            *self = Self::Lookup { cdf, lut };
        } else {
            *self = Self::Binary { cdf, hits: u8::MAX };
        }
    }

    #[inline]
    fn lookup(&mut self, slot: u16) -> (u8, u16, u16) {
        match self {
            Self::Small { cdf, len } => {
                let mut sym = 0usize;
                for &edge in &cdf[1..usize::from(len.get())] {
                    sym += usize::from(edge <= slot);
                }
                let left = cdf[sym];
                (sym as u8, left, cdf[sym + 1] - left)
            }
            Self::Lookup { cdf, lut } => {
                let sym = lut[usize::from(slot)];
                let idx = usize::from(sym);
                let left = cdf[idx];
                (sym, left, cdf[idx + 1] - left)
            }
            Self::Binary { cdf, hits } => {
                let sym = cdf[..cdf.len() - 1].partition_point(|&edge| edge <= slot) - 1;
                let left = cdf[sym];
                let freq = cdf[sym + 1] - left;
                *hits = hits.saturating_add(1);
                if *hits == LUT_PROMOTE_HITS {
                    self.promote_to_lookup();
                }
                (sym as u8, left, freq)
            }
        }
    }
}

/// 12-bit rANS encoder streaming little-endian 16-bit words and a 32-bit final
/// state directly into a caller-owned byte buffer.
pub(crate) struct Encoder<'a> {
    state: u32,
    dst: &'a mut Vec<u8>,
    start_len: usize,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(dst: &'a mut Vec<u8>, expected_symbols: usize) -> Self {
        let start_len = dst.len();
        dst.reserve((expected_symbols * 3 / 4).max(64));
        Self {
            state: RANS_L,
            dst,
            start_len,
        }
    }

    #[inline]
    pub(crate) fn encode(&mut self, model: &EncodeModel, symbol: u8) -> Result<()> {
        let entry = *model
            .entries
            .get(usize::from(symbol))
            .ok_or_else(|| Error::corrupt("rANS symbol out of context alphabet"))?;
        let freq = u32::from(entry.freq);
        // x_max = ((RANS_L >> SCALE_BITS) << 16) * freq = freq << 20.
        // Since freq <= 4095, x_max <= 4095 << 20 < u32::MAX, and at most one
        // 16-bit renormalization is ever required.
        if (self.state >> 20) >= freq {
            self.dst
                .extend_from_slice(&(self.state as u16).to_le_bytes());
            self.state >>= 16;
        }
        let q = ((u128::from(self.state) * u128::from(entry.rcp)) >> 63) as u32;
        let r = self.state - q * freq;
        self.state = (q << SCALE_BITS) + u32::from(entry.cdf) + r;
        Ok(())
    }

    /// Appends the final 32-bit state and returns the total rANS byte length written.
    pub(crate) fn finish(self) -> usize {
        self.dst.extend_from_slice(&self.state.to_le_bytes());
        self.dst.len() - self.start_len
    }
}

/// Zero-copy 12-bit rANS decoder reading directly from the compressed slice.
pub(crate) struct Decoder<'a> {
    words: &'a [[u8; 2]],
    state: u32,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(payload: &'a [u8]) -> Result<Self> {
        if payload.len() < 4 || !payload.len().is_multiple_of(2) {
            return Err(Error::corrupt("invalid rANS payload length"));
        }
        let (head, tail) = payload
            .split_last_chunk::<4>()
            .ok_or_else(|| Error::corrupt("truncated rANS state"))?;
        let state = u32::from_le_bytes(*tail);
        if state < RANS_L {
            return Err(Error::corrupt("initial rANS state below lower bound"));
        }
        let (words, rem) = head.as_chunks::<2>();
        if !rem.is_empty() {
            return Err(Error::corrupt("odd rANS payload length"));
        }
        Ok(Self { words, state })
    }

    #[inline]
    pub(crate) fn decode(&mut self, model: &mut DecodeModel) -> Result<u8> {
        let slot = (self.state & SCALE_MASK) as u16;
        let (sym, cdf, freq) = model.lookup(slot);
        self.state = u32::from(freq) * (self.state >> SCALE_BITS) + u32::from(slot - cdf);
        if self.state < RANS_L {
            let (&word, rest) = self
                .words
                .split_last()
                .ok_or_else(|| Error::corrupt("truncated rANS stream"))?;
            self.words = rest;
            self.state = (self.state << 16) | u32::from(u16::from_le_bytes(word));
            if self.state < RANS_L {
                return Err(Error::corrupt("underflowed rANS state"));
            }
        }
        Ok(sym)
    }

    /// Verifies that the entire compressed stream was consumed and the decoder
    /// returned to the exact sentinel state [`RANS_L`].
    pub(crate) fn finish(self) -> Result<()> {
        if !self.words.is_empty() || self.state != RANS_L {
            return Err(Error::corrupt(
                "rANS stream did not terminate cleanly at sentinel state",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize(counts: &[u32]) -> Result<Vec<u16>> {
        let mut out = Vec::new();
        quantize_into(counts, &mut out)?;
        Ok(out)
    }

    #[test]
    fn reciprocal_division_is_exact_for_all_12bit_frequencies() {
        for freq in 1u32..=4095 {
            let rcp = (1u64 << 63).div_ceil(u64::from(freq));
            let x_max = freq << 20;
            for x in [
                0u32,
                1,
                freq.saturating_sub(1),
                freq,
                freq + 1,
                RANS_L,
                x_max.saturating_sub(freq),
                x_max - 1,
            ] {
                let q = ((u128::from(x) * u128::from(rcp)) >> 63) as u32;
                assert_eq!(q, x / freq, "mismatch for x={x}, freq={freq}");
            }
        }
    }

    #[test]
    fn decode_model_variants_match_cdf_for_every_quantile() -> Result<()> {
        for alphabet in [2usize, 8, SMALL_ALPHABET, SMALL_ALPHABET + 1, 64, 256] {
            let counts: Vec<u32> = (0..alphabet).map(|i| ((i * 37) % 19 + 1) as u32).collect();
            let freqs = quantize(&counts)?;
            let mut model = DecodeModel::from_prefix_frequencies(&freqs[..freqs.len() - 1])?;
            if alphabet <= SMALL_ALPHABET {
                assert!(matches!(model, DecodeModel::Small { .. }));
            } else {
                assert!(matches!(model, DecodeModel::Binary { .. }));
            }

            let mut expected = Vec::with_capacity(SCALE as usize);
            let mut cdf = 0u16;
            for (sym, &freq) in freqs.iter().enumerate() {
                for _ in 0..freq {
                    expected.push((sym as u8, cdf, freq));
                }
                cdf += freq;
            }
            assert_eq!(expected.len(), SCALE as usize);

            // Check before and after lazy promotion to Lookup.
            for q in 0..SCALE as u16 {
                assert_eq!(model.lookup(q), expected[usize::from(q)]);
            }
            if alphabet > SMALL_ALPHABET {
                assert!(matches!(model, DecodeModel::Lookup { .. }));
                for q in 0..SCALE as u16 {
                    assert_eq!(model.lookup(q), expected[usize::from(q)]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn worked_single_symbol_and_zero_suffix_guard() -> Result<()> {
        // Alphabet {0, 1} with counts [1, 0] -> quantized frequencies [4095, 1].
        // Encoding symbol 0 from RANS_L = 65536:
        //   q = 65536 / 4095 = 16, r = 65536 % 4095 = 16
        //   state' = (16 << 12) + 0 + 16 = 65552 = 0x0001_0010 (LE: [16, 0, 1, 0]).
        let freqs = quantize(&[1, 0])?;
        assert_eq!(freqs, vec![4095, 1]);
        let enc_model = EncodeModel::from_frequencies(&freqs)?;
        let mut dec_model = DecodeModel::from_prefix_frequencies(&freqs[..1])?;

        let mut payload = Vec::new();
        let mut enc = Encoder::new(&mut payload, 1);
        enc.encode(&enc_model, 0)?;
        let written = enc.finish();
        assert_eq!(written, 4);
        assert_eq!(payload, [16, 0, 1, 0]);

        let mut dec = Decoder::new(&payload)?;
        assert_eq!(dec.decode(&mut dec_model)?, 0);
        dec.finish()?;

        // Trying to decode a second symbol must fail (either underflow or non-sentinel finish).
        let mut dec_extra = Decoder::new(&payload)?;
        assert_eq!(dec_extra.decode(&mut dec_model)?, 0);
        assert!(dec_extra.decode(&mut dec_model).is_err());

        // Not decoding the single symbol must fail finish().
        let dec_unused = Decoder::new(&payload)?;
        assert!(dec_unused.finish().is_err());

        // Empty stream encodes as exact sentinel RANS_L = [0, 0, 1, 0].
        let mut empty = Vec::new();
        Encoder::new(&mut empty, 0).finish();
        assert_eq!(empty, [0, 0, 1, 0]);
        Decoder::new(&empty)?.finish()?;
        Ok(())
    }

    #[test]
    fn roundtrip_multi_context_skewed_and_uniform() -> Result<()> {
        let f0 = quantize(&[1000, 100, 10, 1, 0, 50])?;
        let f1 = quantize(&[1; 256])?;
        let e0 = EncodeModel::from_frequencies(&f0)?;
        let e1 = EncodeModel::from_frequencies(&f1)?;
        let mut d0 = DecodeModel::from_prefix_frequencies(&f0[..f0.len() - 1])?;
        let mut d1 = DecodeModel::from_prefix_frequencies(&f1[..f1.len() - 1])?;

        let mut seq = Vec::new();
        let mut x = 0x1234_5678_9abc_def0_u64;
        for i in 0..5000 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if i % 3 == 0 {
                seq.push((0usize, ((x >> 40) % 6) as u8));
            } else {
                seq.push((1usize, (x >> 56) as u8));
            }
        }

        let mut bytes = Vec::new();
        let mut enc = Encoder::new(&mut bytes, seq.len());
        for &(ctx, sym) in seq.iter().rev() {
            enc.encode(if ctx == 0 { &e0 } else { &e1 }, sym)?;
        }
        enc.finish();

        let mut dec = Decoder::new(&bytes)?;
        for &(ctx, expected) in &seq {
            let got = dec.decode(if ctx == 0 { &mut d0 } else { &mut d1 })?;
            assert_eq!(got, expected);
        }
        dec.finish()?;

        // Truncation, odd length, trailing words, and state below L must all be rejected.
        assert!(Decoder::new(&bytes[..bytes.len() - 1]).is_err());
        assert!(Decoder::new(&[0, 0, 0, 0]).is_err());
        let mut padded = vec![0u8, 0u8];
        padded.extend_from_slice(&bytes);
        let mut dec_pad = Decoder::new(&padded)?;
        for &(ctx, _) in &seq {
            let _ = dec_pad.decode(if ctx == 0 { &mut d0 } else { &mut d1 })?;
        }
        assert!(dec_pad.finish().is_err());
        Ok(())
    }

    #[test]
    fn reject_invalid_frequency_tables() {
        assert!(DecodeModel::from_prefix_frequencies(&[]).is_err());
        assert!(DecodeModel::from_prefix_frequencies(&[0]).is_err());
        assert!(DecodeModel::from_prefix_frequencies(&[4096]).is_err());
        assert!(DecodeModel::from_prefix_frequencies(&[2048, 2048]).is_err());
        assert!(DecodeModel::from_prefix_frequencies(&[1; 256]).is_err());
    }
}

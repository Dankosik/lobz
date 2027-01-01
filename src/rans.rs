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

/// Precision of quantized symbol probabilities in bits (`1 << 12 = 4096`).
pub(crate) const SCALE_BITS: u32 = 12;
/// Total quantized probability mass per active context.
pub(crate) const SCALE: u32 = 1 << SCALE_BITS;
const SCALE_MASK: u32 = SCALE - 1;
/// Normalization lower bound and required initial/final sentinel state.
pub(crate) const RANS_L: u32 = 1 << 16;

/// Quantizes raw symbol counts (`2..=256` entries, non-zero sum) into strictly
/// positive 12-bit frequencies summing to [`SCALE`] using exact integer
/// cumulative rounding (platform-independent, zero floating-point drift).
pub(crate) fn quantize(counts: &[u32]) -> Result<Vec<u16>> {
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
    let mut freqs = Vec::with_capacity(n);
    let mut cumulative = 0u64;
    let mut previous = 0u64;
    for &c in counts {
        cumulative += u64::from(c);
        let rounded = (free * cumulative + total / 2) / total;
        freqs.push((1 + rounded - previous) as u16);
        previous = rounded;
    }
    debug_assert_eq!(freqs.iter().map(|&f| u32::from(f)).sum::<u32>(), SCALE);
    Ok(freqs)
}

#[derive(Clone, Copy)]
struct EncEntry {
    cdf: u16,
    freq: u16,
    /// Exact 64-bit reciprocal `ceil(2^64 / freq)` for `freq >= 2` (`0` when `freq == 1`).
    /// For every `freq in 2..=4095` and every `x: u32`, `((x as u128 * rcp as u128) >> 64) as u32 == x / freq`.
    rcp: u64,
}

/// Static encoder lookup table for one active context.
pub(crate) struct EncodeModel {
    entries: Vec<EncEntry>,
}

impl EncodeModel {
    pub(crate) fn from_frequencies(freqs: &[u16]) -> Result<Self> {
        let n = freqs.len();
        if !(2..=256).contains(&n) {
            return Err(Error::corrupt("invalid rANS alphabet size"));
        }
        let mut entries = Vec::with_capacity(n);
        let mut cdf = 0u32;
        for &freq in freqs {
            if freq == 0 {
                return Err(Error::corrupt("zero rANS symbol frequency"));
            }
            let rcp = if freq == 1 {
                0
            } else {
                (1u128 << 64).div_ceil(u128::from(freq)) as u64
            };
            entries.push(EncEntry {
                cdf: cdf as u16,
                freq,
                rcp,
            });
            cdf += u32::from(freq);
        }
        if cdf != SCALE {
            return Err(Error::corrupt("rANS frequencies do not sum to 4096"));
        }
        Ok(Self { entries })
    }
}

/// Static decoder lookup table for one active context.
///
/// Uses a single zero-copy-allocated 4 KiB `slot_to_sym` array plus a fixed
/// 256-entry `(cdf, freq)` array so the inner decode loop performs zero bounds
/// checks and stays cache-friendly.
pub(crate) struct DecodeModel {
    slot_to_sym: Box<[u8; SCALE as usize]>,
    sym_table: [(u16, u16); 256],
}

impl DecodeModel {
    /// Builds a decoder table from the transmitted `n - 1` prefix frequencies;
    /// the final symbol receives the remaining probability mass `SCALE - sum`.
    pub(crate) fn from_prefix_frequencies(prefix: &[u16]) -> Result<Self> {
        let last = prefix.len();
        if !(1..=255).contains(&last) {
            return Err(Error::corrupt("invalid rANS prefix length"));
        }
        let mut slots = vec![0u8; SCALE as usize];
        let mut sym_table = [(0u16, 0u16); 256];
        let mut cdf = 0u32;
        for (sym, &freq) in prefix.iter().enumerate() {
            if freq == 0 || cdf + u32::from(freq) >= SCALE {
                return Err(Error::corrupt("invalid rANS symbol frequency"));
            }
            let start = cdf as usize;
            let end = start + usize::from(freq);
            slots[start..end].fill(sym as u8);
            sym_table[sym] = (cdf as u16, freq);
            cdf += u32::from(freq);
        }
        let tail_freq = SCALE - cdf;
        slots[cdf as usize..SCALE as usize].fill(last as u8);
        sym_table[last] = (cdf as u16, tail_freq as u16);
        let slot_to_sym: Box<[u8; SCALE as usize]> = slots
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::corrupt("rANS table allocation"))?;
        Ok(Self {
            slot_to_sym,
            sym_table,
        })
    }
}

/// 12-bit rANS encoder emitting little-endian 16-bit words and a 32-bit final state.
pub(crate) struct Encoder {
    state: u32,
    words: Vec<u16>,
}

impl Encoder {
    pub(crate) fn new(expected_symbols: usize) -> Self {
        Self {
            state: RANS_L,
            words: Vec::with_capacity(expected_symbols / 4 + 8),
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
        let x_max = freq << 20;
        if self.state >= x_max {
            self.words.push(self.state as u16);
            self.state >>= 16;
        }
        let (q, r) = if entry.rcp == 0 {
            (self.state, 0)
        } else {
            let q = ((u128::from(self.state) * u128::from(entry.rcp)) >> 64) as u32;
            (q, self.state - q * freq)
        };
        self.state = (q << SCALE_BITS) + u32::from(entry.cdf) + r;
        Ok(())
    }

    /// Appends the encoded rANS byte payload to `dst` and returns the byte count written.
    pub(crate) fn finish(self, dst: &mut Vec<u8>) -> usize {
        let bytes = self.words.len() * 2 + 4;
        dst.reserve(bytes);
        for word in self.words {
            dst.extend_from_slice(&word.to_le_bytes());
        }
        dst.extend_from_slice(&self.state.to_le_bytes());
        bytes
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
    pub(crate) fn decode(&mut self, model: &DecodeModel) -> Result<u8> {
        let slot = (self.state & SCALE_MASK) as usize;
        let sym = model.slot_to_sym[slot];
        let (cdf, freq) = model.sym_table[usize::from(sym)];
        self.state = u32::from(freq) * (self.state >> SCALE_BITS) + (slot as u32 - u32::from(cdf));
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

    #[test]
    fn reciprocal_division_is_exact_for_all_12bit_frequencies() {
        for freq in 2u32..=4095 {
            let rcp = (1u128 << 64).div_ceil(u128::from(freq)) as u64;
            let x_max = freq << 20;
            for x in [
                0u32,
                1,
                freq - 1,
                freq,
                freq + 1,
                RANS_L,
                x_max - 1,
                u32::MAX - freq,
                u32::MAX - 1,
                u32::MAX,
            ] {
                let q = ((u128::from(x) * u128::from(rcp)) >> 64) as u32;
                assert_eq!(q, x / freq, "mismatch for x={x}, freq={freq}");
            }
        }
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
        let dec_model = DecodeModel::from_prefix_frequencies(&freqs[..1])?;

        let mut enc = Encoder::new(1);
        enc.encode(&enc_model, 0)?;
        let mut payload = Vec::new();
        enc.finish(&mut payload);
        assert_eq!(payload, [16, 0, 1, 0]);

        let mut dec = Decoder::new(&payload)?;
        assert_eq!(dec.decode(&dec_model)?, 0);
        dec.finish()?;

        // Trying to decode a second symbol must fail (either underflow or non-sentinel finish).
        let mut dec_extra = Decoder::new(&payload)?;
        assert_eq!(dec_extra.decode(&dec_model)?, 0);
        assert!(dec_extra.decode(&dec_model).is_err());

        // Not decoding the single symbol must fail finish().
        let dec_unused = Decoder::new(&payload)?;
        assert!(dec_unused.finish().is_err());

        // Empty stream encodes as exact sentinel RANS_L = [0, 0, 1, 0].
        let mut empty = Vec::new();
        Encoder::new(0).finish(&mut empty);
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
        let d0 = DecodeModel::from_prefix_frequencies(&f0[..f0.len() - 1])?;
        let d1 = DecodeModel::from_prefix_frequencies(&f1[..f1.len() - 1])?;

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

        let mut enc = Encoder::new(seq.len());
        for &(ctx, sym) in seq.iter().rev() {
            enc.encode(if ctx == 0 { &e0 } else { &e1 }, sym)?;
        }
        let mut bytes = Vec::new();
        enc.finish(&mut bytes);

        let mut dec = Decoder::new(&bytes)?;
        for &(ctx, expected) in &seq {
            let got = dec.decode(if ctx == 0 { &d0 } else { &d1 })?;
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
            let _ = dec_pad.decode(if ctx == 0 { &d0 } else { &d1 })?;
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

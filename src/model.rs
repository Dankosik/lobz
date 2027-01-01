//! Contextual 12-bit rANS model and split literal-bit stream for lobz.
//!
//! Each symbol belongs to one of 17,376 sparse contexts spanning price, command,
//! and argument families. Small values (`< 32`) map directly to single symbols;
//! larger values split into a coarse log-bucket symbol (preserving protected
//! low flag bits) plus exact raw mid-bits written to a separate packed bit tape.

use crate::{
    codec::{table, take},
    error::{Error, Result},
    rans::{self, DecodeModel, EncodeModel},
};

#[derive(Clone, Copy)]
pub(crate) struct Ctx(pub(crate) u32, pub(crate) u32, pub(crate) u32);

pub(crate) trait Stream {
    const WRITE: bool;
    const OPTIMIZE: bool = false;
    fn price(&self, _: Ctx, _: u64) -> u32 {
        0
    }
    fn integer(&mut self, ctx: Ctx, input: u64) -> Result<u64>;
}

const PRICE: usize = 8 * 7 * 3 * 4 * 4;
const COMMAND: usize = 16 * 4 * 4 * 4 * 4 * 3;
const ARGUMENT: usize = 10 * 5 * 4 * 3 * 4;
pub(crate) const CONTEXTS: usize = PRICE + COMMAND + ARGUMENT;
const SMALL: u64 = 32;
const MAX_VALUE: u64 = 1u64 << 61;

// Collapse the sparse context lattice used by the order-book predictor.
#[inline]
fn index(Ctx(a, b, d): Ctx) -> usize {
    let (a, b, d) = (a as usize, b as usize, d as usize);
    if a < 8 {
        let depth = (d >> 8) & 3;
        let d = d & 255;
        let n = (b & 15).min(6);
        let tag = match b >> 4 {
            0 => 0,
            1 | 2 => 1,
            _ => 2,
        };
        let gap = if d >= 128 {
            0
        } else if d == 0 {
            1
        } else if d <= 3 {
            2
        } else {
            3
        };
        (((a * 7 + n) * 3 + tag) * 4 + gap) * 4 + depth
    } else if a < 24 {
        let place = b & 3;
        let prev = match b >> 2 {
            0 => 0,
            1 | 2 => 1,
            3 | 5 => 2,
            _ => 3,
        };
        let gap = match d & 63 {
            0 => 0,
            1..=3 => 1,
            4..=7 => 2,
            _ => 3,
        };
        let depth = (d >> 6) & 3;
        let age = (d >> 8).min(2);
        PRICE + (((((a - 8) * 4 + place) * 4 + prev) * 4 + gap) * 4 + depth) * 3 + age
    } else {
        let w = (b & 31).min(4);
        let place = b >> 5;
        let depth = (d >> 10) & 3;
        let gap = match (d >> 4) & 63 {
            0 => 0,
            1..=4 => 1,
            _ => 2,
        };
        PRICE + COMMAND + ((((a - 30) * 5 + w) * 4 + place) * 3 + gap) * 4 + depth
    }
}

// Small values are single symbols. Price commands carry the occupancy selector
// and direction in their low two bits. Delta commands carry sign in the low bit.
// Keep those bits in the entropy-coded symbol together with the exponent.
#[inline]
fn protected_bits(Ctx(a, _, _): Ctx) -> u32 {
    if a < 8 {
        2
    } else {
        u32::from(matches!(a, 32 | 33 | 36 | 37))
    }
}

// Fixed-point log2 approximation in 1/64-bit units (deterministic integer math
// for encoder cost estimation; never affects wire compatibility).
#[inline]
fn log2q6(x: u32) -> i32 {
    let bits = x.ilog2();
    let frac = ((x << (31 - bits)) >> 25) as i32 - 64;
    64 * bits as i32 + frac + ((frac * (64 - frac) * 22 + 2048) >> 12)
}

#[derive(Default)]
struct Tails {
    data: Vec<u8>,
    bits: u64,
    partial: u64,
}

impl Tails {
    #[inline]
    fn push(&mut self, value: u64, n: u32) {
        let offset = (self.bits as u32) & 63;
        self.partial |= value << offset;
        self.bits += u64::from(n);
        if offset + n >= 64 {
            self.data.extend_from_slice(&self.partial.to_le_bytes());
            self.partial = value >> (64 - offset);
        }
    }

    fn finish(mut self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.bits.to_le_bytes());
        if self.bits & 63 != 0 {
            self.data.extend_from_slice(&self.partial.to_le_bytes());
        }
        let byte_len = self.bits.div_ceil(8) as usize;
        dst.extend_from_slice(&self.data[..byte_len]);
    }
}

#[inline]
fn token(ctx: Ctx, v: u64) -> (usize, u32) {
    if v < SMALL {
        return (v as usize, 0);
    }
    let exp = v.ilog2();
    let b = protected_bits(ctx);
    let n = exp - 2;
    let low = (v & ((1 << b) - 1)) as u32;
    let high = ((v >> (n + b)) & ((1 << (2 - b)) - 1)) as u32;
    (
        (SMALL as u32 + ((exp - 5) << 2) + (high << b) + low) as usize,
        n,
    )
}

pub(crate) struct Trainer(Vec<[u32; 256]>);

impl Trainer {
    pub(crate) fn new() -> Self {
        Self(vec![[0; 256]; CONTEXTS])
    }

    pub(crate) fn costs(self) -> Vec<[u16; 256]> {
        self.0
            .into_iter()
            .map(|hist| {
                let total: u32 = hist.iter().sum();
                if total == 0 {
                    return [8 * 64; 256];
                }
                let ceiling = log2q6(total.saturating_mul(2).saturating_add(2));
                hist.map(|f| (ceiling - log2q6(f.saturating_mul(2).saturating_add(1))) as u16)
            })
            .collect()
    }
}

impl Stream for Trainer {
    const WRITE: bool = true;

    #[inline]
    fn integer(&mut self, ctx: Ctx, val: u64) -> Result<u64> {
        if val >= MAX_VALUE {
            return Err(Error::invalid_input("value exceeds lobz symbol domain"));
        }
        if ctx.0 >= 8 {
            self.0[index(ctx)][token(ctx, val).0] += 1;
        }
        Ok(val)
    }
}

pub(crate) struct Writer {
    counts: Vec<[u32; 256]>,
    symbols: Vec<u32>,
    tails: Tails,
    costs: Vec<[u16; 256]>,
}

impl Writer {
    pub(crate) fn new(rows: usize, costs: Vec<[u16; 256]>) -> Self {
        Self {
            counts: vec![[0; 256]; CONTEXTS],
            symbols: Vec::with_capacity(rows.saturating_mul(3)),
            tails: Tails::default(),
            costs,
        }
    }

    pub(crate) fn finish(self, dst: &mut Vec<u8>) -> Result<()> {
        let mut models: Vec<Option<EncodeModel>> = Vec::with_capacity(CONTEXTS);
        let mut frequencies = Vec::<u16>::new();
        for hist in &self.counts {
            let Some(max) = hist.iter().rposition(|&n| n > 0) else {
                frequencies.push(0);
                models.push(None);
                continue;
            };
            let last = max.max(1);
            let quantized = rans::quantize(&hist[..=last])?;
            frequencies.push(last as u16);
            frequencies.extend_from_slice(&quantized[..last]);
            models.push(Some(EncodeModel::from_frequencies(&quantized)?));
        }
        let packed = pco::standalone::simple_compress(&frequencies, &pco::ChunkConfig::default())?;
        let packed_len = u32::try_from(packed.len())
            .map_err(|_| Error::LimitExceeded("frequency table exceeds u32 length"))?;
        dst.extend_from_slice(&packed_len.to_le_bytes());
        dst.extend_from_slice(&packed);

        self.tails.finish(dst);

        let mut ans = rans::Encoder::new(self.symbols.len());
        for sym_entry in self.symbols.into_iter().rev() {
            let model = models[(sym_entry >> 8) as usize]
                .as_ref()
                .ok_or_else(|| Error::corrupt("missing encoder context"))?;
            ans.encode(model, (sym_entry & 255) as u8)?;
        }
        let len_pos = dst.len();
        dst.extend_from_slice(&0u32.to_le_bytes());
        let ans_bytes = ans.finish(dst);
        let ans_len = u32::try_from(ans_bytes)
            .map_err(|_| Error::LimitExceeded("rANS payload exceeds u32 length"))?;
        dst[len_pos..len_pos + 4].copy_from_slice(&ans_len.to_le_bytes());
        Ok(())
    }
}

impl Stream for Writer {
    const WRITE: bool = true;
    const OPTIMIZE: bool = true;

    #[inline]
    fn price(&self, ctx: Ctx, v: u64) -> u32 {
        if v >= MAX_VALUE {
            return u32::MAX / 4;
        }
        let (s, n) = token(ctx, v);
        u32::from(self.costs[index(ctx)][s]) + n * 64
    }

    #[inline]
    fn integer(&mut self, ctx: Ctx, v: u64) -> Result<u64> {
        if v >= MAX_VALUE {
            return Err(Error::invalid_input("value exceeds lobz symbol domain"));
        }
        let id = index(ctx);
        let (symbol, n) = token(ctx, v);
        if n > 0 {
            let b = protected_bits(ctx);
            self.tails.push((v >> b) & ((1 << n) - 1), n);
        }
        self.symbols.push((id * 256 + symbol) as u32);
        self.counts[id][symbol] += 1;
        Ok(v)
    }
}

pub(crate) struct Reader<'a> {
    models: Vec<Option<Box<DecodeModel>>>,
    ans: rans::Decoder<'a>,
    tails: &'a [u8],
    offset: usize,
    bits: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(mut bytes: &'a [u8]) -> Result<Self> {
        let mut models: Vec<Option<Box<DecodeModel>>> = Vec::with_capacity(CONTEXTS);
        let n = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let (packed, mut bytes) = bytes
            .split_at_checked(n)
            .ok_or_else(|| Error::corrupt("truncated frequency table"))?;
        let freq = table::<u16>(packed, CONTEXTS * 256)?;
        let mut rest = freq.as_slice();
        for _ in 0..CONTEXTS {
            let (&last, tail) = rest
                .split_first()
                .ok_or_else(|| Error::corrupt("truncated context header"))?;
            rest = tail;
            if last == 0 {
                models.push(None);
                continue;
            }
            if last >= 256 {
                return Err(Error::corrupt("invalid symbol range"));
            }
            let (freqs, next) = rest
                .split_at_checked(usize::from(last))
                .ok_or_else(|| Error::corrupt("truncated context frequencies"))?;
            rest = next;
            models.push(Some(Box::new(DecodeModel::from_prefix_frequencies(freqs)?)));
        }
        if !rest.is_empty() {
            return Err(Error::corrupt("extra frequency entries"));
        }

        let bits_u64 = u64::from_le_bytes(take(&mut bytes)?);
        let bits =
            usize::try_from(bits_u64).map_err(|_| Error::corrupt("literal bit length overflow"))?;
        let tail_bytes = bits.div_ceil(8);
        let (tails, mut bytes) = bytes
            .split_at_checked(tail_bytes)
            .ok_or_else(|| Error::corrupt("truncated literal stream"))?;
        if bits % 8 != 0 && tails[tail_bytes - 1] >> (bits % 8) != 0 {
            return Err(Error::corrupt("non-zero literal padding bits"));
        }

        let ans_len = u32::from_le_bytes(take(&mut bytes)?) as usize;
        let (payload, trailing) = bytes
            .split_at_checked(ans_len)
            .ok_or_else(|| Error::corrupt("truncated rANS stream"))?;
        if !trailing.is_empty() {
            return Err(Error::corrupt("trailing bytes after rANS stream"));
        }
        let ans = rans::Decoder::new(payload)?;
        Ok(Self {
            models,
            ans,
            tails,
            offset: 0,
            bits,
        })
    }

    #[inline]
    fn literal(&mut self, n: usize) -> Result<u64> {
        let next = self
            .offset
            .checked_add(n)
            .filter(|&end| end <= self.bits)
            .ok_or_else(|| Error::corrupt("short literal stream"))?;
        let start = self.offset / 8;
        let shift = self.offset % 8;
        self.offset = next;
        let slice = &self.tails[start..];
        let low = if let Some(word) = slice.first_chunk::<8>() {
            u64::from_le_bytes(*word)
        } else {
            let mut word = [0u8; 8];
            word[..slice.len()].copy_from_slice(slice);
            u64::from_le_bytes(word)
        };
        let mut value = low >> shift;
        if shift + n > 64 {
            let extra = *slice
                .get(8)
                .ok_or_else(|| Error::corrupt("short literal tail byte"))?;
            value |= u64::from(extra) << (64 - shift);
        }
        Ok(value & ((1u64 << n) - 1))
    }

    pub(crate) fn finish(self) -> Result<()> {
        if self.offset != self.bits {
            return Err(Error::corrupt("unconsumed literal bits"));
        }
        self.ans.finish()
    }
}

impl Stream for Reader<'_> {
    const WRITE: bool = false;

    #[inline]
    fn integer(&mut self, ctx: Ctx, _: u64) -> Result<u64> {
        let model = self.models[index(ctx)]
            .as_ref()
            .ok_or_else(|| Error::corrupt("missing rANS context"))?;
        let symbol = u64::from(self.ans.decode(model)?);
        if symbol < SMALL {
            return Ok(symbol);
        }
        let b = protected_bits(ctx);
        let literal = symbol - SMALL;
        let n = (literal >> 2) as u32 + 3;
        if n > 58 {
            return Err(Error::corrupt("literal width exceeds 58 bits"));
        }
        let mid = self.literal(n as usize)?;
        let low = literal & ((1 << b) - 1);
        let high = (4 | (literal & 3)) >> b;
        Ok((high << (n + b)) | (mid << b) | low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitions_preserve_signs_and_bit_boundaries() -> Result<()> {
        let contexts = [
            Ctx(0, 0, 0),
            Ctx(3, 117, 6),
            Ctx(18, 19, 133),
            Ctx(32, 32, 1),
            Ctx(39, 66, 2),
        ];
        // Include an initial 7-bit literal so subsequent 58-bit literals span 9 bytes.
        let mut items = vec![(contexts[0], 512), (contexts[0], MAX_VALUE - 1)];
        for &c in &contexts {
            for j in 0..61 {
                for v in [(1u64 << j) - 1, 1u64 << j, (1u64 << j) + 1] {
                    if v < MAX_VALUE {
                        items.push((c, v));
                    }
                }
            }
        }
        let mut trainer = Trainer::new();
        for &(c, v) in &items {
            trainer.integer(c, v)?;
        }
        let mut writer = Writer::new(items.len(), trainer.costs());
        for &(c, v) in &items {
            writer.integer(c, v)?;
        }
        let mut data = Vec::new();
        writer.finish(&mut data)?;

        let mut reader = Reader::new(&data)?;
        for &(c, expected) in &items {
            assert_eq!(reader.integer(c, 0)?, expected);
        }
        reader.finish()?;

        // Reject values >= 2^61 and corrupted padding bits.
        assert!(Trainer::new().integer(contexts[0], MAX_VALUE).is_err());
        let mut bad = data.clone();
        bad.push(0);
        assert!(Reader::new(&bad).is_err());
        Ok(())
    }
}

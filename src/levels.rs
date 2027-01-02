//! Stateful L2 order-book predictor for price indices and integer quantities.
//!
//! Ordered prices are encoded as active-level ranks, inactive-level ranks
//! (`select_inactive`), or signed offsets from the best price, outer edge, or
//! preceding update. Each price level remembers its last two quantities, 12
//! recent reversals (v2 also supports absolute returns), and shares a 4,096-entry
//! recent-lot ring plus a frequency-ordered, equal-code-length bucket-sorted
//! group vocabulary.

use crate::{
    codec::{Frame, decode_compact_u32},
    error::{Error, Result},
    model::{ARG_TAG_STRIDE, Ctx, Stream, arg_context_base, index_command},
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::{Level as SimdLevel, dispatch};

#[inline]
fn zig(d: i64) -> u64 {
    ((d << 1) ^ (d >> 63)) as u64
}

#[inline]
fn inv(x: u64) -> i64 {
    ((x >> 1) as i64) ^ -((x & 1) as i64)
}

#[inline]
fn width(n: u64) -> u32 {
    n.bit_width()
}

// Dense direct arrays for compact/populated grids (up to 16k ticks when rows
// justify it); compact touched-level pool for wide or sparse grids up to
// MAX_PRICE_SPAN (2^20).
const DENSE_SMALL: usize = 512;
const DENSE_MAX: usize = 16_384;
const DENSE_DICT_LAST: usize = 16_384;

#[inline]
fn use_dense(span: usize, rows: usize) -> bool {
    span <= DENSE_SMALL || (span <= DENSE_MAX && span <= rows)
}

/// Precomputed 8-bit rank-to-bit-position lookup table for broadword `select64`
/// (Sebastiano Vigna's SWAR algorithm).
const SELECT_U8: [u8; 2048] = {
    let mut lut = [0u8; 2048];
    let mut rank = 0usize;
    while rank < 8 {
        let mut byte = 0usize;
        while byte < 256 {
            let mut b = byte as u8;
            let mut r = rank;
            let mut bit = 0u8;
            while b != 0 {
                let tz = b.trailing_zeros() as u8;
                if r == 0 {
                    bit = tz;
                    break;
                }
                b &= b - 1;
                r -= 1;
            }
            lut[(rank << 8) | byte] = bit;
            byte += 1;
        }
        rank += 1;
    }
    lut
};

/// Branchless broadword `select_in_word` (Vigna SWAR popcount prefix-sum +
/// 8-bit LUT): finds the 0-based bit position of the `n`-th set bit in `word`.
#[allow(clippy::inline_always)]
#[inline(always)]
fn select_in_word(word: u64, n: usize) -> usize {
    const ONES_STEP4: u64 = 0x1111_1111_1111_1111;
    const ONES_STEP8: u64 = 0x0101_0101_0101_0101;
    const MSB_STEP8: u64 = 0x8080_8080_8080_8080;

    if n == 0 {
        return word.trailing_zeros() as usize;
    }

    let mut s = word;
    s = s.wrapping_sub((s & (0xA * ONES_STEP4)) >> 1);
    s = (s & (0x3 * ONES_STEP4)).wrapping_add((s >> 2) & (0x3 * ONES_STEP4));
    s = (s.wrapping_add(s >> 4)) & (0xF * ONES_STEP8);
    let byte_sums = s.wrapping_mul(ONES_STEP8);

    let step8 = (n as u64).wrapping_mul(ONES_STEP8);
    let geq_step8 = (step8 | MSB_STEP8).wrapping_sub(byte_sums) & MSB_STEP8;
    let place = (geq_step8.count_ones() as usize) * 8;
    let byte_rank = n.wrapping_sub((((byte_sums << 8) >> place) & 0xFF) as usize);
    let byte = ((word >> place) & 0xFF) as usize;
    place + usize::from(SELECT_U8[((byte_rank << 8) | byte) & 2047])
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum GridMode {
    #[default]
    Flat,
    Blocked,
    Fenwick,
}

/// Adaptive 3-tier active-level bitmap:
/// - `Flat` (`span <= 512`, `<= 8` words = 1 cache line): raw bitset, zero summary writes.
/// - `Blocked` (`513..=16_384`, `<= 256` words): flat 8-word (512-tick) block
///   counts (`<= 32` `u16`s = 1 cache line), giving 1-instruction `set` updates
///   and cache-line-resident `rank`/`select`/`min`/`max`.
/// - `Fenwick` (`span > 16_384`, up to `2^20`): 2-level non-empty hierarchy for
///   O(1) `min`/`max` + Fenwick tree with binary lifting over 4-word blocks for
///   O(log(span/256)) `rank`/`select`/`set`.
#[derive(Default)]
struct Grid {
    words: Vec<u64>,
    blocks: Vec<u16>,
    nonempty1: Vec<u64>,
    nonempty2: Vec<u64>,
    /// 1-indexed Fenwick tree of set-bit counts per 4-word (256-bit) block.
    bit: Vec<u32>,
    num_words: usize,
    num_blocks: usize,
    n1_len: usize,
    n2_len: usize,
    bit_top: usize,
    min: usize,
    max: usize,
    extent: usize,
    mode: GridMode,
}

impl Grid {
    fn reset(&mut self, n: usize) {
        let num_words = n.div_ceil(64);
        self.words.clear();
        // Keep one trailing sentinel zero word so `contains(span)` stays in bounds
        // when `last == span - 1` produces `start == span`.
        self.words.resize(num_words + 1, 0);

        if num_words <= 8 {
            self.mode = GridMode::Flat;
            self.num_blocks = 0;
            self.n1_len = 0;
            self.n2_len = 0;
            self.bit_top = 0;
        } else if num_words <= 256 {
            self.mode = GridMode::Blocked;
            let num_blocks = num_words.div_ceil(8);
            self.blocks.clear();
            self.blocks.resize(num_blocks, 0);
            self.num_blocks = num_blocks;
            self.n1_len = 0;
            self.n2_len = 0;
            self.bit_top = 0;
        } else {
            self.mode = GridMode::Fenwick;
            let num_blocks = num_words.div_ceil(4);
            let n1_len = num_words.div_ceil(64);
            let n2_len = n1_len.div_ceil(64);
            self.nonempty1.clear();
            self.nonempty1.resize(n1_len, 0);
            self.nonempty2.clear();
            self.nonempty2.resize(n2_len, 0);
            self.bit.clear();
            self.bit.resize(num_blocks + 1, 0);
            self.num_blocks = num_blocks;
            self.n1_len = n1_len;
            self.n2_len = n2_len;
            self.bit_top = 1usize << (usize::BITS - 1 - num_blocks.leading_zeros());
        }

        self.num_words = num_words;
        self.min = n;
        self.max = 0;
        self.extent = n;
    }

    #[inline]
    fn bit_add(&mut self, block: usize, delta: u32) {
        let mut idx = block + 1;
        let len = self.bit.len();
        while idx < len {
            self.bit[idx] = self.bit[idx].wrapping_add(delta);
            idx += idx.isolate_lowest_one();
        }
    }

    #[inline]
    fn bit_sum(&self, mut blocks_prefix: usize) -> usize {
        let mut sum = 0usize;
        while blocks_prefix > 0 {
            sum += self.bit[blocks_prefix] as usize;
            blocks_prefix &= blocks_prefix - 1;
        }
        sum
    }

    #[inline]
    fn next_set_word(&self, from_word: usize) -> Option<usize> {
        let s1 = from_word >> 6;
        if s1 >= self.n1_len {
            return None;
        }
        let m1 = self.nonempty1[s1] & (u64::MAX << (from_word & 63));
        if m1 != 0 {
            return Some((s1 << 6) + m1.trailing_zeros() as usize);
        }
        let next_s1 = s1 + 1;
        let mut s2 = next_s1 >> 6;
        if s2 >= self.n2_len {
            return None;
        }
        let mut m2 = self.nonempty2[s2] & (u64::MAX << (next_s1 & 63));
        while m2 == 0 {
            s2 += 1;
            if s2 >= self.n2_len {
                return None;
            }
            m2 = self.nonempty2[s2];
        }
        let found_s1 = (s2 << 6) + m2.trailing_zeros() as usize;
        Some((found_s1 << 6) + self.nonempty1[found_s1].trailing_zeros() as usize)
    }

    #[inline]
    fn prev_set_word(&self, from_word: usize) -> usize {
        let s1 = from_word >> 6;
        let m1 = self.nonempty1[s1] & (u64::MAX >> (63 - (from_word & 63)));
        if m1 != 0 {
            return (s1 << 6) + 63 - m1.leading_zeros() as usize;
        }
        let prev_s1 = s1 - 1;
        let mut s2 = prev_s1 >> 6;
        let mut m2 = self.nonempty2[s2] & (u64::MAX >> (63 - (prev_s1 & 63)));
        while m2 == 0 {
            s2 -= 1;
            m2 = self.nonempty2[s2];
        }
        let found_s1 = (s2 << 6) + 63 - m2.leading_zeros() as usize;
        (found_s1 << 6) + 63 - self.nonempty1[found_s1].leading_zeros() as usize
    }

    #[inline]
    fn set(&mut self, i: usize, present: bool) {
        let wi = i >> 6;
        let b = 1u64 << (i & 63);
        let old = self.words[wi];
        if present {
            let next = old | b;
            if next == old {
                return;
            }
            self.words[wi] = next;
            match self.mode {
                GridMode::Flat => {}
                GridMode::Blocked => {
                    self.blocks[wi >> 3] += 1;
                }
                GridMode::Fenwick => {
                    if old == 0 {
                        let s1 = wi >> 6;
                        let prev1 = self.nonempty1[s1];
                        self.nonempty1[s1] = prev1 | (1u64 << (wi & 63));
                        if prev1 == 0 {
                            self.nonempty2[s1 >> 6] |= 1u64 << (s1 & 63);
                        }
                    }
                    self.bit_add(wi >> 2, 1);
                }
            }
            self.min = self.min.min(i);
            self.max = self.max.max(i);
        } else {
            let next = old & !b;
            if next == old {
                return;
            }
            self.words[wi] = next;
            match self.mode {
                GridMode::Flat => {
                    if self.min == i {
                        if next != 0 {
                            self.min = (wi << 6) + next.trailing_zeros() as usize;
                        } else {
                            let mut k = wi + 1;
                            while k < self.num_words && self.words[k] == 0 {
                                k += 1;
                            }
                            self.min = if k < self.num_words {
                                (k << 6) + self.words[k].trailing_zeros() as usize
                            } else {
                                self.extent
                            };
                        }
                    }
                    if self.max == i {
                        if self.min == self.extent {
                            self.max = 0;
                        } else if next != 0 {
                            self.max = (wi << 6) + 63 - next.leading_zeros() as usize;
                        } else {
                            let mut k = wi - 1;
                            while self.words[k] == 0 {
                                k -= 1;
                            }
                            self.max = (k << 6) + 63 - self.words[k].leading_zeros() as usize;
                        }
                    }
                }
                GridMode::Blocked => {
                    let blk = wi >> 3;
                    self.blocks[blk] -= 1;
                    if self.min == i {
                        if next != 0 {
                            self.min = (wi << 6) + next.trailing_zeros() as usize;
                        } else if self.blocks[blk] != 0 {
                            let mut k = wi + 1;
                            while self.words[k] == 0 {
                                k += 1;
                            }
                            self.min = (k << 6) + self.words[k].trailing_zeros() as usize;
                        } else {
                            let mut nb = blk + 1;
                            while nb < self.num_blocks && self.blocks[nb] == 0 {
                                nb += 1;
                            }
                            self.min = if nb < self.num_blocks {
                                let mut k = nb << 3;
                                while self.words[k] == 0 {
                                    k += 1;
                                }
                                (k << 6) + self.words[k].trailing_zeros() as usize
                            } else {
                                self.extent
                            };
                        }
                    }
                    if self.max == i {
                        if self.min == self.extent {
                            self.max = 0;
                        } else if next != 0 {
                            self.max = (wi << 6) + 63 - next.leading_zeros() as usize;
                        } else if self.blocks[blk] != 0 {
                            let mut k = wi - 1;
                            while self.words[k] == 0 {
                                k -= 1;
                            }
                            self.max = (k << 6) + 63 - self.words[k].leading_zeros() as usize;
                        } else {
                            let mut pb = blk - 1;
                            while self.blocks[pb] == 0 {
                                pb -= 1;
                            }
                            let mut k = (pb << 3) + 7;
                            while self.words[k] == 0 {
                                k -= 1;
                            }
                            self.max = (k << 6) + 63 - self.words[k].leading_zeros() as usize;
                        }
                    }
                }
                GridMode::Fenwick => {
                    if next == 0 {
                        let s1 = wi >> 6;
                        let next1 = self.nonempty1[s1] & !(1u64 << (wi & 63));
                        self.nonempty1[s1] = next1;
                        if next1 == 0 {
                            self.nonempty2[s1 >> 6] &= !(1u64 << (s1 & 63));
                        }
                    }
                    self.bit_add(wi >> 2, u32::MAX);
                    if self.min == i {
                        if next != 0 {
                            self.min = (wi << 6) + next.trailing_zeros() as usize;
                        } else {
                            self.min = self.next_set_word(wi + 1).map_or(self.extent, |k| {
                                (k << 6) + self.words[k].trailing_zeros() as usize
                            });
                        }
                    }
                    if self.max == i {
                        if self.min == self.extent {
                            self.max = 0;
                        } else if next != 0 {
                            self.max = (wi << 6) + 63 - next.leading_zeros() as usize;
                        } else {
                            let k = self.prev_set_word(wi - 1);
                            self.max = (k << 6) + 63 - self.words[k].leading_zeros() as usize;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn depth(&self, point: usize) -> u32 {
        if point <= self.min {
            0
        } else if point + 3 >= self.max {
            3
        } else if point - self.min <= 7 {
            1
        } else {
            2
        }
    }

    #[inline]
    fn contains(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline]
    fn rank(&self, start: usize, x: usize) -> usize {
        let mut i = start >> 6;
        let target = x >> 6;
        let word = self.words[i] & (u64::MAX << (start & 63));
        if i == target {
            return (word & ((1u64 << (x & 63)) - 1)).count_ones() as usize;
        }
        let mut n = word.count_ones() as usize;
        i += 1;
        if target - i <= 8 || self.mode == GridMode::Flat {
            while i < target {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
        } else if self.mode == GridMode::Blocked {
            let first_block_end = (i + 7) & !7;
            while i < first_block_end {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
            let mut b = i >> 3;
            let target_b = target >> 3;
            while b < target_b {
                n += usize::from(self.blocks[b]);
                b += 1;
            }
            i = target_b << 3;
            while i < target {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
        } else {
            let b_start_next = ((start >> 6) >> 2) + 1;
            let first_block_end = b_start_next << 2;
            while i < first_block_end {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
            let b_target = target >> 2;
            if b_target > b_start_next {
                n += self.bit_sum(b_target) - self.bit_sum(b_start_next);
            }
            i = b_target << 2;
            while i < target {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
        }
        n + (self.words[target] & ((1u64 << (x & 63)) - 1)).count_ones() as usize
    }

    #[inline]
    fn select(&self, start: usize, mut n: usize) -> Result<usize> {
        let mut i = start >> 6;
        let limit = self.num_words;
        if i >= limit {
            return Err(Error::corrupt("price rank exceeds active grid"));
        }
        let word = self.words[i] & (u64::MAX << (start & 63));
        if n == 0 && word != 0 {
            return Ok((i << 6) + word.trailing_zeros() as usize);
        }
        let one = word.count_ones() as usize;
        if n < one {
            return Ok((i << 6) + select_in_word(word, n));
        }
        n -= one;
        i += 1;

        match self.mode {
            GridMode::Flat => {
                while i < limit {
                    let word = self.words[i];
                    let one = word.count_ones() as usize;
                    if n < one {
                        return Ok((i << 6) + select_in_word(word, n));
                    }
                    n -= one;
                    i += 1;
                }
                Err(Error::corrupt("price rank exceeds active grid"))
            }
            GridMode::Blocked => {
                let first_block_end = ((i + 7) & !7).min(limit);
                while i < first_block_end {
                    let word = self.words[i];
                    let one = word.count_ones() as usize;
                    if n < one {
                        return Ok((i << 6) + select_in_word(word, n));
                    }
                    n -= one;
                    i += 1;
                }
                if i >= limit {
                    return Err(Error::corrupt("price rank exceeds active grid"));
                }
                let mut b = i >> 3;
                while b < self.num_blocks {
                    let cnt = usize::from(self.blocks[b]);
                    if n < cnt {
                        let mut w = b << 3;
                        let end = (w + 8).min(limit);
                        while w < end {
                            let word = self.words[w];
                            let one = word.count_ones() as usize;
                            if n < one {
                                return Ok((w << 6) + select_in_word(word, n));
                            }
                            n -= one;
                            w += 1;
                        }
                        return Err(Error::corrupt("price rank exceeds active grid"));
                    }
                    n -= cnt;
                    b += 1;
                }
                Err(Error::corrupt("price rank exceeds active grid"))
            }
            GridMode::Fenwick => {
                let next_block = (((start >> 6) + 2) >> 2) + 1;
                let scan_end = (next_block << 2).min(limit);
                while i < scan_end {
                    let word = self.words[i];
                    let one = word.count_ones() as usize;
                    if n < one {
                        return Ok((i << 6) + select_in_word(word, n));
                    }
                    n -= one;
                    i += 1;
                }
                if i >= limit {
                    return Err(Error::corrupt("price rank exceeds active grid"));
                }
                // Fenwick binary lifting over 4-word blocks (O(log(span/256))).
                let target = self.bit_sum(next_block) + n;
                let mut pos = 0usize;
                let mut rem = target;
                let mut step = self.bit_top;
                let bit_len = self.bit.len();
                while step > 0 {
                    let next = pos + step;
                    if next < bit_len {
                        let v = self.bit[next] as usize;
                        if v <= rem {
                            rem -= v;
                            pos = next;
                        }
                    }
                    step >>= 1;
                }
                if pos >= self.num_blocks {
                    return Err(Error::corrupt("price rank exceeds active grid"));
                }
                let mut w = pos << 2;
                let end = (w + 4).min(limit);
                while w < end {
                    let word = self.words[w];
                    let one = word.count_ones() as usize;
                    if rem < one {
                        return Ok((w << 6) + select_in_word(word, rem));
                    }
                    rem -= one;
                    w += 1;
                }
                Err(Error::corrupt("price rank exceeds active grid"))
            }
        }
    }

    #[inline]
    fn select_inactive(&self, start: usize, mut rank: usize) -> Result<usize> {
        if start >= self.extent {
            return Err(Error::corrupt("inactive rank exceeds grid extent"));
        }
        let mut word_idx = start >> 6;
        let limit = self.num_words;
        let inv0 = (!self.words[word_idx]) & (u64::MAX << (start & 63));
        if rank == 0 && inv0 != 0 {
            let idx = (word_idx << 6) + inv0.trailing_zeros() as usize;
            return if idx < self.extent {
                Ok(idx)
            } else {
                Err(Error::corrupt("inactive rank exceeds grid extent"))
            };
        }
        let z0 = inv0.count_ones() as usize;
        if rank < z0 {
            let idx = (word_idx << 6) + select_in_word(inv0, rank);
            return if idx < self.extent {
                Ok(idx)
            } else {
                Err(Error::corrupt("inactive rank exceeds grid extent"))
            };
        }
        rank -= z0;
        word_idx += 1;

        match self.mode {
            GridMode::Flat => {
                while word_idx < limit {
                    let inv = !self.words[word_idx];
                    let zeros = inv.count_ones() as usize;
                    if rank < zeros {
                        let idx = (word_idx << 6) + select_in_word(inv, rank);
                        return if idx < self.extent {
                            Ok(idx)
                        } else {
                            Err(Error::corrupt("inactive rank exceeds grid extent"))
                        };
                    }
                    rank -= zeros;
                    word_idx += 1;
                }
                Err(Error::corrupt("inactive rank exceeds grid extent"))
            }
            GridMode::Blocked => {
                let full_blocks = self.extent >> 9;
                let first_block_end = ((word_idx + 7) & !7).min(limit);
                while word_idx < first_block_end {
                    let inv = !self.words[word_idx];
                    let zeros = inv.count_ones() as usize;
                    if rank < zeros {
                        let idx = (word_idx << 6) + select_in_word(inv, rank);
                        return if idx < self.extent {
                            Ok(idx)
                        } else {
                            Err(Error::corrupt("inactive rank exceeds grid extent"))
                        };
                    }
                    rank -= zeros;
                    word_idx += 1;
                }
                let mut block = word_idx >> 3;
                while block < full_blocks {
                    let zeros = 512 - usize::from(self.blocks[block]);
                    if rank < zeros {
                        let mut cur = block << 3;
                        let end = cur + 8;
                        while cur < end {
                            let inv = !self.words[cur];
                            let wz = inv.count_ones() as usize;
                            if rank < wz {
                                return Ok((cur << 6) + select_in_word(inv, rank));
                            }
                            rank -= wz;
                            cur += 1;
                        }
                        return Err(Error::corrupt("inactive rank exceeds grid extent"));
                    }
                    rank -= zeros;
                    block += 1;
                }
                let mut cur = (block << 3).max(word_idx);
                while cur < limit {
                    let inv = !self.words[cur];
                    let wz = inv.count_ones() as usize;
                    if rank < wz {
                        let idx = (cur << 6) + select_in_word(inv, rank);
                        return if idx < self.extent {
                            Ok(idx)
                        } else {
                            Err(Error::corrupt("inactive rank exceeds grid extent"))
                        };
                    }
                    rank -= wz;
                    cur += 1;
                }
                Err(Error::corrupt("inactive rank exceeds grid extent"))
            }
            GridMode::Fenwick => {
                let next_block = word_idx.div_ceil(4);
                let scan_end = (next_block << 2).min(limit);
                while word_idx < scan_end {
                    let inv = !self.words[word_idx];
                    let zeros = inv.count_ones() as usize;
                    if rank < zeros {
                        let idx = (word_idx << 6) + select_in_word(inv, rank);
                        return if idx < self.extent {
                            Ok(idx)
                        } else {
                            Err(Error::corrupt("inactive rank exceeds grid extent"))
                        };
                    }
                    rank -= zeros;
                    word_idx += 1;
                }
                if word_idx >= limit {
                    return Err(Error::corrupt("inactive rank exceeds grid extent"));
                }
                let full_blocks = self.extent >> 8;
                let (mut cur, mut rem) = if next_block < full_blocks {
                    let target = (next_block << 8) - self.bit_sum(next_block) + rank;
                    let mut pos = 0usize;
                    let mut rem = target;
                    let mut step = self.bit_top;
                    while step > 0 {
                        let next = pos + step;
                        if next <= full_blocks {
                            let zeros = (step << 8) - self.bit[next] as usize;
                            if zeros <= rem {
                                rem -= zeros;
                                pos = next;
                            }
                        }
                        step >>= 1;
                    }
                    (pos << 2, rem)
                } else {
                    (word_idx, rank)
                };
                while cur < limit {
                    let inv = !self.words[cur];
                    let wz = inv.count_ones() as usize;
                    if rem < wz {
                        let idx = (cur << 6) + select_in_word(inv, rem);
                        return if idx < self.extent {
                            Ok(idx)
                        } else {
                            Err(Error::corrupt("inactive rank exceeds grid extent"))
                        };
                    }
                    rem -= wz;
                    cur += 1;
                }
                Err(Error::corrupt("inactive rank exceeds grid extent"))
            }
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Level {
    last: u64,
    older: u64,
    // Both readers and the v2 trainer retain previous distinct amounts.
    // Fast writes v1 and stores the reverse deltas directly for its linear search.
    recent: [u64; 12],
    previous: u32,
    head: u8,
    len: u8,
}

impl Level {
    /// One scan finds both a reverse move and a return to a previous quantity.
    /// A zero terminates a level's history; removal is always a separate tag.
    #[inline]
    fn matches(&self, q: u64) -> (u8, u8) {
        let wanted = q.wrapping_sub(self.last);
        // Build independent masks so the compiler can run comparisons in parallel.
        // Slot zero of the absolute history is already covered by the first delta.
        let mut reverse = 0u32;
        let mut prior = 0u32;
        let mut newer = self.last;
        for (i, &v) in self.recent.iter().enumerate() {
            reverse |= u32::from(v.wrapping_sub(newer) == wanted) << i;
            prior |= u32::from(v == q) << i;
            newer = v;
        }
        prior &= !1;
        (
            if reverse == 0 {
                0
            } else {
                reverse.trailing_zeros() as u8 + 1
            },
            if prior == 0 {
                0
            } else {
                prior.trailing_zeros() as u8 + 12
            },
        )
    }

    #[inline]
    fn past(&self, i: usize) -> u64 {
        let index = self.head as usize + i;
        self.recent[if index >= 12 { index - 12 } else { index }]
    }

    #[inline]
    fn restore<const V2: bool>(&self, slot: u64) -> Result<u64> {
        match slot {
            0 => Ok(self.past(0)),
            1..=11 => {
                let i = slot as usize;
                let delta = self.past(i) as i64 - self.past(i - 1) as i64;
                self.last
                    .checked_add_signed(delta)
                    .ok_or_else(|| Error::corrupt("lifetime quantity overflow"))
            }
            12..=22 if V2 => {
                let v = self.past(slot as usize - 11);
                if v == 0 {
                    return Err(Error::corrupt("missing previous quantity"));
                }
                Ok(v)
            }
            _ => Err(Error::corrupt("invalid lifetime slot")),
        }
    }

    #[inline]
    fn observe<const WRITING: bool, const V2: bool>(&mut self, v: u64) {
        if v == 0 {
            self.recent = [0; 12];
        } else if v != self.last {
            if WRITING {
                self.recent.copy_within(..11, 1);
                self.recent[0] = if V2 {
                    self.last
                } else {
                    self.last.wrapping_sub(v)
                };
            } else {
                self.head = if self.head == 0 { 11 } else { self.head - 1 };
                self.recent[usize::from(self.head)] = self.last;
            }
        }
        self.advance::<V2>(v);
    }

    // Optimal reuses recorded matches, so its context must not read recent.
    #[inline]
    fn advance<const V2: bool>(&mut self, v: u64) {
        if V2 {
            self.len = if v == 0 {
                0
            } else {
                (self.len + u8::from(v != self.last)).min(12)
            };
        }
        self.older = self.last;
        self.last = v;
    }

    #[inline]
    fn lifetime_place(&self) -> u32 {
        // Absolute returns and reverse moves share the same history depths.
        // After a repeat, older equals last and tag 1 no longer covers slot 0.
        let skip = u8::from(self.last != self.older);
        match self.len.saturating_sub(skip) {
            0 | 1 => 0,
            2 => 1,
            3..=5 => 2,
            _ => 3,
        }
    }
}

const RING: usize = 4096;
const MASK: usize = (1 << 16) - 1;

#[derive(Default)]
struct Lots {
    ring: Vec<u64>,
    slots: Vec<u32>,
    pos: usize,
}

impl Lots {
    fn reset(&mut self, indexed: bool) {
        if self.ring.is_empty() {
            self.ring.resize(RING, 0);
        }
        if indexed && self.slots.is_empty() {
            self.slots.resize(MASK + 1, 0);
        }
        // Any stale slot entry can only point into `[pos - min(pos, RING), pos)`,
        // where every ring entry was written in the current part; because an
        // unobserved value cannot exist in that prefix, no slot clearing is needed.
        self.pos = 0;
    }

    #[inline]
    fn slot(v: u64) -> usize {
        (v.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as usize
    }

    #[inline]
    fn observe(&mut self, v: u64, indexed: bool) {
        self.ring[self.pos & (RING - 1)] = v;
        if indexed {
            self.slots[Self::slot(v)] = self.pos as u32;
        }
        self.pos += 1;
    }

    #[inline]
    fn age(&self, v: u64) -> Option<u64> {
        let i = self.slots[Self::slot(v)];
        let distance = (self.pos as u32).wrapping_sub(i) as usize;
        let limit = self.pos.min(RING);
        (distance != 0 && distance <= limit && self.ring[i as usize & (RING - 1)] == v)
            .then_some(distance.wrapping_sub(1) as u64)
    }

    #[inline]
    fn get(&self, age: u64) -> Result<u64> {
        if age >= self.pos.min(RING) as u64 {
            return Err(Error::corrupt("lot age exceeds observed history"));
        }
        Ok(self.ring[(self.pos - 1 - age as usize) & (RING - 1)])
    }
}

const DOMAIN: usize = 1 << 20;
const MIN_HITS: u32 = 16;
pub(crate) const MAX_QTY: u64 = 1_000_000_000_000_000_000;

enum DictIndex {
    Empty,
    U16(Vec<u16>),
    U32(Vec<u32>),
}

pub(crate) struct Dictionary {
    pub(crate) symbols: Vec<u32>,
    index: DictIndex,
}

impl Dictionary {
    pub(crate) fn decode(bytes: &[u8], rows: usize) -> Result<Self> {
        let limit = DOMAIN.min(2 * rows / MIN_HITS as usize);
        let symbols = decode_compact_u32(bytes, limit)?;
        if symbols.iter().any(|&v| v == 0 || v as usize >= DOMAIN) {
            return Err(Error::corrupt("invalid lobz vocabulary entry"));
        }
        Ok(Self {
            symbols,
            index: DictIndex::Empty,
        })
    }

    pub(crate) fn accumulate(
        state: &mut State,
        max_seen: &mut usize,
        rows: &[Frame],
        p: &[u32],
        q: &[u64],
        span: usize,
        seed: Option<SeedSlots<'_>>,
    ) {
        if q.is_empty() {
            return;
        }
        if state.dict_bins.is_empty() {
            state.dict_bins.resize(DOMAIN, 0);
        }
        let bins = &mut state.dict_bins;
        let mut pos = 0usize;

        if span <= DENSE_DICT_LAST {
            state.dict_last.clear();
            state.dict_last.resize(2 * span, 0);
            if let Some(seed) = seed {
                for &(slot, qty) in seed.bids {
                    state.dict_last[slot as usize] = qty;
                }
                for &(slot, qty) in seed.asks {
                    state.dict_last[span + slot as usize] = qty;
                }
            }
            for frame in rows {
                for (side, count) in [frame.bids, frame.asks].into_iter().enumerate() {
                    for _ in 0..count {
                        let v = q[pos];
                        let key = span * side + p[pos] as usize;
                        let old = std::mem::replace(&mut state.dict_last[key], v);
                        if old != v {
                            if old != 0 && v != 0 && v < DOMAIN as u64 {
                                let vi = v as usize;
                                bins[vi] += 1;
                                *max_seen = (*max_seen).max(vi);
                            }
                            let delta = old.abs_diff(v);
                            if delta < DOMAIN as u64 {
                                let di = delta as usize;
                                bins[di] += 1;
                                *max_seen = (*max_seen).max(di);
                            }
                        }
                        pos += 1;
                    }
                }
            }
        } else {
            for k in state.touched.drain(..) {
                state.slot[k as usize] = u32::MAX;
            }
            if state.slot.len() < 2 * span {
                state.slot.resize(2 * span, u32::MAX);
            }
            state.dict_last.clear();
            if let Some(seed) = seed {
                for &(slot, qty) in seed.bids {
                    let key = slot as usize;
                    let next_id = state.dict_last.len() as u32;
                    state.slot[key] = next_id;
                    state.touched.push(key as u32);
                    state.dict_last.push(qty);
                }
                for &(slot, qty) in seed.asks {
                    let key = span + slot as usize;
                    let next_id = state.dict_last.len() as u32;
                    state.slot[key] = next_id;
                    state.touched.push(key as u32);
                    state.dict_last.push(qty);
                }
            }
            for frame in rows {
                for (side, count) in [frame.bids, frame.asks].into_iter().enumerate() {
                    for _ in 0..count {
                        let v = q[pos];
                        let key = span * side + p[pos] as usize;
                        let id = match state.slot[key] {
                            u32::MAX => {
                                let next_id = state.dict_last.len() as u32;
                                state.slot[key] = next_id;
                                state.touched.push(key as u32);
                                state.dict_last.push(0);
                                next_id as usize
                            }
                            existing => existing as usize,
                        };
                        let old = std::mem::replace(&mut state.dict_last[id], v);
                        if old != v {
                            if old != 0 && v != 0 && v < DOMAIN as u64 {
                                let vi = v as usize;
                                bins[vi] += 1;
                                *max_seen = (*max_seen).max(vi);
                            }
                            let delta = old.abs_diff(v);
                            if delta < DOMAIN as u64 {
                                let di = delta as usize;
                                bins[di] += 1;
                                *max_seen = (*max_seen).max(di);
                            }
                        }
                        pos += 1;
                    }
                }
            }
            for k in state.touched.drain(..) {
                state.slot[k as usize] = u32::MAX;
            }
        }
    }

    pub(crate) fn finish(state: &mut State, max_seen: usize) -> Self {
        if state.dict_bins.is_empty() || max_seen == 0 {
            return Self {
                symbols: Vec::new(),
                index: DictIndex::Empty,
            };
        }
        let bins = &mut state.dict_bins;
        let mut max_sym = 0usize;
        let mut symbols = Vec::new();
        for (i, &k) in bins[..=max_seen].iter().enumerate() {
            if k >= MIN_HITS {
                symbols.push(i as u32);
                max_sym = i;
            }
        }
        symbols.sort_unstable_by_key(|&i| (u32::MAX - bins[i as usize], i));
        bins[..=max_seen].fill(0);

        // Sort entries ascending within each equal-code-length rank bucket
        // (`32..40, 40..48, ...`) so Pcodec's delta encoding compresses the
        // vocabulary ~57% smaller without changing symbol code lengths.
        let n = symbols.len();
        let mut start = 32usize;
        let mut exp = 5u32;
        while start < n {
            let step = 1usize << (exp - 2);
            for _ in 0..4 {
                if start >= n {
                    break;
                }
                let end = (start + step).min(n);
                symbols[start..end].sort_unstable();
                start = end;
            }
            exp += 1;
        }

        let index = if symbols.is_empty() {
            DictIndex::Empty
        } else if symbols.len() < usize::from(u16::MAX) {
            let mut idx = vec![u16::MAX; max_sym + 1];
            for (rank, &v) in symbols.iter().enumerate() {
                idx[v as usize] = rank as u16;
            }
            DictIndex::U16(idx)
        } else {
            let mut idx = vec![u32::MAX; max_sym + 1];
            for (rank, &v) in symbols.iter().enumerate() {
                idx[v as usize] = rank as u32;
            }
            DictIndex::U32(idx)
        };

        Self { symbols, index }
    }

    pub(crate) fn build(
        state: &mut State,
        rows: &[Frame],
        p: &[u32],
        q: &[u64],
        span: usize,
        seed: Option<SeedSlots<'_>>,
    ) -> Self {
        if 2 * q.len() < MIN_HITS as usize {
            return Self {
                symbols: Vec::new(),
                index: DictIndex::Empty,
            };
        }
        let mut max_seen = 0usize;
        Self::accumulate(state, &mut max_seen, rows, p, q, span, seed);
        Self::finish(state, max_seen)
    }

    #[inline]
    fn rank(&self, v: u64) -> u64 {
        match &self.index {
            DictIndex::Empty => v,
            DictIndex::U16(idx) => {
                if v < idx.len() as u64 {
                    let r = idx[v as usize];
                    if r != u16::MAX {
                        return u64::from(r);
                    }
                }
                self.symbols.len() as u64 + v
            }
            DictIndex::U32(idx) => {
                if v < idx.len() as u64 {
                    let r = idx[v as usize];
                    if r != u32::MAX {
                        return u64::from(r);
                    }
                }
                self.symbols.len() as u64 + v
            }
        }
    }

    #[inline]
    fn value(&self, r: u64) -> u64 {
        if r >= self.symbols.len() as u64 {
            r - self.symbols.len() as u64
        } else {
            u64::from(self.symbols[r as usize])
        }
    }
}

// Quantity commands:
// 0 remove, 1 restore, 2 unchanged, 3 amount, 4 delta,
// 5 recent amount, 6 recent delta, 7 reverse a move or restore a prior amount.
#[inline]
fn choice<const V2: bool>(
    l: &Level,
    dict: &Dictionary,
    recent: &Lots,
    q: u64,
    matches: (u8, u8),
) -> (u64, u64) {
    if q == 0 {
        return (0, 0);
    }
    if q == l.older {
        return (1, 0);
    }
    if q == l.last {
        return (2, 0);
    }
    let mut tag = 3;
    let mut value = dict.rank(q);
    if value >= 15
        && let Some(age) = recent.age(q)
        && age + 1 < (value + 1) >> 3
    {
        tag = 5;
        value = age;
    }
    if l.last != 0 {
        let change = q.abs_diff(l.last);
        let sign = u64::from(q < l.last);
        let delta = 2 * dict.rank(change) + sign;
        if delta < value {
            tag = 4;
            value = delta;
        }
        if value >= 31
            && let Some(age) = recent.age(change)
            && age + 1 < (value + 1) >> 4
        {
            tag = 6;
            value = 2 * age + sign;
        }
        if value > 15 {
            if V2 {
                let (reverse, prior) = matches;
                if reverse > 0 {
                    return (7, u64::from(reverse - 1));
                }
                if prior > 0 {
                    return (7, u64::from(prior - 1));
                }
            } else {
                let delta = q.wrapping_sub(l.last);
                if let Some(i) = l.recent.iter().position(|&x| x == delta) {
                    return (7, i as u64);
                }
            }
        }
    }
    (tag, value)
}

#[derive(Default)]
struct History {
    first: usize,
    gap: u32,
    tag: u32,
}

trait LevelAccess {
    fn get_mut(&mut self, key: usize) -> &mut Level;
}

struct DenseLevels<'a>(&'a mut [Level]);

impl LevelAccess for DenseLevels<'_> {
    #[inline]
    fn get_mut(&mut self, key: usize) -> &mut Level {
        &mut self.0[key]
    }
}

struct SparseLevels<'a> {
    slot: &'a mut [u32],
    touched: &'a mut Vec<u32>,
    pool: &'a mut Vec<Level>,
}

impl LevelAccess for SparseLevels<'_> {
    #[inline]
    fn get_mut(&mut self, key: usize) -> &mut Level {
        let id = match self.slot[key] {
            u32::MAX => {
                let next_id = self.pool.len() as u32;
                self.slot[key] = next_id;
                self.touched.push(key as u32);
                self.pool.push(Level::default());
                next_id as usize
            }
            existing => existing as usize,
        };
        &mut self.pool[id]
    }
}

/// Pre-validated resting L2 book state indexed into ascending price slots `0..span`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeedSlots<'a> {
    pub(crate) bids: &'a [(u32, u64)],
    pub(crate) asks: &'a [(u32, u64)],
}

/// Reusable predictor working state owned by [`crate::Scratch`].
#[derive(Default)]
pub(crate) struct State {
    grids: [Grid; 2],
    history: [History; 2],
    dense: Vec<Level>,
    slot: Vec<u32>,
    touched: Vec<u32>,
    pool: Vec<Level>,
    lots: Lots,
    dict_bins: Vec<u32>,
    dict_last: Vec<u64>,
    snap_books: [Vec<(u32, u64)>; 2],
    snap_deltas: Vec<(u32, u64)>,
    snap_next: Vec<(u32, u64)>,
}

impl State {
    fn reset(&mut self, span: usize, dense: bool, indexed: bool, need_grids: bool) {
        if need_grids {
            for grid in &mut self.grids {
                grid.reset(span);
            }
        }
        self.history = [History::default(), History::default()];
        if dense {
            self.dense.clear();
            self.dense.resize(span * 2, Level::default());
        } else {
            for k in self.touched.drain(..) {
                self.slot[k as usize] = u32::MAX;
            }
            self.pool.clear();
            if self.slot.len() < span * 2 {
                self.slot.resize(span * 2, u32::MAX);
            }
        }
        self.lots.reset(indexed);
        self.snap_books[0].clear();
        self.snap_books[1].clear();
        self.snap_deltas.clear();
        self.snap_next.clear();
    }

    fn seed(&mut self, span: usize, dense: bool, need_grids: bool, seed: SeedSlots<'_>) {
        if need_grids {
            for &(slot, _) in seed.bids {
                debug_assert!((slot as usize) < span);
                self.grids[0].set(span - 1 - slot as usize, true);
            }
            for &(slot, _) in seed.asks {
                debug_assert!((slot as usize) < span);
                self.grids[1].set(slot as usize, true);
            }
        }
        if dense {
            for &(slot, qty) in seed.bids {
                debug_assert!((slot as usize) < span && qty > 0);
                let level = &mut self.dense[slot as usize];
                level.last = qty;
                // A resting seeded level is already live (equivalent to 0 -> qty);
                // setting len = 1 preserves the v2 command-band invariant when it
                // first decreases (len > 1 => older decreasing band) and is
                // ignored by v1.
                level.len = 1;
            }
            for &(slot, qty) in seed.asks {
                debug_assert!((slot as usize) < span && qty > 0);
                let level = &mut self.dense[span + slot as usize];
                level.last = qty;
                level.len = 1;
            }
        } else {
            for &(slot, qty) in seed.bids {
                let key = slot as usize;
                debug_assert!(key < span && qty > 0 && self.slot[key] == u32::MAX);
                let id = self.pool.len() as u32;
                self.slot[key] = id;
                self.touched.push(key as u32);
                self.pool.push(Level {
                    last: qty,
                    len: 1,
                    ..Level::default()
                });
            }
            for &(slot, qty) in seed.asks {
                let key = span + slot as usize;
                debug_assert!((slot as usize) < span && qty > 0 && self.slot[key] == u32::MAX);
                let id = self.pool.len() as u32;
                self.slot[key] = id;
                self.touched.push(key as u32);
                self.pool.push(Level {
                    last: qty,
                    len: 1,
                    ..Level::default()
                });
            }
        }
    }
}

/// Reversible Top-N snapshot-diff delta representation of a periodic snapshot block.
#[allow(clippy::struct_field_names)]
pub(crate) struct SnapshotDiff {
    pub(crate) diff_frames: Vec<Frame>,
    pub(crate) diff_counts: Vec<(u32, u32)>,
    pub(crate) diff_prices: Vec<u32>,
    pub(crate) diff_quantities: Vec<u64>,
}

/// Attempts to transform a periodic top-N snapshot stream into a smaller
/// reversible delta stream with zero-bit tail truncation.
///
/// Returns `None` immediately on delta feeds (first `qty == 0` or unsorted side)
/// or whenever the diff does not reduce row count by at least 20%.
pub(crate) fn try_build_snapshot_diff(
    frames: &[Frame],
    prices: &[u32],
    quantities: &[u64],
    span: usize,
) -> Option<SnapshotDiff> {
    if frames.len() < 2 || prices.len() < 8 {
        return None;
    }
    let span_m1 = (span - 1) as u32;
    let mut book: [Vec<(u32, u64)>; 2] = [Vec::new(), Vec::new()];
    let mut cur: Vec<(u32, u64)> = Vec::new();
    let mut diff_frames = Vec::with_capacity(frames.len());
    let mut diff_counts = Vec::with_capacity(frames.len());
    let mut diff_prices = Vec::with_capacity(prices.len() / 2);
    let mut diff_quantities = Vec::with_capacity(quantities.len() / 2);
    let mut pos = 0usize;

    for frame in frames {
        let mut d_counts = [0u32; 2];
        for (side, count) in [frame.bids as usize, frame.asks as usize]
            .into_iter()
            .enumerate()
        {
            cur.clear();
            let mut prev_slot = 0u32;
            for k in 0..count {
                let p = prices[pos + k];
                let q = quantities[pos + k];
                let slot = if side == 0 { span_m1 - p } else { p };
                if q == 0 || (k > 0 && slot <= prev_slot) {
                    return None;
                }
                prev_slot = slot;
                cur.push((slot, q));
            }
            pos += count;

            if count == 0 {
                book[side].clear();
                continue;
            }
            let prev = &book[side];
            let start_len = diff_prices.len();
            let (mut i, mut j) = (0usize, 0usize);
            while i < prev.len() && j < cur.len() {
                let (ps, pq) = prev[i];
                let (cs, cq) = cur[j];
                match ps.cmp(&cs) {
                    std::cmp::Ordering::Less => {
                        let price_idx = if side == 0 { span_m1 - ps } else { ps };
                        diff_prices.push(price_idx);
                        diff_quantities.push(0);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        let price_idx = if side == 0 { span_m1 - cs } else { cs };
                        diff_prices.push(price_idx);
                        diff_quantities.push(cq);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        if pq != cq {
                            let price_idx = if side == 0 { span_m1 - cs } else { cs };
                            diff_prices.push(price_idx);
                            diff_quantities.push(cq);
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            while j < cur.len() {
                let (cs, cq) = cur[j];
                let price_idx = if side == 0 { span_m1 - cs } else { cs };
                diff_prices.push(price_idx);
                diff_quantities.push(cq);
                j += 1;
            }
            // Any remaining `prev[i..]` entries have `slot > cur.last().slot` and are
            // implicitly dropped when the decoder truncates to `count` levels.
            d_counts[side] = (diff_prices.len() - start_len) as u32;
            std::mem::swap(&mut book[side], &mut cur);
        }
        diff_frames.push(Frame {
            bids: d_counts[0],
            asks: d_counts[1],
            ..*frame
        });
        diff_counts.push((d_counts[0], d_counts[1]));
    }

    if diff_prices.is_empty() || diff_prices.len() * 100 >= prices.len() * 80 {
        return None;
    }
    Some(SnapshotDiff {
        diff_frames,
        diff_counts,
        diff_prices,
        diff_quantities,
    })
}

pub(crate) trait RowSink {
    const TRACK_BBO: bool = false;

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        pos: usize,
        frame: &Frame,
        is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        best_bid_idx: Option<usize>,
        best_ask_idx: Option<usize>,
    ) -> Result<()>;
}

pub(crate) struct NoopSink;

impl RowSink for NoopSink {
    #[inline]
    fn emit(
        &mut self,
        _pos: usize,
        _frame: &Frame,
        _is_bid: bool,
        _price_idx: usize,
        _qty_lots: u64,
        _best_bid_idx: Option<usize>,
        _best_ask_idx: Option<usize>,
    ) -> Result<()> {
        Ok(())
    }
}

pub(crate) struct SliceSink<'a> {
    pub(crate) ps: &'a mut [u32],
    pub(crate) qs: &'a mut [u64],
}

impl RowSink for SliceSink<'_> {
    #[inline]
    fn emit(
        &mut self,
        pos: usize,
        _frame: &Frame,
        _is_bid: bool,
        price_idx: usize,
        qty_lots: u64,
        _best_bid_idx: Option<usize>,
        _best_ask_idx: Option<usize>,
    ) -> Result<()> {
        self.ps[pos] = price_idx as u32;
        self.qs[pos] = qty_lots;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn transfer<C: Stream, S: RowSink>(
    io: &mut C,
    state: &mut State,
    frames: &[Frame],
    rows: usize,
    in_ps: &[u32],
    in_qs: &[u64],
    span: usize,
    dict: &Dictionary,
    seed: Option<SeedSlots<'_>>,
    sink: &mut S,
) -> Result<()> {
    debug_assert!(!C::WRITE || (in_ps.len() == rows && in_qs.len() == rows));
    let dense = use_dense(span, rows);
    state.reset(span, dense, C::WRITE, !C::OPTIMIZE);
    if let Some(seed) = seed {
        state.seed(span, dense, !C::OPTIMIZE, seed);
    }
    if C::TRAIN_ONLY {
        io.prepare_price_plan(rows);
    }
    io.init_quantities(in_qs, dict.symbols.len());
    if dense {
        let mut levels = DenseLevels(&mut state.dense);
        dispatch_transfer::<C, _, S, false>(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            &mut state.snap_books,
            &mut state.snap_deltas,
            &mut state.snap_next,
            frames,
            &[],
            in_ps,
            in_qs,
            span,
            dict,
            sink,
        )
    } else {
        let mut levels = SparseLevels {
            slot: &mut state.slot,
            touched: &mut state.touched,
            pool: &mut state.pool,
        };
        dispatch_transfer::<C, _, S, false>(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            &mut state.snap_books,
            &mut state.snap_deltas,
            &mut state.snap_next,
            frames,
            &[],
            in_ps,
            in_qs,
            span,
            dict,
            sink,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn transfer_snapshot_diff<C: Stream, S: RowSink>(
    io: &mut C,
    state: &mut State,
    orig_frames: &[Frame],
    diff_counts: &[(u32, u32)],
    diff_rows: usize,
    in_ps: &[u32],
    in_qs: &[u64],
    span: usize,
    dict: &Dictionary,
    sink: &mut S,
) -> Result<()> {
    debug_assert_eq!(orig_frames.len(), diff_counts.len());
    debug_assert!(!C::WRITE || (in_ps.len() == diff_rows && in_qs.len() == diff_rows));
    let dense = use_dense(span, diff_rows);
    state.reset(span, dense, C::WRITE, !C::OPTIMIZE);
    if C::TRAIN_ONLY {
        io.prepare_price_plan(diff_rows);
    }
    io.init_quantities(in_qs, dict.symbols.len());
    if dense {
        let mut levels = DenseLevels(&mut state.dense);
        dispatch_transfer::<C, _, S, true>(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            &mut state.snap_books,
            &mut state.snap_deltas,
            &mut state.snap_next,
            orig_frames,
            diff_counts,
            in_ps,
            in_qs,
            span,
            dict,
            sink,
        )
    } else {
        let mut levels = SparseLevels {
            slot: &mut state.slot,
            touched: &mut state.touched,
            pool: &mut state.pool,
        };
        dispatch_transfer::<C, _, S, true>(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            &mut state.snap_books,
            &mut state.snap_deltas,
            &mut state.snap_next,
            orig_frames,
            diff_counts,
            in_ps,
            in_qs,
            span,
            dict,
            sink,
        )
    }
}

/// On `x86`/`x86_64`, dispatches the hot predictor loop through `fearless_simd` so
/// portable builds (`-C target-cpu=x86-64`) execute `count_ones`, `trailing_zeros`,
/// `leading_zeros`, and inner loops with hardware `popcnt`/`bmi1`/`bmi2`/`lzcnt`/`avx2`
/// without leaving `#![forbid(unsafe_code)]`. On targets whose baseline already
/// provides these instructions (such as `aarch64`), invokes `transfer_with` directly.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards disjoint mutable borrows into the hot inner loop"
)]
fn dispatch_transfer<C: Stream, L: LevelAccess, R: RowSink, const SNAP_DIFF: bool>(
    io: &mut C,
    grids: &mut [Grid; 2],
    history: &mut [History; 2],
    levels: &mut L,
    lots: &mut Lots,
    snap_books: &mut [Vec<(u32, u64)>; 2],
    snap_deltas: &mut Vec<(u32, u64)>,
    snap_next: &mut Vec<(u32, u64)>,
    frames: &[Frame],
    diff_counts: &[(u32, u32)],
    in_ps: &[u32],
    in_qs: &[u64],
    span: usize,
    dict: &Dictionary,
    sink: &mut R,
) -> Result<()> {
    // Choose the model once per book, outside the per-row predictor.
    macro_rules! run {
        ($v2:literal) => {
            transfer_with::<C, L, R, SNAP_DIFF, $v2>(
                io,
                grids,
                history,
                levels,
                lots,
                snap_books,
                snap_deltas,
                snap_next,
                frames,
                diff_counts,
                in_ps,
                in_qs,
                span,
                dict,
                sink,
            )
        };
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        dispatch!(SimdLevel::new(), _ => if io.is_v2() { run!(true) } else { run!(false) })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    if io.is_v2() { run!(true) } else { run!(false) }
}

#[cfg_attr(
    any(target_arch = "x86", target_arch = "x86_64"),
    allow(clippy::inline_always),
    inline(always)
)]
#[expect(
    clippy::too_many_arguments,
    reason = "hot inner loop avoids bundling disjoint mutable borrows into a wrapper struct"
)]
fn transfer_with<C: Stream, L: LevelAccess, R: RowSink, const SNAP_DIFF: bool, const V2: bool>(
    io: &mut C,
    grids: &mut [Grid; 2],
    history: &mut [History; 2],
    levels: &mut L,
    lots: &mut Lots,
    snap_books: &mut [Vec<(u32, u64)>; 2],
    snap_deltas: &mut Vec<(u32, u64)>,
    snap_next: &mut Vec<(u32, u64)>,
    frames: &[Frame],
    diff_counts: &[(u32, u32)],
    in_ps: &[u32],
    in_qs: &[u64],
    span: usize,
    dict: &Dictionary,
    sink: &mut R,
) -> Result<()> {
    let mut pos = 0usize;
    let mut out_pos = 0usize;
    for (frame_idx, frame) in frames.iter().enumerate() {
        let (d_bids, d_asks) = if SNAP_DIFF {
            diff_counts[frame_idx]
        } else {
            (frame.bids, frame.asks)
        };
        if SNAP_DIFF && !C::OPTIMIZE && frame.asks == 0 {
            if d_asks != 0 {
                return Err(Error::corrupt(
                    "non-empty snapshot diff delta for empty side",
                ));
            }
            for &(slot, _) in &snap_books[1] {
                grids[1].set(slot as usize, false);
            }
            snap_books[1].clear();
        }
        for (side, (orig_count, count)) in [(frame.bids, d_bids), (frame.asks, d_asks)]
            .into_iter()
            .enumerate()
        {
            if !SNAP_DIFF && count == 0 {
                continue;
            }
            if SNAP_DIFF && !C::OPTIMIZE {
                snap_deltas.clear();
                if orig_count == 0 {
                    if count != 0 {
                        return Err(Error::corrupt(
                            "non-empty snapshot diff delta for empty side",
                        ));
                    }
                    for &(slot, _) in &snap_books[side] {
                        grids[side].set(slot as usize, false);
                    }
                    snap_books[side].clear();
                    continue;
                }
            }
            let hist = &mut history[side];
            let mut last = 0;
            let count_log = if C::TRAIN_ONLY || count == 0 {
                0
            } else {
                count.ilog2()
            };
            for step_idx in 0..count {
                let grid = &mut grids[side];
                let first = step_idx == 0;
                let place = if count == 1 {
                    0
                } else if first {
                    1
                } else if step_idx + 1 == count {
                    2
                } else {
                    3
                };
                let density = if V2 && !C::TRAIN_ONLY && place == 3 {
                    (count - step_idx).ilog2()
                } else {
                    count_log
                };
                let (code, idx, price, depth) = if C::OPTIMIZE {
                    let plan = io.price_plan(pos);
                    let raw_code = u64::from(plan & ((1u32 << 23) - 1));
                    let active = (plan >> 23) & 1;
                    let same_first = (plan >> 24) & 1;
                    let price_depth = (plan >> 25) & 3;
                    let depth = (plan >> 27) & 3;
                    let ctx = Ctx(
                        place + 4 * active,
                        density + 16 * hist.tag,
                        hist.gap + 128 * same_first + 256 * price_depth,
                    );
                    let code = io.price_code(ctx, raw_code)?;
                    (code, 0usize, in_ps[pos] as usize, depth)
                } else {
                    let start = if first {
                        if grid.min == span {
                            hist.first
                        } else {
                            grid.min
                        }
                    } else {
                        last + 1
                    };
                    let slot_in = if !C::WRITE {
                        0
                    } else if side == 0 {
                        span - 1 - in_ps[pos] as usize
                    } else {
                        in_ps[pos] as usize
                    };
                    let active = grid.contains(start);
                    let same_first = first && hist.first == start;
                    let price_depth = grid.depth(if first { hist.first } else { start });
                    let encode_price_code = |grid: &Grid, slot_in: usize| -> u64 {
                        if slot_in > start + 16 && grid.max.abs_diff(slot_in) <= 3 {
                            5 + 4 * zig(slot_in as i64 - grid.max as i64)
                        } else if slot_in >= start && grid.contains(slot_in) {
                            2 * grid.rank(start, slot_in) as u64
                        } else if first && slot_in == hist.first {
                            1
                        } else if slot_in >= start {
                            let k = (slot_in - start) - grid.rank(start, slot_in);
                            3 + 4 * k as u64
                        } else {
                            3 + 2 * zig(slot_in as i64 - start as i64) + 28
                        }
                    };
                    let (code, idx) = if C::TRAIN_ONLY {
                        (encode_price_code(grid, slot_in), slot_in)
                    } else if C::WRITE {
                        let raw_code = encode_price_code(grid, slot_in);
                        let ctx = Ctx(
                            place + 4 * u32::from(active),
                            density + 16 * hist.tag,
                            hist.gap + 128 * u32::from(same_first) + 256 * price_depth,
                        );
                        let code = io.price_code(ctx, raw_code)?;
                        (code, slot_in)
                    } else {
                        let ctx = Ctx(
                            place + 4 * u32::from(active),
                            density + 16 * hist.tag,
                            hist.gap + 128 * u32::from(same_first) + 256 * price_depth,
                        );
                        let code = io.price_code(ctx, 0)?;
                        let idx = if code & 1 == 0 {
                            grid.select(start, (code / 2) as usize)?
                        } else if code == 1 {
                            hist.first
                        } else if code % 4 == 1 && code <= 29 {
                            grid.max
                                .checked_add_signed(inv((code - 5) / 4) as isize)
                                .ok_or_else(|| Error::corrupt("price edge offset out of bounds"))?
                        } else if code % 4 == 3 {
                            grid.select_inactive(start, ((code - 3) / 4) as usize)?
                        } else {
                            let adjusted = code - 28;
                            start
                                .checked_add_signed(inv((adjusted - 3) / 2) as isize)
                                .ok_or_else(|| Error::corrupt("price step offset out of bounds"))?
                        };
                        (code, idx)
                    };
                    if idx >= span {
                        return Err(Error::corrupt("decoded price index exceeds grid span"));
                    }
                    let price = if side == 0 { span - 1 - idx } else { idx };
                    if first {
                        hist.first = idx;
                    }
                    last = idx;
                    let depth = grid.depth(idx);
                    if C::TRAIN_ONLY {
                        debug_assert!(code < (1u64 << 23));
                        io.record_price_plan(
                            pos,
                            (code as u32)
                                | (u32::from(active) << 23)
                                | (u32::from(same_first) << 24)
                                | (price_depth << 25)
                                | (depth << 27),
                        );
                    }
                    (code, idx, price, depth)
                };
                let level = levels.get_mut(side * span + price);
                let width_old = width(level.last);
                let gap = width(code);
                let state = if level.last == 0 {
                    u32::from(level.older != 0)
                } else {
                    // A fresh live level can only follow zero or a repeat. Its
                    // first decrease therefore already belongs to the older band.
                    let band = u32::from(V2 && level.len > 1) + u32::from(level.last < level.older);
                    2 + (width_old / 3).min(6) + 7 * band
                };
                let age = match pos + 1 - level.previous as usize {
                    0..=16 => 0,
                    17..=128 => 1,
                    _ => 2,
                };
                let ctx = Ctx(
                    8 + state,
                    place + 4 * hist.tag,
                    gap + 64 * depth + 256 * age,
                );
                let arg_ctx = |tag: u64| {
                    let p = if V2 && tag == 7 {
                        level.lifetime_place()
                    } else {
                        place
                    };
                    Ctx(
                        24 + tag as u32 * 2 + u32::from(level.last == 0),
                        width_old / 3 + 32 * p,
                        hist.tag + 16 * gap + 1024 * depth,
                    )
                };
                let (tag, value) = if C::OPTIMIZE {
                    let qty_in = in_qs[pos];
                    let cid = index_command(ctx);
                    let (tag, value) = if qty_in == 0 {
                        (0, 0)
                    } else if qty_in == level.older {
                        (1, 0)
                    } else if qty_in == level.last {
                        (2, 0)
                    } else {
                        let cmd = io.cmd_costs_at(cid);
                        let a3 = arg_context_base(
                            u32::from(level.last == 0),
                            width_old,
                            place,
                            gap,
                            depth,
                        );
                        let arg_id = |tag: u64| {
                            let base = if V2 && tag == 7 {
                                arg_context_base(0, width_old, level.lifetime_place(), gap, depth)
                            } else {
                                a3
                            };
                            base + (tag as usize - 3) * ARG_TAG_STRIDE
                        };
                        let v3 = dict.rank(qty_in);
                        let mut best = (u32::from(cmd[3]) + io.price_at(a3, 0, v3), 3u64, v3);
                        let c5 = u32::from(cmd[5]);
                        let a5 = a3 + 2 * ARG_TAG_STRIDE;
                        if c5 + io.min_arg_cost_at(a5) < best.0
                            && let Some(lot_age) = lots.age(qty_in)
                        {
                            let cost = c5 + io.price_at(a5, 0, lot_age);
                            if cost < best.0 {
                                best = (cost, 5, lot_age);
                            }
                        }
                        if level.last > 0 {
                            let change = level.last.abs_diff(qty_in);
                            let sign = u64::from(qty_in < level.last);
                            let c4 = u32::from(cmd[4]);
                            let a4 = a3 + ARG_TAG_STRIDE;
                            if c4 + io.min_arg_cost_at(a4) < best.0 {
                                let v4 = 2 * dict.rank(change) + sign;
                                let cost = c4 + io.price_at(a4, 1, v4);
                                if cost < best.0 {
                                    best = (cost, 4, v4);
                                }
                            }
                            let c6 = u32::from(cmd[6]);
                            let a6 = a3 + 3 * ARG_TAG_STRIDE;
                            if c6 + io.min_arg_cost_at(a6) < best.0
                                && let Some(lot_age) = lots.age(change)
                            {
                                let v6 = 2 * lot_age + sign;
                                let cost = c6 + io.price_at(a6, 1, v6);
                                if cost < best.0 {
                                    best = (cost, 6, v6);
                                }
                            }
                            let (reverse, prior) = io.matches_at(pos);
                            if reverse | prior != 0 {
                                let c7 = u32::from(cmd[7]);
                                let a7 = arg_id(7);
                                for slot in [reverse, prior] {
                                    if slot != 0 {
                                        let value = u64::from(slot - 1);
                                        let cost = c7 + io.price_at(a7, 0, value);
                                        if cost < best.0 {
                                            best = (cost, 7, value);
                                        }
                                    }
                                }
                            }
                        }
                        io.command_at(cid, best.1)?;
                        let aid = arg_id(best.1);
                        let b = u32::from(best.1 == 4 || best.1 == 6);
                        io.argument_at(aid, b, best.2)?;
                        (best.1, best.2)
                    };
                    if tag < 3 {
                        io.command_at(cid, tag)?;
                    }
                    (tag, value)
                } else {
                    let (tag, value) = if C::WRITE {
                        let q = in_qs[pos];
                        let matches = if C::TRAIN_ONLY {
                            let slots = if level.last > 0
                                && q != 0
                                && q != level.older
                                && q != level.last
                            {
                                level.matches(q)
                            } else {
                                (0, 0)
                            };
                            io.record_matches(pos, slots);
                            slots
                        } else {
                            (0, 0)
                        };
                        choice::<V2>(level, dict, lots, q, matches)
                    } else {
                        (0, 0)
                    };
                    let tag = io.command(ctx, tag)?;
                    let value = if tag >= 3 {
                        let ctx = arg_ctx(tag);
                        io.argument(ctx, value)?
                    } else {
                        0
                    };
                    (tag, value)
                };
                let qty_out = if C::WRITE {
                    in_qs[pos]
                } else {
                    match tag {
                        0 => 0,
                        1 => level.older,
                        2 => level.last,
                        3 => dict.value(value),
                        4 | 6 => {
                            let magnitude = if tag == 4 {
                                dict.value(value / 2)
                            } else {
                                lots.get(value / 2)?
                            };
                            if value & 1 == 1 {
                                level.last.checked_sub(magnitude)
                            } else {
                                level.last.checked_add(magnitude)
                            }
                            .ok_or_else(|| Error::corrupt("quantity delta overflow"))?
                        }
                        5 => lots.get(value)?,
                        7 => level.restore::<V2>(value)?,
                        _ => return Err(Error::corrupt("invalid quantity command tag")),
                    }
                };
                if qty_out >= MAX_QTY {
                    return Err(Error::corrupt("decoded quantity exceeds limit"));
                }
                let change = level.last.abs_diff(qty_out);
                if change != 0 {
                    if level.last != 0 && qty_out != 0 {
                        lots.observe(qty_out, C::WRITE);
                    }
                    lots.observe(change, C::WRITE);
                }
                if !C::OPTIMIZE {
                    if qty_out == 0 {
                        if change != 0 || SNAP_DIFF {
                            grid.set(idx, false);
                        }
                    } else if level.last == 0 || (SNAP_DIFF && !grid.contains(idx)) {
                        grid.set(idx, true);
                    }
                }
                if C::OPTIMIZE {
                    level.advance::<V2>(qty_out);
                } else if C::WRITE {
                    level.observe::<true, V2>(qty_out);
                } else {
                    level.observe::<false, V2>(qty_out);
                }
                level.previous = (pos + 1) as u32;
                hist.gap = gap;
                hist.tag = tag as u32;
                if SNAP_DIFF {
                    if !C::OPTIMIZE {
                        if !C::WRITE
                            && snap_deltas
                                .last()
                                .is_some_and(|&(prev_slot, _)| idx as u32 <= prev_slot)
                        {
                            return Err(Error::corrupt(
                                "snapshot diff delta slots must be strictly increasing",
                            ));
                        }
                        snap_deltas.push((idx as u32, qty_out));
                    }
                } else if !C::WRITE {
                    let (best_bid_idx, best_ask_idx) = if R::TRACK_BBO {
                        let bid = (grids[0].min < span).then(|| span - 1 - grids[0].min);
                        let ask = (grids[1].min < span).then_some(grids[1].min);
                        (bid, ask)
                    } else {
                        (None, None)
                    };
                    sink.emit(
                        pos,
                        frame,
                        side == 0,
                        price,
                        qty_out,
                        best_bid_idx,
                        best_ask_idx,
                    )?;
                }
                pos += 1;
            }
            if SNAP_DIFF && !C::OPTIMIZE {
                let target_len = orig_count as usize;
                if snap_deltas.is_empty() {
                    if snap_books[side].len() < target_len {
                        return Err(Error::corrupt(
                            "snapshot diff book has fewer levels than frame side count",
                        ));
                    }
                    for &(dropped_slot, _) in &snap_books[side][target_len..] {
                        grids[side].set(dropped_slot as usize, false);
                    }
                    snap_books[side].truncate(target_len);
                } else {
                    snap_next.clear();
                    let prev = &snap_books[side];
                    let (mut ip, mut id) = (0usize, 0usize);
                    while ip < prev.len() && id < snap_deltas.len() {
                        let (ps, pq) = prev[ip];
                        let (ds, dq) = snap_deltas[id];
                        match ps.cmp(&ds) {
                            std::cmp::Ordering::Less => {
                                snap_next.push((ps, pq));
                                ip += 1;
                            }
                            std::cmp::Ordering::Greater => {
                                if dq == 0 {
                                    return Err(Error::corrupt(
                                        "snapshot diff removes an inactive price level",
                                    ));
                                }
                                snap_next.push((ds, dq));
                                id += 1;
                            }
                            std::cmp::Ordering::Equal => {
                                if dq > 0 {
                                    snap_next.push((ds, dq));
                                }
                                ip += 1;
                                id += 1;
                            }
                        }
                    }
                    snap_next.extend_from_slice(&prev[ip..]);
                    for &(ds, dq) in &snap_deltas[id..] {
                        if dq == 0 {
                            return Err(Error::corrupt(
                                "snapshot diff removes an inactive price level",
                            ));
                        }
                        snap_next.push((ds, dq));
                    }
                    if snap_next.len() < target_len {
                        return Err(Error::corrupt(
                            "snapshot diff book has fewer levels than frame side count",
                        ));
                    }
                    for &(dropped_slot, _) in &snap_next[target_len..] {
                        grids[side].set(dropped_slot as usize, false);
                    }
                    snap_next.truncate(target_len);
                    std::mem::swap(&mut snap_books[side], snap_next);
                }
                if !C::WRITE {
                    let (best_bid_idx, best_ask_idx) = if R::TRACK_BBO {
                        let bid = (grids[0].min < span).then(|| span - 1 - grids[0].min);
                        let ask = (grids[1].min < span).then_some(grids[1].min);
                        (bid, ask)
                    } else {
                        (None, None)
                    };
                    for &(slot, qty) in &snap_books[side] {
                        let p = if side == 0 {
                            span - 1 - slot as usize
                        } else {
                            slot as usize
                        };
                        sink.emit(
                            out_pos,
                            frame,
                            side == 0,
                            p,
                            qty,
                            best_bid_idx,
                            best_ask_idx,
                        )?;
                        out_pos += 1;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::MAX_PRICE_SPAN;

    #[test]
    fn v1_uses_only_reverse_moves_and_rejects_v2_slots() -> Result<()> {
        let mut writer = Level::default();
        let mut reader = Level::default();
        let mut lots = Lots::default();
        lots.reset(true);
        let dict = Dictionary {
            symbols: Vec::new(),
            index: DictIndex::Empty,
        };
        for q in [100, 137, 125, 125] {
            writer.observe::<true, false>(q);
            reader.observe::<false, false>(q);
        }
        for (q, slot) in [(137, 0), (88, 1), (25, 2)] {
            assert_eq!(choice::<false>(&writer, &dict, &lots, q, (0, 0)), (7, slot));
            assert_eq!(reader.restore::<false>(slot)?, q);
        }
        // The return to 100 is a signed delta in v1, an absolute return in v2.
        assert_eq!(choice::<false>(&writer, &dict, &lots, 100, (0, 0)), (4, 51));
        assert!(reader.restore::<false>(12).is_err());
        assert!(reader.restore::<false>(22).is_err());
        Ok(())
    }

    #[test]
    fn lifetime_context_counts_changes_and_skips_only_a_redundant_first_slot() {
        let mut writer = Level::default();
        let mut reader = Level::default();
        let mut optimal = Level::default();
        for (q, len, place) in [
            (100, 1, 0),
            (100, 1, 0),
            (137, 2, 0),
            (137, 2, 1),
            (125, 3, 1),
            (125, 3, 2),
            (110, 4, 2),
            (113, 5, 2),
            (140, 6, 2),
            (160, 7, 3),
            (0, 0, 0),
            (0, 0, 0),
            (160, 1, 0),
        ] {
            writer.observe::<true, true>(q);
            reader.observe::<false, true>(q);
            optimal.advance::<true>(q);
            for level in [&writer, &reader, &optimal] {
                assert_eq!((level.len, level.lifetime_place()), (len, place));
            }
        }
    }

    #[test]
    fn lifetime_and_absolute_returns_survive_repeats_wrap_and_reset() -> Result<()> {
        let mut writer = Level::default();
        let mut reader = Level::default();
        for q in [100, 137, 125, 125] {
            writer.observe::<true, true>(q);
            reader.observe::<false, true>(q);
        }
        assert_eq!(writer.matches(100).1, 13);
        assert_eq!(reader.restore::<true>(12)?, 100);
        assert_eq!(reader.restore::<true>(0)?, 137);
        assert_eq!(reader.restore::<true>(1)?, 88);
        // A reversal can undo the very first move from zero.
        assert_eq!(writer.matches(25).0, 3);
        assert_eq!(reader.restore::<true>(2)?, 25);
        for q in 200..240 {
            writer.observe::<true, true>(q);
            reader.observe::<false, true>(q);
        }
        assert_eq!(writer.len, 12);
        assert_eq!(reader.len, 12);
        assert_eq!(writer.matches(227).1, 23);
        assert_eq!(reader.restore::<true>(22)?, 227);
        assert_eq!(writer.matches(226).1, 0);
        reader.observe::<false, true>(0);
        reader.observe::<false, true>(251);
        assert!(reader.restore::<true>(12).is_err());
        assert!(reader.restore::<true>(23).is_err());
        Ok(())
    }

    #[test]
    fn reused_state_cannot_reference_previous_lots() {
        let mut state = State::default();
        state.reset(1, true, true, true);
        state.lots.observe(42, true);
        assert_eq!(state.lots.get(0).ok(), Some(42));
        assert_eq!(state.lots.age(42), Some(0));

        state.reset(1, true, true, true);
        assert!(state.lots.get(0).is_err());
        assert!(state.lots.age(42).is_none());

        state.lots.observe(7, true);
        assert_eq!(state.lots.get(0).ok(), Some(7));
        assert!(state.lots.age(42).is_none());
    }

    #[test]
    fn broadword_select_in_word_is_exact() {
        for n in 0..64 {
            assert_eq!(select_in_word(u64::MAX, n), n);
        }
        let mut x = 0x1234_5678_9abc_def1_u64;
        for _ in 0..2000 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let mut rank = 0usize;
            for bit in 0..64 {
                if (x >> bit) & 1 != 0 {
                    assert_eq!(select_in_word(x, rank), bit);
                    rank += 1;
                }
            }
        }
    }

    #[test]
    fn wide_grid_rank_select_min_max_and_word_select_edges() -> Result<()> {
        let mut grid = Grid::default();
        grid.reset(MAX_PRICE_SPAN);
        let points = [
            0usize,
            1,
            63,
            64,
            255,
            256,
            511,
            512,
            4095,
            4096,
            65_535,
            65_536,
            500_000,
            MAX_PRICE_SPAN - 2,
            MAX_PRICE_SPAN - 1,
        ];
        for &point in &points {
            grid.set(point, true);
        }
        // Idempotent set must not double-count Fenwick blocks.
        grid.set(0, true);
        grid.set(MAX_PRICE_SPAN - 1, true);
        assert_eq!((grid.min, grid.max), (0, MAX_PRICE_SPAN - 1));
        assert!(!grid.contains(MAX_PRICE_SPAN));
        for (i, &point) in points.iter().enumerate() {
            assert_eq!(grid.rank(0, point), i);
            assert_eq!(grid.select(0, i)?, point);
            assert_eq!(grid.rank(point, point), 0);
            assert_eq!(grid.select(point, 0)?, point);
            if i + 2 < points.len() {
                assert_eq!(grid.rank(point, points[i + 2]), 2);
                assert_eq!(grid.select(point, 2)?, points[i + 2]);
            }
        }
        assert!(grid.select(0, points.len()).is_err());
        assert!(grid.select(MAX_PRICE_SPAN, 0).is_err());

        // Delete min across empty superblocks down to the last point, then empty.
        for (i, &point) in points.iter().enumerate() {
            grid.set(point, false);
            grid.set(point, false);
            if i + 1 < points.len() {
                assert_eq!(grid.min, points[i + 1]);
                assert_eq!(grid.max, MAX_PRICE_SPAN - 1);
                assert_eq!(grid.select(grid.min, 0)?, points[i + 1]);
            } else {
                assert_eq!((grid.min, grid.max), (MAX_PRICE_SPAN, 0));
                assert!(grid.select(0, 0).is_err());
            }
        }

        // Delete max downwards across superblocks and verify reset to narrow window.
        for &point in &points {
            grid.set(point, true);
        }
        for i in (0..points.len()).rev() {
            grid.set(points[i], false);
            if i > 0 {
                assert_eq!(grid.max, points[i - 1]);
            } else {
                assert_eq!((grid.min, grid.max), (MAX_PRICE_SPAN, 0));
            }
        }
        grid.reset(64);
        grid.set(63, true);
        assert_eq!((grid.min, grid.max), (63, 63));
        assert_eq!(grid.select(0, 0)?, 63);
        assert!(grid.select(0, 1).is_err());
        Ok(())
    }

    #[test]
    fn grid_all_three_tiers_match_reference_bitset() -> Result<()> {
        let mut grid = Grid::default();
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            rng
        };

        for span in [64usize, 512, 513, 4096, 16_384, 16_385, 40_000] {
            grid.reset(span);
            let mut present = vec![false; span];
            let mut active = Vec::<usize>::new();

            for step in 0..400usize {
                let idx = match step % 16 {
                    0 => 0,
                    1 => span - 1,
                    2 => (span / 2).min(span - 1),
                    _ => (next_u64() as usize) % span,
                };
                let set = (next_u64() & 3) != 0;
                grid.set(idx, set);
                present[idx] = set;

                active.clear();
                for (i, &p) in present.iter().enumerate() {
                    if p {
                        active.push(i);
                    }
                }
                if let (Some(&lo), Some(&hi)) = (active.first(), active.last()) {
                    assert_eq!((grid.min, grid.max), (lo, hi), "span={span} step={step}");
                } else {
                    assert_eq!((grid.min, grid.max), (span, 0), "span={span} step={step}");
                }
                if step % 20 == 0 && !active.is_empty() {
                    for (r, &pt) in active.iter().enumerate() {
                        assert_eq!(grid.rank(0, pt), r, "span={span}");
                        assert_eq!(grid.select(0, r)?, pt, "span={span}");
                    }
                    let start = active[active.len() / 3];
                    let base_rank = active.len() / 3;
                    for (k, &pt) in active[base_rank..].iter().enumerate() {
                        assert_eq!(grid.rank(start, pt), k, "span={span}");
                        assert_eq!(grid.select(start, k)?, pt, "span={span}");
                    }
                    assert!(grid.select(0, active.len()).is_err());

                    // Verify select_inactive bijection across all three tiers, including
                    // non-aligned extents and tail slots past the last full block.
                    let inactive: Vec<usize> = present
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &p)| (!p).then_some(i))
                        .collect();
                    if !inactive.is_empty() {
                        for &sample_k in &[
                            0,
                            1,
                            inactive.len() / 3,
                            inactive.len() * 2 / 3,
                            inactive.len() - 1,
                        ] {
                            let pt = inactive[sample_k];
                            assert_eq!(pt - grid.rank(0, pt), sample_k, "span={span}");
                            assert_eq!(grid.select_inactive(0, sample_k)?, pt, "span={span}");
                        }
                        let start_in = (span / 3).min(span - 1);
                        let tail_in: Vec<usize> = inactive
                            .iter()
                            .copied()
                            .filter(|&i| i >= start_in)
                            .collect();
                        if !tail_in.is_empty() {
                            for &sample_k in &[0, tail_in.len() / 2, tail_in.len() - 1] {
                                let pt = tail_in[sample_k];
                                assert_eq!(
                                    (pt - start_in) - grid.rank(start_in, pt),
                                    sample_k,
                                    "span={span}"
                                );
                                assert_eq!(
                                    grid.select_inactive(start_in, sample_k)?,
                                    pt,
                                    "span={span}"
                                );
                            }
                        }
                        assert!(grid.select_inactive(0, inactive.len()).is_err());
                    }
                }
            }

            // Drain from both ends to exercise min/max scans across empty blocks.
            let mut rem: Vec<usize> = present
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| p.then_some(i))
                .collect();
            let mut from_front = true;
            while !rem.is_empty() {
                let idx = if from_front {
                    rem.remove(0)
                } else {
                    rem.pop().unwrap()
                };
                from_front = !from_front;
                grid.set(idx, false);
                if let (Some(&lo), Some(&hi)) = (rem.first(), rem.last()) {
                    assert_eq!((grid.min, grid.max), (lo, hi), "drain span={span}");
                } else {
                    assert_eq!((grid.min, grid.max), (span, 0), "drain empty span={span}");
                }
            }
        }
        Ok(())
    }
}

//! Stateful L2 order-book predictor for price indices and integer quantities.
//!
//! Ordered prices are encoded as active-level ranks on the current side of the
//! book or signed offsets from the best price, outer edge, or preceding update.
//! Each price level remembers its last two quantities, 12 recent signed
//! quantity deltas (order lifetimes), and shares a 4,096-entry recent-lot ring
//! plus a frequency-ordered group vocabulary.

use crate::{
    codec::{Frame, table},
    error::{Error, Result},
    model::{Ctx, Stream},
};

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
// justify it); lazy 2-tier bitmap summary and compact touched-level pool for
// wide or sparse grids up to MAX_PRICE_SPAN (2^20).
const DENSE_SMALL: usize = 512;
const DENSE_MAX: usize = 16_384;
const DENSE_DICT_LAST: usize = 16_384;

#[inline]
fn use_dense(span: usize, rows: usize) -> bool {
    span <= DENSE_SMALL || (span <= DENSE_MAX && span <= rows)
}

#[inline]
fn select_in_word(mut word: u64, mut n: usize) -> usize {
    if n < 8 {
        while n != 0 {
            word &= word - 1;
            n -= 1;
        }
        return word.trailing_zeros() as usize;
    }
    let mut bit = 0usize;
    let lo32 = (word as u32).count_ones() as usize;
    if n >= lo32 {
        n -= lo32;
        word >>= 32;
        bit += 32;
    }
    let lo16 = (word as u16).count_ones() as usize;
    if n >= lo16 {
        n -= lo16;
        word >>= 16;
        bit += 16;
    }
    let lo8 = (word as u8).count_ones() as usize;
    if n >= lo8 {
        n -= lo8;
        word >>= 8;
        bit += 8;
    }
    while n != 0 {
        word &= word - 1;
        n -= 1;
    }
    bit + word.trailing_zeros() as usize
}

#[derive(Default)]
struct Summary {
    nonempty: Vec<u64>,
    blocks: Vec<u16>,
    super_blocks: Vec<u16>,
}

impl Summary {
    fn clear(&mut self, prev_extent: usize) {
        let prev_w = prev_extent.div_ceil(64);
        self.blocks[..prev_w.div_ceil(8)].fill(0);
        let prev_sb = prev_w.div_ceil(64);
        self.nonempty[..prev_sb].fill(0);
        self.super_blocks[..prev_sb].fill(0);
    }

    fn ensure_len(&mut self, new_extent: usize) {
        let new_w = new_extent.div_ceil(64);
        let new_b = new_w.div_ceil(8);
        let new_sb = new_w.div_ceil(64);
        if self.blocks.len() < new_b {
            self.blocks.resize(new_b, 0);
        }
        if self.nonempty.len() < new_sb {
            self.nonempty.resize(new_sb, 0);
            self.super_blocks.resize(new_sb, 0);
        }
    }

    #[inline]
    fn next_set_word(&self, from_word: usize, extent: usize) -> Option<usize> {
        let mut s = from_word >> 6;
        let max_s = extent.div_ceil(4096);
        if s >= max_s {
            return None;
        }
        let mut mask = self.nonempty[s] & (u64::MAX << (from_word & 63));
        while mask == 0 {
            s += 1;
            if s >= max_s {
                return None;
            }
            mask = self.nonempty[s];
        }
        Some((s << 6) + mask.trailing_zeros() as usize)
    }

    #[inline]
    fn prev_set_word(&self, from_word: usize) -> usize {
        let mut s = from_word >> 6;
        let mut mask = self.nonempty[s] & (u64::MAX >> (63 - (from_word & 63)));
        while mask == 0 {
            s -= 1;
            mask = self.nonempty[s];
        }
        (s << 6) + 63 - mask.leading_zeros() as usize
    }
}

#[derive(Default)]
struct Grid {
    words: Vec<u64>,
    summary: Option<Box<Summary>>,
    min: usize,
    max: usize,
    extent: usize,
    wide: bool,
}

impl Grid {
    fn reset(&mut self, n: usize, wide: bool) {
        if self.wide
            && let Some(s) = &mut self.summary
        {
            s.clear(self.extent);
        }
        if wide {
            let s = self.summary.get_or_insert_default();
            s.ensure_len(n);
        }
        self.words.clear();
        // Keep one trailing sentinel zero word so `contains(span)` stays in bounds
        // when `last == span - 1` produces `start == span`.
        self.words.resize(n.div_ceil(64) + 1, 0);
        self.min = n;
        self.max = 0;
        self.extent = n;
        self.wide = wide;
    }

    #[inline]
    fn set(&mut self, i: usize, present: bool) {
        let wi = i >> 6;
        let word = &mut self.words[wi];
        let b = 1u64 << (i & 63);
        let wide = self.wide;
        if present {
            let old = *word;
            let next = old | b;
            if wide {
                if next == old {
                    return;
                }
                *word = next;
                if let Some(s) = &mut self.summary {
                    if old == 0 {
                        s.nonempty[wi >> 6] |= 1u64 << (wi & 63);
                    }
                    s.blocks[wi >> 3] += 1;
                    s.super_blocks[wi >> 6] += 1;
                }
            } else {
                *word = next;
            }
            self.min = self.min.min(i);
            self.max = self.max.max(i);
        } else {
            let old = *word;
            let next = old & !b;
            if wide {
                if next == old {
                    return;
                }
                *word = next;
                if let Some(s) = &mut self.summary {
                    if next == 0 {
                        s.nonempty[wi >> 6] &= !(1u64 << (wi & 63));
                    }
                    s.blocks[wi >> 3] -= 1;
                    s.super_blocks[wi >> 6] -= 1;
                    if self.min == i {
                        self.min = s.next_set_word(wi, self.extent).map_or(self.extent, |k| {
                            k * 64 + self.words[k].trailing_zeros() as usize
                        });
                    }
                    if self.max == i {
                        if self.min == self.extent {
                            self.max = 0;
                        } else {
                            let k = s.prev_set_word(wi);
                            self.max = 64 * k + 63 - self.words[k].leading_zeros() as usize;
                        }
                    }
                    return;
                }
            }
            *word = next;
            if self.min == i {
                let mut k = wi;
                while k * 64 < self.extent && self.words[k] == 0 {
                    k += 1;
                }
                self.min = (k * 64 + self.words[k].trailing_zeros() as usize).min(self.extent);
            }
            if self.max == i {
                if self.min == self.extent {
                    self.max = 0;
                } else {
                    let mut k = wi;
                    while k > 0 && self.words[k] == 0 {
                        k -= 1;
                    }
                    self.max = 64 * k + 63 - self.words[k].leading_zeros() as usize;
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
        if target - i < 16 || !self.wide {
            while i < target {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
        } else if let Some(s) = &self.summary {
            let first_block_end = (i + 7) & !7;
            while i < first_block_end {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
            let mut b = i >> 3;
            let target_b = target >> 3;
            if target_b - b >= 8 {
                let first_sb_end = (b + 7) & !7;
                while b < first_sb_end {
                    n += usize::from(s.blocks[b]);
                    b += 1;
                }
                let mut sb = b >> 3;
                let target_sb = target_b >> 3;
                while sb < target_sb {
                    n += usize::from(s.super_blocks[sb]);
                    sb += 1;
                }
                b = sb << 3;
            }
            while b < target_b {
                n += usize::from(s.blocks[b]);
                b += 1;
            }
            i = b << 3;
            while i < target {
                n += self.words[i].count_ones() as usize;
                i += 1;
            }
        }
        n + (self.words[target] & ((1u64 << (x & 63)) - 1)).count_ones() as usize
    }

    #[inline]
    fn select_in_block(&self, b: usize, mut n: usize) -> Result<usize> {
        let mut i = b << 3;
        let end = (i + 8).min(self.extent.div_ceil(64));
        while i < end {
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

    #[inline]
    fn select(&self, start: usize, mut n: usize) -> Result<usize> {
        let mut i = start >> 6;
        let limit = self.extent.div_ceil(64);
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
        if !self.wide {
            while i < limit {
                let word = self.words[i];
                let one = word.count_ones() as usize;
                if n < one {
                    return Ok((i << 6) + select_in_word(word, n));
                }
                n -= one;
                i += 1;
            }
            return Err(Error::corrupt("price rank exceeds active grid"));
        }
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
        let Some(s) = &self.summary else {
            return Err(Error::corrupt("price rank exceeds active grid"));
        };
        let mut b = i >> 3;
        let block_limit = limit.div_ceil(8);
        let first_sb_end = ((b + 7) & !7).min(block_limit);
        while b < first_sb_end {
            let cnt = usize::from(s.blocks[b]);
            if n < cnt {
                return self.select_in_block(b, n);
            }
            n -= cnt;
            b += 1;
        }
        if b >= block_limit {
            return Err(Error::corrupt("price rank exceeds active grid"));
        }
        let mut sb = b >> 3;
        let sb_limit = block_limit.div_ceil(8);
        while sb < sb_limit {
            let cnt = usize::from(s.super_blocks[sb]);
            if n < cnt {
                let mut block = sb << 3;
                let end_b = (block + 8).min(block_limit);
                while block < end_b {
                    let bcnt = usize::from(s.blocks[block]);
                    if n < bcnt {
                        return self.select_in_block(block, n);
                    }
                    n -= bcnt;
                    block += 1;
                }
                return Err(Error::corrupt("price rank exceeds active grid"));
            }
            n -= cnt;
            sb += 1;
        }
        Err(Error::corrupt("price rank exceeds active grid"))
    }
}

#[derive(Default, Clone, Copy)]
struct Level {
    last: u64,
    older: u64,
    recent: [i64; 12],
    previous: usize,
}

impl Level {
    #[inline]
    fn observe(&mut self, v: u64) {
        if v == 0 {
            self.recent = [0; 12];
        } else if v != self.last {
            self.recent.rotate_right(1);
            self.recent[0] = self.last as i64 - v as i64;
        }
        self.older = self.last;
        self.last = v;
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
pub(crate) const MAX_QTY: u64 = 100_000_000_000_000_000;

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
        let symbols = table::<u32>(bytes, limit)?;
        if symbols.iter().any(|&v| v == 0 || v as usize >= DOMAIN) {
            return Err(Error::corrupt("invalid lobz vocabulary entry"));
        }
        Ok(Self {
            symbols,
            index: DictIndex::Empty,
        })
    }

    pub(crate) fn build(
        state: &mut State,
        rows: &[Frame],
        p: &[u32],
        q: &[u64],
        span: usize,
    ) -> Self {
        if 2 * q.len() < MIN_HITS as usize {
            return Self {
                symbols: Vec::new(),
                index: DictIndex::Empty,
            };
        }
        if state.dict_bins.is_empty() {
            state.dict_bins.resize(DOMAIN, 0);
        }
        let bins = &mut state.dict_bins;
        let mut max_seen = 0usize;
        let mut pos = 0usize;
        if span <= DENSE_DICT_LAST {
            state.dict_last.clear();
            state.dict_last.resize(2 * span, 0);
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
                                max_seen = max_seen.max(vi);
                            }
                            let delta = old.abs_diff(v);
                            if delta < DOMAIN as u64 {
                                let di = delta as usize;
                                bins[di] += 1;
                                max_seen = max_seen.max(di);
                            }
                        }
                        pos += 1;
                    }
                }
            }
        } else {
            // Clear any leftover sparse level slots from an earlier transfer.
            for k in state.touched.drain(..) {
                state.slot[k as usize] = u32::MAX;
            }
            if state.slot.len() < 2 * span {
                state.slot.resize(2 * span, u32::MAX);
            }
            state.dict_last.clear();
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
                                max_seen = max_seen.max(vi);
                            }
                            let delta = old.abs_diff(v);
                            if delta < DOMAIN as u64 {
                                let di = delta as usize;
                                bins[di] += 1;
                                max_seen = max_seen.max(di);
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
// 5 recent amount, 6 recent delta, 7 close an opposite move.
#[inline]
fn choice(l: &Level, dict: &Dictionary, recent: &Lots, q: u64) -> (u64, u64) {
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
            let d = q as i64 - l.last as i64;
            if let Some(i) = l.recent.iter().position(|&x| x == d) {
                tag = 7;
                value = i as u64;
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
}

impl State {
    fn reset(&mut self, span: usize, dense: bool, indexed: bool) {
        for grid in &mut self.grids {
            grid.reset(span, !dense);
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
    }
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
    sink: &mut S,
) -> Result<()> {
    debug_assert!(!C::WRITE || (in_ps.len() == rows && in_qs.len() == rows));
    let dense = use_dense(span, rows);
    state.reset(span, dense, C::WRITE);
    if dense {
        let mut levels = DenseLevels(&mut state.dense);
        transfer_with(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            frames,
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
        transfer_with(
            io,
            &mut state.grids,
            &mut state.history,
            &mut levels,
            &mut state.lots,
            frames,
            in_ps,
            in_qs,
            span,
            dict,
            sink,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot inner loop avoids bundling disjoint mutable borrows into a wrapper struct"
)]
fn transfer_with<C: Stream, L: LevelAccess, S: RowSink>(
    io: &mut C,
    grids: &mut [Grid; 2],
    history: &mut [History; 2],
    levels: &mut L,
    lots: &mut Lots,
    frames: &[Frame],
    in_ps: &[u32],
    in_qs: &[u64],
    span: usize,
    dict: &Dictionary,
    sink: &mut S,
) -> Result<()> {
    let mut pos = 0usize;
    for frame in frames {
        for (side, count) in [frame.bids, frame.asks].into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let hist = &mut history[side];
            let mut last = 0;
            let density = if C::TRAIN_ONLY { 0 } else { count.ilog2() };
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
                let (code, idx) = if C::TRAIN_ONLY {
                    let code = if slot_in > start + 16 && grid.max.abs_diff(slot_in) <= 3 {
                        5 + 4 * zig(slot_in as i64 - grid.max as i64)
                    } else if slot_in >= start && grid.contains(slot_in) {
                        2 * grid.rank(start, slot_in) as u64
                    } else if first && slot_in == hist.first {
                        1
                    } else {
                        3 + 2 * zig(slot_in as i64 - start as i64) + 28 * u64::from(slot_in < start)
                    };
                    (code, slot_in)
                } else {
                    let active = grid.contains(start);
                    let code = if C::WRITE {
                        if slot_in > start + 16 && grid.max.abs_diff(slot_in) <= 3 {
                            5 + 4 * zig(slot_in as i64 - grid.max as i64)
                        } else if slot_in >= start && grid.contains(slot_in) {
                            2 * grid.rank(start, slot_in) as u64
                        } else if first && slot_in == hist.first {
                            1
                        } else {
                            3 + 2 * zig(slot_in as i64 - start as i64)
                                + 28 * u64::from(slot_in < start)
                        }
                    } else {
                        0
                    };
                    let ctx = Ctx(
                        place + 4 * u32::from(active),
                        density + 16 * hist.tag,
                        hist.gap
                            + 128 * u32::from(first && hist.first == start)
                            + 256 * grid.depth(if first { hist.first } else { start }),
                    );
                    let code = io.price_code(ctx, code)?;
                    let idx = if C::WRITE {
                        slot_in
                    } else if code & 1 == 0 {
                        grid.select(start, (code / 2) as usize)?
                    } else if code == 1 {
                        hist.first
                    } else if code % 4 == 1 && code <= 29 {
                        grid.max
                            .checked_add_signed(inv((code - 5) / 4) as isize)
                            .ok_or_else(|| Error::corrupt("price edge offset out of bounds"))?
                    } else {
                        let adjusted = code - 28 * u64::from(code % 4 == 1);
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
                let level = levels.get_mut(side * span + price);
                let width_old = width(level.last);
                let gap = width(code);
                let state = if level.last == 0 {
                    u32::from(level.older != 0)
                } else {
                    2 + (width_old / 3).min(6) + 7 * u32::from(level.last < level.older)
                };
                let depth = grid.depth(idx);
                let age = match pos + 1 - level.previous {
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
                    Ctx(
                        24 + tag as u32 * 2 + u32::from(level.last == 0),
                        width_old / 3 + 32 * place,
                        hist.tag + 16 * gap + 1024 * depth,
                    )
                };
                let (tag, value) = if C::OPTIMIZE {
                    let qty_in = in_qs[pos];
                    if qty_in == 0 {
                        (0, 0)
                    } else if qty_in == level.older {
                        (1, 0)
                    } else if qty_in == level.last {
                        (2, 0)
                    } else {
                        let cmd = io.cmd_costs(ctx);
                        let v3 = dict.rank(qty_in);
                        let mut best = (u32::from(cmd[3]) + io.price(arg_ctx(3), v3), 3u64, v3);
                        let c5 = u32::from(cmd[5]);
                        let a5 = arg_ctx(5);
                        if c5 + io.min_arg_cost(a5) < best.0
                            && let Some(lot_age) = lots.age(qty_in)
                        {
                            let cost = c5 + io.price(a5, lot_age);
                            if cost < best.0 {
                                best = (cost, 5, lot_age);
                            }
                        }
                        if level.last > 0 {
                            let change = level.last.abs_diff(qty_in);
                            let sign = u64::from(qty_in < level.last);
                            let c4 = u32::from(cmd[4]);
                            let a4 = arg_ctx(4);
                            if c4 + io.min_arg_cost(a4) < best.0 {
                                let v4 = 2 * dict.rank(change) + sign;
                                let cost = c4 + io.price(a4, v4);
                                if cost < best.0 {
                                    best = (cost, 4, v4);
                                }
                            }
                            let c6 = u32::from(cmd[6]);
                            let a6 = arg_ctx(6);
                            if c6 + io.min_arg_cost(a6) < best.0
                                && let Some(lot_age) = lots.age(change)
                            {
                                let v6 = 2 * lot_age + sign;
                                let cost = c6 + io.price(a6, v6);
                                if cost < best.0 {
                                    best = (cost, 6, v6);
                                }
                            }
                            let c7 = u32::from(cmd[7]);
                            let a7 = arg_ctx(7);
                            if c7 + io.min_arg_cost(a7) < best.0 {
                                let delta_signed = qty_in as i64 - level.last as i64;
                                if let Some(slot_k) =
                                    level.recent.iter().position(|&item| item == delta_signed)
                                {
                                    let cost = c7 + io.price(a7, slot_k as u64);
                                    if cost < best.0 {
                                        best = (cost, 7, slot_k as u64);
                                    }
                                }
                            }
                        }
                        (best.1, best.2)
                    }
                } else if C::WRITE {
                    choice(level, dict, lots, in_qs[pos])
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
                        7 => level
                            .last
                            .checked_add_signed(
                                *level
                                    .recent
                                    .get(value as usize)
                                    .ok_or_else(|| Error::corrupt("invalid lifetime slot"))?,
                            )
                            .ok_or_else(|| Error::corrupt("lifetime quantity overflow"))?,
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
                    if qty_out == 0 || level.last == 0 {
                        grid.set(idx, qty_out != 0);
                    }
                }
                level.observe(qty_out);
                level.previous = pos + 1;
                hist.gap = gap;
                hist.tag = tag as u32;
                if !C::WRITE {
                    let (best_bid_idx, best_ask_idx) = if S::TRACK_BBO {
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
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::MAX_PRICE_SPAN;

    #[test]
    fn reused_state_cannot_reference_previous_lots() {
        let mut state = State::default();
        state.reset(1, true, true);
        state.lots.observe(42, true);
        assert_eq!(state.lots.get(0).ok(), Some(42));
        assert_eq!(state.lots.age(42), Some(0));

        state.reset(1, true, true);
        assert!(state.lots.get(0).is_err());
        assert!(state.lots.age(42).is_none());

        state.lots.observe(7, true);
        assert_eq!(state.lots.get(0).ok(), Some(7));
        assert!(state.lots.age(42).is_none());
    }

    #[test]
    fn wide_grid_rank_select_min_max_and_word_select_edges() -> Result<()> {
        for n in 0..64 {
            assert_eq!(select_in_word(u64::MAX, n), n);
        }
        let mut grid = Grid::default();
        grid.reset(MAX_PRICE_SPAN, true);
        let points = [
            0usize,
            1,
            63,
            64,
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
        // Idempotent set must not double-count summary blocks.
        grid.set(0, true);
        grid.set(MAX_PRICE_SPAN - 1, true);
        assert_eq!((grid.min, grid.max), (0, MAX_PRICE_SPAN - 1));
        assert!(!grid.contains(MAX_PRICE_SPAN));
        for (i, &point) in points.iter().enumerate() {
            assert_eq!(grid.rank(0, point), i);
            assert_eq!(grid.select(0, i)?, point);
            assert_eq!(grid.rank(point, point), 0);
            assert_eq!(grid.select(point, 0)?, point);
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
        grid.reset(64, false);
        grid.set(63, true);
        assert_eq!((grid.min, grid.max), (63, 63));
        assert_eq!(grid.select(0, 0)?, 63);
        assert!(grid.select(0, 1).is_err());
        Ok(())
    }
}

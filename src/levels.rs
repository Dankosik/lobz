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
    64 - n.leading_zeros()
}

struct Grid {
    words: Vec<u64>,
    min: usize,
    max: usize,
    extent: usize,
}

impl Grid {
    fn new(n: usize) -> Self {
        Self {
            words: vec![0; n.div_ceil(64) + 1],
            min: n,
            max: 0,
            extent: n,
        }
    }

    #[inline]
    fn set(&mut self, i: usize, present: bool) {
        let word = &mut self.words[i >> 6];
        let b = 1u64 << (i & 63);
        if present {
            *word |= b;
            self.min = self.min.min(i);
            self.max = self.max.max(i);
        } else {
            *word &= !b;
            if self.min == i {
                let mut k = i >> 6;
                while k * 64 < self.extent && self.words[k] == 0 {
                    k += 1;
                }
                self.min = (k * 64 + self.words[k].trailing_zeros() as usize).min(self.extent);
            }
            if self.max == i {
                if self.min == self.extent {
                    self.max = 0;
                } else {
                    let mut k = i >> 6;
                    while k > 0 && self.words[k] == 0 {
                        k -= 1;
                    }
                    self.max = 64 * k + 63 - self.words[k].leading_zeros() as usize;
                }
            }
        }
    }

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

    fn rank(&self, start: usize, x: usize) -> usize {
        let mut i = start >> 6;
        let mut word = self.words[i] & (u64::MAX << (start & 63));
        let mut n = 0usize;
        while i < (x >> 6) {
            n += word.count_ones() as usize;
            i += 1;
            word = self.words[i];
        }
        n + (word & ((1u64 << (x & 63)) - 1)).count_ones() as usize
    }

    fn select(&self, start: usize, mut n: usize) -> Result<usize> {
        let mut i = start >> 6;
        let mut word = self.words[i] & (u64::MAX << (start & 63));
        loop {
            let one = word.count_ones() as usize;
            if n < one {
                while n != 0 {
                    word &= word - 1;
                    n -= 1;
                }
                return Ok((i << 6) + word.trailing_zeros() as usize);
            }
            n -= one;
            i += 1;
            word = *self
                .words
                .get(i)
                .ok_or_else(|| Error::corrupt("price rank exceeds active grid"))?;
        }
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

struct Lots {
    ring: Vec<u64>,
    slots: Vec<usize>,
    pos: usize,
}

impl Lots {
    fn new() -> Self {
        Self {
            ring: vec![0; RING],
            slots: vec![0; MASK + 1],
            pos: 0,
        }
    }

    #[inline]
    fn slot(v: u64) -> usize {
        (v.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as usize
    }

    #[inline]
    fn observe(&mut self, v: u64) {
        self.ring[self.pos & (RING - 1)] = v;
        self.slots[Self::slot(v)] = self.pos;
        self.pos += 1;
    }

    #[inline]
    fn age(&self, v: u64) -> Option<u64> {
        let i = self.slots[Self::slot(v)];
        let distance = self.pos.wrapping_sub(i);
        (distance != 0 && distance <= RING && self.ring[i & (RING - 1)] == v)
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

pub(crate) struct Dictionary {
    pub(crate) symbols: Vec<u32>,
    index: Vec<u32>,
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
            index: Vec::new(),
        })
    }

    pub(crate) fn new(rows: &[Frame], p: &[u32], q: &[u64], n: usize) -> Self {
        let mut last = vec![0u64; 2 * n];
        let mut bins = vec![0u32; DOMAIN];
        let mut pos = 0;
        for r in rows {
            for (s, m) in [r.bids, r.asks].into_iter().enumerate() {
                for _ in 0..m {
                    let v = q[pos];
                    let key = n * s + p[pos] as usize;
                    let old = std::mem::replace(&mut last[key], v);
                    if old != v {
                        if old != 0 && v != 0 && v < DOMAIN as u64 {
                            bins[v as usize] += 1;
                        }
                        let delta = old.abs_diff(v);
                        if delta < DOMAIN as u64 {
                            bins[delta as usize] += 1;
                        }
                    }
                    pos += 1;
                }
            }
        }
        let mut symbols: Vec<_> = bins
            .iter()
            .enumerate()
            .filter(|&(_, &k)| k >= MIN_HITS)
            .map(|(i, _)| i as u32)
            .collect();
        symbols.sort_unstable_by_key(|&i| (u32::MAX - bins[i as usize], i));
        bins.fill(u32::MAX);
        for (i, &v) in symbols.iter().enumerate() {
            bins[v as usize] = i as u32;
        }
        Self {
            symbols,
            index: bins,
        }
    }

    #[inline]
    fn rank(&self, v: u64) -> u64 {
        if v < DOMAIN as u64 {
            let r = self.index[v as usize];
            if r != u32::MAX {
                return u64::from(r);
            }
        }
        self.symbols.len() as u64 + v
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
    if let Some(age) = recent.age(q)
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
        if let Some(age) = recent.age(change)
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

pub(crate) fn transfer<C: Stream>(
    io: &mut C,
    frames: &[Frame],
    ps: &mut [u32],
    qs: &mut [u64],
    span: usize,
    dict: &Dictionary,
) -> Result<()> {
    let mut lots = Lots::new();
    let mut grids = [Grid::new(span), Grid::new(span)];
    let mut history = [History::default(), History::default()];
    let mut levels = vec![Level::default(); span * 2];
    let mut pos = 0usize;
    for frame in frames {
        for (side, count) in [frame.bids, frame.asks].into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let grid = &mut grids[side];
            let hist = &mut history[side];
            let mut last = 0;
            let density = count.ilog2();
            for step_idx in 0..count {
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
                let active = grid.contains(start);
                let slot_in = if !C::WRITE {
                    0
                } else if side == 0 {
                    span - 1 - ps[pos] as usize
                } else {
                    ps[pos] as usize
                };
                let code = if C::WRITE {
                    if slot_in > start + 16 && grid.max.abs_diff(slot_in) <= 3 {
                        5 + 4 * zig(slot_in as i64 - grid.max as i64)
                    } else if slot_in >= start && grid.contains(slot_in) {
                        2 * grid.rank(start, slot_in) as u64
                    } else if first && slot_in == hist.first {
                        1
                    } else {
                        3 + 2 * zig(slot_in as i64 - start as i64) + 28 * u64::from(slot_in < start)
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
                let code = io.integer(ctx, code)?;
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
                if idx >= span {
                    return Err(Error::corrupt("decoded price index exceeds grid span"));
                }
                let price = if side == 0 { span - 1 - idx } else { idx };
                if first {
                    hist.first = idx;
                }
                last = idx;
                let level = &mut levels[side * span + price];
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
                    let qty_in = qs[pos];
                    if qty_in == 0 {
                        (0, 0)
                    } else if qty_in == level.older {
                        (1, 0)
                    } else if qty_in == level.last {
                        (2, 0)
                    } else {
                        let mut best = (u32::MAX, 0, 0);
                        let mut consider = |tag: u64, value: u64| {
                            let cost = io.price(ctx, tag) + io.price(arg_ctx(tag), value);
                            if cost < best.0 {
                                best = (cost, tag, value);
                            }
                        };
                        consider(3, dict.rank(qty_in));
                        if let Some(age) = lots.age(qty_in) {
                            consider(5, age);
                        }
                        if level.last > 0 {
                            let change = level.last.abs_diff(qty_in);
                            let sign = u64::from(qty_in < level.last);
                            consider(4, 2 * dict.rank(change) + sign);
                            if let Some(age) = lots.age(change) {
                                consider(6, 2 * age + sign);
                            }
                            let delta_signed = qty_in as i64 - level.last as i64;
                            if let Some(slot_k) =
                                level.recent.iter().position(|&item| item == delta_signed)
                            {
                                consider(7, slot_k as u64);
                            }
                        }
                        (best.1, best.2)
                    }
                } else if C::WRITE {
                    choice(level, dict, &lots, qs[pos])
                } else {
                    (0, 0)
                };
                let tag = io.integer(ctx, tag)?;
                if tag > 7 {
                    return Err(Error::corrupt("invalid quantity command tag"));
                }
                let value = if tag >= 3 {
                    let ctx = arg_ctx(tag);
                    io.integer(ctx, value)?
                } else {
                    0
                };
                let qty_out = if C::WRITE {
                    qs[pos]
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
                        lots.observe(qty_out);
                    }
                    lots.observe(change);
                    if qty_out == 0 || level.last == 0 {
                        grid.set(idx, qty_out != 0);
                    }
                }
                level.observe(qty_out);
                level.previous = pos + 1;
                hist.gap = gap;
                hist.tag = tag as u32;
                ps[pos] = price as u32;
                qs[pos] = qty_out;
                pos += 1;
            }
        }
    }
    Ok(())
}

//! A VP8 encoder (RFC 6386), made for desktops. Every VP8 decoder shows what it makes.
//!
//! - Macroblocks that did not change cost next to nothing: no work and no bits.
//! - What scrolled or was dragged is found by how it looks, not by trying out distances (see motion.rs).
//! - A sudden big change goes out coarse at once, and gets sharp with the next pictures. Every macroblock knows how good
//!   it is, so the bits that are left go to those that need them.
//! - Only what moves and is coarse gets smoothed, as that blurs text.
//!
//! What it leaves out: only the last picture is used to predict from, and brightness moves by whole pixels.
use super::bits::{Writer, cost};
use super::block::*;
use super::motion::{FARTHEST, Finder, Landmark, Move, landmarks, search};
use super::picture::{Picture, Planes, Source};
use super::pool::Pool;
use super::smooth::{Limits, macroblock};
use super::tables::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// How coarse, from 0 to 127. New things get at best GOOD. What stands still gets better in these steps, so that a whole
/// picture gets a little better rather than a part of it perfect.
const GOOD: usize = 24;
const FINER: [usize; 4] = [52, 28, 14, 4];
const COARSEST: usize = 127;
/// The most that one picture may take, in seconds of the network.
const BURST: f64 = 0.06;
/// Another thread for each of these many macroblocks to look at, or to code, and bits to pack. More threads would be done a
/// little sooner, but take up to twice the processor time: they wake up, wait for each other and share what they read.
const LOOK_AT: usize = 10_000;
const CODE: usize = 7_000;
const PACK: f64 = 500_000.0;
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// How coarse a macroblock counts that had the one next to it smoothed.
const TOUCHED: u8 = 20;

/// How much to smooth at which coarseness: not where text is still sharp.
fn smoothing(q: usize) -> u8 {
    (q.saturating_sub(30) * 3 / 5) as u8
}

/// One macroblock.
#[derive(Clone, Copy, Default)]
struct Block {
    changed: bool,
    /// The picture that gets written now is the one before the last. Here, it differs from the last one.
    stale: bool,
    differs: bool,
    /// How coarse what the guest has is, and how coarse it will be after this picture.
    quality: u8,
    after: u8,
    /// Stands still, and gets better now.
    refine: bool,
    /// Stands still, but what is next to it was smoothed, and with it the edge of this one.
    touched: bool,
    intra: bool,
    mode: u8,
    colour: u8,
    ways: [u8; 16],
    skip: bool,
    to: Move,
    distance: u32,
}

/// Lets threads work on different elements of the same slice.
struct Shared<T>(*mut T);
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T> Shared<T> {
    fn new(of: &mut [T]) -> Self {
        Self(of.as_mut_ptr())
    }

    /// # Safety
    /// `i` must be in the slice, and no other thread may use the same element.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

type Probabilities = [[[[u8; 11]; 3]; 8]; 4];
type Counts = [[u32; 2]; 1056];

/// How coarse each kind of value gets: the first one of a block, and the others.
#[derive(Clone, Copy)]
struct Steps {
    y: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

impl Steps {
    fn new(q: usize) -> Self {
        let (dc, ac) = (DC_STEP[q] as i32, AC_STEP[q] as i32);
        Self { y: [dc, ac], y2: [dc * 2, (ac * 155 / 100).max(8)], uv: [dc.min(132), ac] }
    }
}

/// The values of a macroblock that get sent.
struct Levels {
    y: Blocks<16>,
    y2: Blocks<1>,
    /// Eight blocks, and eight that stay empty.
    uv: Blocks<16>,
}

/// Divides, and rounds down a little more than up, as zeros are cheap. Returns whether anything is left.
#[inline(always)]
fn divide<const N: usize>(values: &mut Blocks<N>, steps: [i32; 2], up: i32) -> bool {
    let mut any = 0;
    let (first, others) = values.as_flattened_mut().split_at_mut(N);
    for (values, step) in [first, others].into_iter().zip(steps) {
        let (by, round) = (((1 << 16) / step + 1) as u16, ((step * up) >> 7) as u16);
        for value in values {
            let size = (((value.unsigned_abs() + round) as u32 * by as u32) >> 16) as i16;
            let sign = *value >> 15; // 0 or -1
            *value = (size ^ sign) - sign;
            any |= size;
        }
    }
    any != 0
}

#[inline(always)]
fn multiply<const N: usize>(values: &mut Blocks<N>, steps: [i32; 2]) {
    let (first, others) = values.as_flattened_mut().split_at_mut(N);
    first.iter_mut().for_each(|value| *value *= steps[0] as i16);
    others.iter_mut().for_each(|value| *value *= steps[1] as i16);
}

/// For each block, a bit for each position (in the order they get sent) that is not zero.
#[inline(always)]
fn filled<const N: usize>(values: &Blocks<N>) -> [u16; N] {
    let mut bits = [0; N];
    for (i, &at) in ZIGZAG.iter().enumerate() {
        for n in 0..N {
            bits[n] |= ((values[at][n] != 0) as u16) << i;
        }
    }
    bits
}

/// A row's part of the stream before it is packed: which probability, or 1056 and a fixed one, and the bit (lowest).
struct Tokens<'a> {
    out: &'a mut Vec<u16>,
    counts: &'a mut Counts,
}

impl Tokens<'_> {
    #[inline(always)]
    fn put(&mut self, at: usize, bit: bool) {
        self.counts[at][bit as usize] += 1;
        self.out.push((at as u16) << 1 | bit as u16);
    }

    #[inline(always)]
    fn fixed(&mut self, prob: u8, bit: bool) {
        self.out.push((1056 + prob as u16) << 1 | bit as u16);
    }

    /// One block of 16 values (section 13): the one at `n`, with what `filled` says about it. Returns whether there was
    /// anything in it.
    #[inline(always)]
    fn block<const N: usize>(&mut self, kind: usize, near: usize, values: &Blocks<N>, n: usize, filled: u16) -> bool {
        let first = (kind == 0) as usize; // that one is in y2
        let end = (16 - filled.leading_zeros() as usize).max(first);
        let at = |i: usize, context: usize| (kind * 8 + BANDS[i]) * 33 + context * 11;
        let mut now = at(first, near);
        let mut after_zero = false;
        for i in first..end {
            let value = values[ZIGZAG[i]][n];
            let size = value.unsigned_abs() as u32;
            if !after_zero {
                self.put(now, true);
            }
            after_zero = size == 0;
            self.put(now + 1, size > 0);
            if size > 0 {
                self.put(now + 2, size > 1);
                if size > 1 {
                    self.big(now, size);
                }
                self.fixed(128, value < 0);
            }
            now = at(i + 1, size.min(2) as usize);
        }
        if end < 16 {
            self.put(now, false);
        }
        end > first
    }

    fn big(&mut self, now: usize, size: u32) {
        self.put(now + 3, size > 4);
        if size <= 4 {
            self.put(now + 4, size > 2);
            if size > 2 {
                self.put(now + 5, size > 3);
            }
            return;
        }
        const EXTRA: [(u32, &[u8]); 6] = [(5, &[159]), (7, &[165, 145]), (11, &[173, 148, 140]), (19, &[176, 155, 140, 135]),
                                          (35, &[180, 157, 141, 134, 130]), (67, &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129])];
        let class = EXTRA.iter().rposition(|&(from, _)| size >= from).unwrap();
        self.put(now + 6, class > 1);
        if class < 2 {
            self.put(now + 7, class > 0);
        } else {
            self.put(now + 8, class > 3);
            self.put(now + 9 + (class > 3) as usize, class % 2 == 1);
        }
        let (from, probs) = EXTRA[class];
        for (i, &prob) in probs.iter().enumerate() {
            self.fixed(prob, (size - from) >> (probs.len() - 1 - i) & 1 != 0);
        }
    }
}

/// Which blocks above or to the left had anything in them: 4 of y, 2 of u, 2 of v, y2.
type Filled = [bool; 9];

/// What all threads need to know about the picture that they are working on.
struct Job<'a> {
    cols: usize,
    rows: usize,
    key: bool,
    source: Planes,
    last: Planes,
    out: Planes,
    blocks: Shared<Block>,
    above: Shared<Filled>,
    marks: Shared<Vec<Landmark>>,
    old_marks: Shared<Vec<Landmark>>,
    tokens: Shared<Vec<u16>>,
    counts: Shared<Counts>,
    /// How many macroblocks of each row are done.
    done: &'a [Done],
    next: AtomicUsize,
    failed: AtomicBool,
    /// How coarse new things get, and what gets better.
    q: usize,
    finer: usize,
    steps: [Steps; 2],
    /// Says as little as possible about each macroblock, see `encode`.
    plain: bool,
}

impl Job<'_> {
    /// # Safety
    /// Only between two rounds of the threads, and not for longer.
    #[allow(clippy::mut_from_ref)]
    unsafe fn all(&self) -> &mut [Block] {
        unsafe { std::slice::from_raw_parts_mut(self.blocks.0, self.cols * self.rows) }
    }
}

pub struct Encoder {
    pub width: usize,
    pub height: usize,
    cols: usize,
    rows: usize,
    sources: [Picture; 2],
    pictures: [Picture; 2],
    blocks: Vec<Block>,
    /// The landmarks of the two last pictures, by row.
    marks: [Vec<Vec<Landmark>>; 2],
    finder: Finder,
    probs: Box<Probabilities>,
    ymode: [u8; 4],
    uvmode: [u8; 3],
    tokens: Vec<Vec<u16>>,
    parts: Vec<Vec<u8>>,
    pool: Pool,
    started: bool,
    /// When the last picture was made, and how much of the network's time what was sent still takes, in seconds.
    time: f64,
    debt: f64,
    /// How much of the network the last pictures used, from 0 to 1.
    busy: f64,
    /// Bits for each unit of difference that prediction left: mostly things from before, mostly new ones, a whole picture.
    rate: [f64; 3],
    /// How much being coarser saves: little with text, a lot with noise.
    curve: [f64; 3],
    /// Bits for each unit of difference and how coarse, the last time.
    seen: [Option<(f64, usize)>; 3],
    /// Bits to take a macroblock to each of the steps in FINER.
    refining: [f64; 4],
    refined_to: usize,
    count: usize,
    pub out: Vec<u8>,
    pub last_q: usize,
}

/// Runs the same code compiled for newer processors if this is one.
macro_rules! fast {
    ($name:ident, $fast:ident, $slow:ident, ($($arg:ident: $type:ty),*)) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        unsafe fn $fast($($arg: $type),*) { unsafe { $slow($($arg),*) } }

        unsafe fn $name($($arg: $type),*) {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("lzcnt") {
                return unsafe { $fast($($arg),*) };
            }
            unsafe { $slow($($arg),*) }
        }
    };
}

fast!(take_row, take_row_fast, take_row_plain, (job: &Job, from: &Source, size: (usize, usize), row: usize));
fast!(look_row, look_row_fast, look_row_plain, (job: &Job, moves: &[Move], row: usize));
fast!(code_row, code_row_fast, code_row_plain, (job: &Job, thread: usize, row: usize));
fast!(mark_row, mark_row_fast, mark_row_plain, (job: &Job, row: usize));
fast!(smooth_row, smooth_row_fast, smooth_row_plain, (job: &Job, limits: Limits, row: usize));
fast!(pack, pack_fast, pack_plain, (writer: &mut Writer, tokens: &[u16], probs: &[u8; 1056 + 256]));

/// Converts a row, and says what changed since the last picture (which is in `job.last` here).
#[inline(always)]
unsafe fn take_row_plain(job: &Job, from: &Source, size: (usize, usize), row: usize) {
    unsafe {
        from.take(size, job.source, row);
        for col in 0..job.cols {
            let (now, before) = (job.source.block(col, row), job.last.block(col, row));
            let block = job.blocks.at(row * job.cols + col);
            block.changed = !(same::<16>(now.y, before.y) && same::<8>(now.u, before.u) && same::<8>(now.v, before.v));
        }
    }
}

/// Keeps the landmarks of the last picture where nothing changed. They look 4 pixels into the next row.
#[inline(always)]
unsafe fn mark_row_plain(job: &Job, row: usize) {
    let end = ((row + 2) * job.cols).min(job.cols * job.rows);
    unsafe {
        if (row * job.cols..end).any(|i| (*job.blocks.0.add(i)).changed) {
            landmarks(job.source.y, (job.cols * 16, job.rows * 16), row, job.marks.at(row));
        } else {
            job.marks.at(row).clone_from(job.old_marks.at(row));
        }
    }
}

/// Decides for each changed macroblock of a row whether it was somewhere else before, or is new.
#[inline(always)]
unsafe fn look_row_plain(job: &Job, moves: &[Move], row: usize) {
    let size = (job.cols * 16, job.rows * 16);
    let step = AC_STEP[job.q] as u32;
    let mut left: Move = (0, 0);
    for col in 0..job.cols {
        let block = unsafe { job.blocks.at(row * job.cols + col) };
        if !block.changed {
            left = (0, 0);
            continue;
        }
        let now = unsafe { job.source.block(col, row) };
        let mut tries = [(0, 0); 6];
        tries[0] = left;
        tries[1] = block.to; // it may go on as before
        tries[2..2 + moves.len()].copy_from_slice(moves);
        let (to, away) = unsafe {
            search(job.source.y, job.last.y, size, (col * 16, row * 16), &tries[..2 + moves.len()], 2, step * 2)
        };
        let mut new = u32::MAX;
        if away > 16 * step {
            let from = unsafe { edges::<16>(now.y, row > 0, col > 0) };
            for mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
                let mut guess = [[0; 16]; 16];
                predict(mode, &from, &mut guess);
                new = new.min(unsafe { distance::<16>(now.y, Pixels { at: guess.as_mut_ptr().cast(), stride: 16 }) });
            }
        }
        block.intra = new.saturating_add(6 * step) < away;
        block.to = if block.intra { (0, 0) } else { to };
        block.distance = away.min(new);
        left = block.to;
    }
}

/// In a cache line of its own (two, as processors fetch them in pairs): one thread writes to it while others wait.
#[repr(align(128))]
struct Done(AtomicUsize);

/// Lets the row below go on, though not after every single macroblock.
#[inline(always)]
fn say(job: &Job, row: usize, col: usize) {
    if col % 4 == 3 || col + 1 == job.cols {
        job.done[row].0.store(col + 1, Ordering::Release);
    }
}

/// Waits until the row above is two macroblocks ahead, and then for a longer lead, so that it seldom has to.
#[inline(always)]
fn follow(job: &Job, row: usize, col: usize, ready: &mut usize) {
    if row == 0 || *ready >= (col + 2).min(job.cols) {
        return;
    }
    let mut tries = 0;
    loop {
        *ready = job.done[row - 1].0.load(Ordering::Acquire);
        if *ready >= (col + 16).min(job.cols) {
            return;
        }
        assert!(!job.failed.load(Ordering::Relaxed), "another thread failed");
        tries += 1;
        if tries < 1000 { std::hint::spin_loop() } else { std::thread::yield_now() }
    }
}

/// Smooths a row, a little behind the row above.
#[inline(always)]
unsafe fn smooth_row_plain(job: &Job, limits: Limits, row: usize) {
    let mut ready = 0;
    for col in 0..job.cols {
        follow(job, row, col, &mut ready);
        // Safety: what is above is done, and the row below waits for this one
        unsafe {
            let block = &*job.blocks.0.add(row * job.cols + col);
            if block.changed {
                let inside = !block.skip || (block.intra && block.mode == BLOCKWISE);
                macroblock(job.out.block(col, row), limits, row > 0, col > 0, inside);
            }
        }
        say(job, row, col);
    }
}

/// Codes a row, a little behind the row above.
#[inline(always)]
unsafe fn code_row_plain(job: &Job, thread: usize, row: usize) {
    // Taken out of the list while in use: next to it are those of other threads, and processors share whole cache lines.
    let (mut list, counts) = unsafe { (std::mem::take(job.tokens.at(row)), job.counts.at(thread)) };
    list.clear();
    let mut tokens = Tokens { out: &mut list, counts };
    let mut left: Filled = [false; 9];
    let mut ready = 0;
    for col in 0..job.cols {
        follow(job, row, col, &mut ready);
        // Safety: this row is this thread's, and what is read above is done
        unsafe {
            let block = job.blocks.at(row * job.cols + col);
            let above = job.above.at(col);
            block.after = block.quality;
            block.skip = true;
            block.differs = false;
            let (out, last) = (job.out.block(col, row), job.last.block(col, row));
            if job.key || (block.changed && block.intra) {
                let levels = new_block(job, block, col, row);
                finish(block, &mut tokens, &levels, above, &mut left);
            } else if block.changed || block.refine {
                let levels = old_block(job, block, col, row);
                finish(block, &mut tokens, &levels, above, &mut left);
            } else {
                if block.stale {
                    copy::<16>(last.y, out.y);
                    copy::<8>(last.u, out.u);
                    copy::<8>(last.v, out.v);
                }
                *above = [false; 9];
                left = [false; 9];
            }
        }
        say(job, row, col);
    }
    unsafe { *job.tokens.at(row) = list };
}

/// Writes down what is in a macroblock.
#[inline(always)]
fn finish(block: &Block, tokens: &mut Tokens, levels: &Levels, above: &mut Filled, left: &mut Filled) {
    let blockwise = block.intra && block.mode == BLOCKWISE;
    if block.skip {
        let kept = blockwise.then_some((above[8], left[8])); // it has no y2, so it says nothing about it
        (*above, *left) = ([false; 9], [false; 9]);
        if let Some(kept) = kept {
            (above[8], left[8]) = kept;
        }
        return;
    }
    let kind = if blockwise { 3 } else { 0 };
    if !blockwise {
        let filled = tokens.block(1, above[8] as usize + left[8] as usize, &levels.y2, 0, filled(&levels.y2)[0]);
        (above[8], left[8]) = (filled, filled);
    }
    let in_y = filled(&levels.y);
    for n in 0..16 {
        let (x, y) = (n % 4, n / 4);
        let filled = tokens.block(kind, above[x] as usize + left[y] as usize, &levels.y, n, in_y[n]);
        (above[x], left[y]) = (filled, filled);
    }
    let in_uv = filled(&levels.uv);
    for n in 0..8 {
        let (x, y) = (4 + n / 4 * 2 + n % 2, 4 + n / 4 * 2 + n % 4 / 2);
        let filled = tokens.block(2, above[x] as usize + left[y] as usize, &levels.uv, n, in_uv[n]);
        (above[x], left[y]) = (filled, filled);
    }
}

/// A prediction for a whole macroblock.
struct Guess {
    y: [[u8; 16]; 16],
    u: [[u8; 8]; 8],
    v: [[u8; 8]; 8],
}

impl Guess {
    #[inline(always)]
    fn planes(&mut self) -> Planes {
        Planes {
            y: Pixels { at: self.y.as_mut_ptr().cast(), stride: 16 },
            u: Pixels { at: self.u.as_mut_ptr().cast(), stride: 8 },
            v: Pixels { at: self.v.as_mut_ptr().cast(), stride: 8 },
        }
    }
}

/// Predicts from the last picture.
#[inline(always)]
unsafe fn old_block(job: &Job, block: &mut Block, col: usize, row: usize) -> Levels {
    let (x, y) = ((col * 16) as i32 + block.to.0 as i32, (row * 16) as i32 + block.to.1 as i32);
    let mut guess = Guess { y: [[0; 16]; 16], u: [[0; 8]; 8], v: [[0; 8]; 8] };
    let still = block.to == (0, 0);
    let planes = guess.planes();
    unsafe {
        copy::<16>(job.last.y.to(x as usize, y as usize), planes.y);
        if x & 1 == 0 && y & 1 == 0 {
            copy::<8>(job.last.u.to(x as usize / 2, y as usize / 2), planes.u);
            copy::<8>(job.last.v.to(x as usize / 2, y as usize / 2), planes.v);
        } else {
            let half = (job.cols * 8, job.rows * 8);
            moved(job.last.u, half, x, y, &mut guess.u);
            moved(job.last.v, half, x, y, &mut guess.v);
        }
        let planes = guess.planes();
        block.differs = !still;
        let q = if block.refine { job.finer } else { job.q };
        block.after = q as u8;
        let steps = &job.steps[block.refine as usize];
        let (now, out) = (job.source.block(col, row), job.out.block(col, row));
        let mut levels = Levels { y: [[0; 16]; 16], y2: [[0]; 16], uv: [[0; 16]; 16] };
        let y = luma(now.y, planes.y, steps, 40, &mut levels, out.y);
        let uv = colours(now, planes, steps, 40, &mut levels, out);
        block.skip = !(y || uv);
        block.differs |= !block.skip;
        levels
    }
}

/// The brightness of a macroblock that is predicted as a whole. Writes the result to `out`.
#[inline(always)]
unsafe fn luma(now: Pixels, guess: Pixels, steps: &Steps, up: i32, levels: &mut Levels, out: Pixels) -> bool {
    unsafe {
        difference(&[now], &[guess], &mut levels.y);
        forward(&mut levels.y);
        let mut y2 = forward_y2(&levels.y[0]).map(|value| [value]);
        let first = divide(&mut y2, steps.y2, up);
        levels.y[0] = [0; 16]; // these are in y2
        let rest = divide(&mut levels.y, steps.y, up);
        if !first && !rest {
            copy::<16>(guess, out);
            return false;
        }
        levels.y2 = y2;
        multiply(&mut y2, steps.y2);
        let mut back = levels.y;
        multiply(&mut back, steps.y);
        back[0] = inverse_y2(&y2.map(|[value]| value));
        inverse(&mut back);
        add(&[guess], &back, &[out]);
        true
    }
}

#[inline(always)]
unsafe fn colours(now: Planes, guess: Planes, steps: &Steps, up: i32, levels: &mut Levels, out: Planes) -> bool {
    unsafe {
        difference(&[now.u, now.v], &[guess.u, guess.v], &mut levels.uv);
        forward(&mut levels.uv);
        if !divide(&mut levels.uv, steps.uv, up) {
            copy::<8>(guess.u, out.u);
            copy::<8>(guess.v, out.v);
            return false;
        }
        let mut back = levels.uv;
        multiply(&mut back, steps.uv);
        inverse(&mut back);
        add(&[guess.u, guess.v], &back, &[out.u, out.v]);
        true
    }
}

/// How to say a way to predict 4x4 pixels: which of the nine probabilities, and yes or no.
const WAYS: [&[(usize, bool)]; 10] = [
    &[(0, false)],
    &[(0, true), (1, false)],
    &[(0, true), (1, true), (2, false)],
    &[(0, true), (1, true), (2, true), (3, false), (4, false)],
    &[(0, true), (1, true), (2, true), (3, true), (6, false)],
    &[(0, true), (1, true), (2, true), (3, false), (4, true), (5, false)],
    &[(0, true), (1, true), (2, true), (3, false), (4, true), (5, true)],
    &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, false)],
    &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, true), (8, false)],
    &[(0, true), (1, true), (2, true), (3, true), (6, true), (7, true), (8, true)],
];
const WAYS_BETWEEN: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];

fn way_cost(way: usize, probs: &[u8; 9]) -> u32 {
    WAYS[way].iter().map(|&(at, bit)| cost(bit, probs[at])).sum()
}

/// Predicts from what is around it.
#[inline(always)]
unsafe fn new_block(job: &Job, block: &mut Block, col: usize, row: usize) -> Levels {
    let (now, out) = unsafe { (job.source.block(col, row), job.out.block(col, row)) };
    let steps = &job.steps[0];
    let step = steps.y[1] as u32;
    block.intra = true;
    block.to = (0, 0);
    block.after = job.q as u8;
    block.differs = true;
    let mut levels = Levels { y: [[0; 16]; 16], y2: [[0]; 16], uv: [[0; 16]; 16] };
    unsafe {
        let from = edges::<16>(out.y, row > 0, col > 0);
        let mut best = (u32::MAX, DC, [[0u8; 16]; 16]);
        for mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
            let mut guess = [[0; 16]; 16];
            predict(mode, &from, &mut guess);
            let is = distance::<16>(now.y, Pixels { at: guess.as_mut_ptr().cast(), stride: 16 });
            if is < best.0 {
                best = (is, mode, guess);
            }
            if job.plain {
                break;
            }
        }
        block.mode = best.1;
        let y = if best.0 > (12 * step).max(512) && !job.plain {
            block.mode = BLOCKWISE;
            blockwise(job, block, col, row, &mut levels)
        } else {
            luma(now.y, Pixels { at: best.2.as_mut_ptr().cast(), stride: 16 }, steps, 48, &mut levels, out.y)
        };
        let (from_u, from_v) = (edges::<8>(out.u, row > 0, col > 0), edges::<8>(out.v, row > 0, col > 0));
        let mut best = (u32::MAX, DC, [[0u8; 8]; 8], [[0u8; 8]; 8]);
        for mode in [DC, VERTICAL, HORIZONTAL, TRUE_MOTION] {
            let (mut u, mut v) = ([[0; 8]; 8], [[0; 8]; 8]);
            predict(mode, &from_u, &mut u);
            predict(mode, &from_v, &mut v);
            let is = distance::<8>(now.u, Pixels { at: u.as_mut_ptr().cast(), stride: 8 })
                + distance::<8>(now.v, Pixels { at: v.as_mut_ptr().cast(), stride: 8 });
            if is < best.0 {
                best = (is, mode, u, v);
            }
            if job.plain {
                break;
            }
        }
        block.colour = best.1;
        let (u, v) = (Pixels { at: best.2.as_mut_ptr().cast(), stride: 8 }, Pixels { at: best.3.as_mut_ptr().cast(), stride: 8 });
        let uv = colours(now, Planes { y: now.y, u, v }, steps, 48, &mut levels, out);
        block.skip = !(y || uv || job.plain);
    }
    levels
}

#[inline(always)]
unsafe fn blockwise(job: &Job, block: &mut Block, col: usize, row: usize, levels: &mut Levels) -> bool {
    let (now, out) = unsafe { (job.source.y.to(col * 16, row * 16), job.out.y.to(col * 16, row * 16)) };
    let steps = &job.steps[0];
    let price = steps.y[1] as u32; // of a bit, in differences, times 4
    // The way of a neighbour outside of this macroblock. Only whole pictures care.
    let near = |col: usize, row: usize, n: usize| {
        let block = unsafe { &*job.blocks.0.add(row * job.cols + col) };
        way_like(block, n)
    };
    let mut any = false;
    // Above and to the right of the macroblock: those pixels count for all four rows.
    let beyond: Option<[u8; 4]> = match (row, col + 1 < job.cols) {
        (0, _) => Some([127; 4]),
        (_, true) => Some(unsafe { out.at.sub(out.stride).add(16).cast::<[u8; 4]>().read() }),
        _ => None, // decoders do not agree, so stay away from it
    };
    for n in 0..16 {
        let (x, y) = (n % 4, n / 4);
        let at = unsafe { out.to(x * 4, y * 4) };
        let mut e = [127u8; 13];
        let (has_above, has_left) = (row > 0 || y > 0, col > 0 || x > 0);
        unsafe {
            for i in 0..4 {
                e[3 - i] = if has_left { *at.at.add(i * at.stride).sub(1) } else { 129 };
            }
            if has_above {
                e[4] = if has_left { *at.at.sub(at.stride + 1) } else { 129 };
                e[5..9].copy_from_slice(&at.at.sub(at.stride).cast::<[u8; 4]>().read());
            }
        }
        let corner = if x == 3 { beyond } else { None };
        if x < 3 && has_above {
            e[9..13].copy_from_slice(&unsafe { at.at.sub(at.stride).add(4).cast::<[u8; 4]>().read() });
        } else if let Some(pixels) = corner {
            e[9..13].copy_from_slice(&pixels);
        }
        let known = x < 3 || corner.is_some();
        let probs = if job.key {
            let above = if y > 0 { block.ways[n - 4] } else if row > 0 { near(col, row - 1, n + 12) } else { 0 };
            let left = if x > 0 { block.ways[n - 1] } else if col > 0 { near(col - 1, row, n + 3) } else { 0 };
            &KF_BMODE[above as usize][left as usize]
        } else {
            &WAYS_BETWEEN
        };
        let pixels: [[u8; 4]; 4] = std::array::from_fn(|i| unsafe { now.to(x * 4, y * 4 + i).at.cast::<[u8; 4]>().read() });
        let pixels: [u8; 16] = std::array::from_fn(|i| pixels[i / 4][i % 4]);
        let mut best = (u32::MAX, 0, [0; 16]);
        for way in 0..10u8 {
            if !known && matches!(way, 2 | 4 | 7) {
                continue;
            }
            let guess = predict4(way, &e);
            let mut is = 0;
            for i in 0..16 {
                is += guess[i].abs_diff(pixels[i]) as u32;
            }
            is = is * 1024 / 4 + way_cost(way as usize, probs) * price / 4;
            if is < best.0 {
                best = (is, way, guess);
            }
        }
        let (_, way, guess) = best;
        block.ways[n] = way;
        let mut values: Blocks<1> = std::array::from_fn(|i| [pixels[i] as i16 - guess[i] as i16]);
        forward(&mut values);
        let filled = divide(&mut values, steps.y, 48);
        any |= filled;
        for i in 0..16 {
            levels.y[i][n] = values[i][0];
        }
        if filled {
            multiply(&mut values, steps.y);
            inverse(&mut values);
        }
        for i in 0..16 {
            unsafe { *at.at.add(i / 4 * at.stride + i % 4) = (guess[i] as i16 + values[i][0]).clamp(0, 255) as u8 };
        }
    }
    any
}

fn way_like(block: &Block, n: usize) -> u8 {
    match block.mode {
        BLOCKWISE => block.ways[n],
        DC => 0,
        VERTICAL => 2,
        HORIZONTAL => 3,
        _ => 1,
    }
}

#[inline(always)]
unsafe fn pack_plain(writer: &mut Writer, tokens: &[u16], probs: &[u8; 1056 + 256]) {
    for &token in tokens {
        writer.put(token & 1 != 0, probs[(token >> 1) as usize]);
    }
}

/// The best probability for something that was "no" and "yes" this often.
fn fair(counts: [u32; 2]) -> u8 {
    let all = counts[0] as u64 + counts[1] as u64;
    (counts[0] as u64 * 256 + all / 2).checked_div(all).map_or(255, |prob| prob.clamp(1, 255) as u8)
}

/// The best distances to start from, by what is around a macroblock (section 18.3), and how likely each way to say it is.
struct Around {
    nearest: Move,
    near: Move,
    best: Move,
    probs: [u8; 4],
}

impl Encoder {
    pub fn new(width: usize, height: usize, threads: usize) -> Self {
        assert!((1..16384).contains(&width) && (1..16384).contains(&height), "impossible size");
        let (cols, rows) = (width.div_ceil(16), height.div_ceil(16));
        let two = || [Picture::new(cols, rows), Picture::new(cols, rows)];
        Self {
            width,
            height,
            cols,
            rows,
            sources: two(),
            pictures: two(),
            blocks: vec![Block::default(); cols * rows],
            marks: [vec![Vec::new(); rows], vec![Vec::new(); rows]],
            finder: Finder::new(),
            probs: Box::new(COEFF_DEFAULT),
            ymode: [112, 86, 140, 37],
            uvmode: [162, 101, 204],
            tokens: vec![Vec::new(); rows],
            parts: vec![Vec::new(); 8],
            pool: Pool::new(threads.clamp(1, 16).min(rows)),
            started: false,
            time: 0.0,
            debt: 0.0,
            busy: 0.0,
            rate: [0.13, 0.22, 0.22],
            curve: [1.4; 3],
            seen: [None; 3],
            refining: [150.0, 300.0, 600.0, 1500.0],
            refined_to: 0,
            count: 0,
            out: Vec::new(),
            last_q: 40,
        }
    }

    /// What the guest sees now, whole macroblocks: y, u, v.
    pub fn picture(&self) -> &[u8] {
        self.pictures[0].data()
    }

    /// Compresses a picture into `out`. `whole` makes one that needs no earlier one. `time` is in seconds and must not
    /// go back. Returns whether it is a whole one.
    pub fn encode(&mut self, from: Source, whole: bool, bits_per_second: f64, time: f64) -> bool {
        assert!(from.fits(self.width, self.height), "the picture is smaller than it says");
        // The format has 19 bits for how long the first part is, and 24 for the others. With 8K and more, that may not be enough.
        self.attempt(from, whole, false, bits_per_second, time)
            .or_else(|| self.attempt(from, true, true, bits_per_second, time))
            .expect("more than the format can hold")
    }

    /// None if a part got too long. `plain` makes a coarse whole picture whose first part fits at any size.
    fn attempt(&mut self, from: Source, whole: bool, plain: bool, bits_per_second: f64, time: f64) -> Option<bool> {
        let speed = bits_per_second.max(10_000.0);
        let key = whole || !self.started;
        let since = (time - self.time).max(0.0);
        self.debt = (self.debt - since).max(0.0);
        self.time = time;
        // After a panic below, start again with a whole picture.
        self.started = false;
        let (cols, rows, all) = (self.cols, self.rows, self.cols * self.rows);
        self.sources.swap(0, 1);
        self.pictures.swap(0, 1);
        self.marks.swap(0, 1);
        let done: Vec<Done> = (0..rows).map(|_| Done(AtomicUsize::new(0))).collect();
        let mut above = vec![[false; 9]; cols];
        let mut counts = vec![[[0; 2]; 1056]; self.pool.size()];
        let [new, old] = &mut self.sources;
        let [out, last] = &mut self.pictures;
        let [marks, old_marks] = &mut self.marks;
        let (source, before, out, last) = (new.planes(), old.planes(), out.planes(), last.planes());
        let mut job = Job { cols, rows, key, source, last: before, out, blocks: Shared::new(&mut self.blocks), above: Shared::new(&mut above),
                            marks: Shared::new(marks), old_marks: Shared::new(old_marks),
                            tokens: Shared::new(&mut self.tokens), counts: Shared::new(&mut counts), done: &done,
                            next: AtomicUsize::new(0), failed: AtomicBool::new(false), q: self.last_q.max(GOOD), finer: 0, steps: [Steps::new(0); 2], plain };
        let each_row = |job: &Job, threads: usize, work: &(dyn Fn(usize, usize) + Sync)| {
            job.next.store(0, Ordering::Relaxed);
            let run = |thread: usize| loop {
                let row = job.next.fetch_add(1, Ordering::Relaxed);
                if row >= rows {
                    return;
                }
                struct Watch<'a>(&'a AtomicBool);
                impl Drop for Watch<'_> {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            self.0.store(true, Ordering::Relaxed);
                        }
                    }
                }
                let _watch = Watch(&job.failed);
                work(thread, row);
            };
            self.pool.run(threads, &run);
        };
        let size = (self.width, self.height);
        // Safety, for all of these: each row is only given to one thread
        each_row(&job, 1 + all / LOOK_AT, &|_, row| unsafe { take_row(&job, &from, size, row) });

        let mut changed = 0;
        for block in unsafe { job.all() } {
            block.stale = block.differs;
            block.refine = false;
            block.intra = key;
            if key {
                block.changed = true;
            }
            if block.changed {
                changed += 1;
            } else {
                block.to = (0, 0);
            }
        }
        if changed > 0 {
            each_row(&job, 1 + all / LOOK_AT, &|_, row| unsafe { mark_row(&job, row) });
        } else {
            self.marks.swap(0, 1); // they are the same, and the older ones may be anything
        }
        let mut moves = Vec::new();
        let mut new = 0.0; // how much of the difference is in new things
        let mut difference = 0.0;
        let mut intra = 0;
        if !key && changed > 0 {
            if changed > 6 {
                moves = self.finder.moves(&self.marks[0], &self.marks[1], cols * 16, |x, y| unsafe { job.all() }[y * cols + x].changed);
            }
            job.last = last;
            each_row(&job, 1 + changed / CODE, &|_, row| unsafe { look_row(&job, &moves, row) });
            reachable(unsafe { job.all() }, cols, rows);
            for block in unsafe { job.all() }.iter().filter(|block| block.changed) {
                difference += block.distance as f64;
                intra += block.intra as usize;
                new += if block.intra { block.distance as f64 } else { 0.0 };
            }
        } else if key {
            difference = unsafe { detail(source.y, cols * 16, rows * 16) };
        }
        job.last = last;

        // How coarse: as good as fits into what the network can take now.
        // While much keeps changing, pictures that are all as big as they may be would queue up. So only a sudden change
        // may use all of it.
        let allowed = ((BURST - self.debt) * (1.0 - 0.65 * self.busy)).max(0.004) * speed;
        let kind = if key { 2 } else { (new > difference / 2.0) as usize };
        // Relative to a middle one, so that the rate stays about the same when the curve changes.
        let curve = self.curve[kind];
        let shape = move |q: usize| (AC_STEP[q] as f64 / 30.0).powf(-curve);
        let expected = |rate: f64, q: usize| if changed > 0 { rate * difference * shape(q) + 400.0 } else { 0.0 };
        let mut q = (GOOD..COARSEST).find(|&q| expected(self.rate[kind], q) <= allowed * if key { 1.0 } else { 0.85 }).unwrap_or(COARSEST);
        if plain {
            q = COARSEST;
        }

        // What is left goes to macroblocks that stand still and are not fine yet, going round. Something may change at
        // any moment, so this keeps some of what is allowed.
        let left = (allowed * 0.85 - expected(self.rate[kind], q)).min((BURST * 0.4 - self.debt) * speed).max(allowed * 0.05);
        let mut refined = 0;
        let mut step = 0;
        if !key {
            let blocks = unsafe { job.all() };
            // What gets touched over and over only gets better now and then.
            let now_and_then = self.count.is_multiple_of(16);
            let worse = |block: &Block, step: usize| {
                !block.changed && block.quality as usize > FINER[step] + FINER[step] / 4 && (now_and_then || !block.touched)
            };
            let waiting = |step: usize| blocks.iter().filter(|block| worse(block, step)).count() as f64;
            step = (0..3).find(|&step| waiting(step) * self.refining[step] > left * 0.3).unwrap_or(3);
            let most = (left / self.refining[step]).ceil() as usize;
            let mut at = self.refined_to;
            for _ in 0..all {
                if refined >= most {
                    break;
                }
                at = (at + 1) % all;
                let block = &mut blocks[at];
                if worse(block, step) {
                    block.refine = true;
                    refined += 1;
                }
            }
            self.refined_to = at;
            job.finer = FINER[step];
        }

        let mut probs;
        let mut size;
        let mut tries = 0;
        let mut before = None;
        let mut dropped = None;
        loop {
            job.q = q;
            job.steps = [Steps::new(q), Steps::new(job.finer)];
            done.iter().for_each(|row| row.0.store(0, Ordering::Relaxed));
            for i in 0..cols {
                *unsafe { job.above.at(i) } = [false; 9];
            }
            for i in 0..self.pool.size() {
                *unsafe { job.counts.at(i) } = [[0; 2]; 1056];
            }
            each_row(&job, if key { usize::MAX } else { 1 + (changed + refined + intra * 3) / CODE }, &|thread, row| unsafe { code_row(&job, thread, row) });
            let mut sum = [[0u32; 2]; 1056];
            for i in 0..self.pool.size() {
                for (sum, count) in sum.iter_mut().zip(unsafe { job.counts.at(i) }) {
                    sum[0] += count[0];
                    sum[1] += count[1];
                }
            }
            (probs, size) = choose(if key { &COEFF_DEFAULT } else { &self.probs }, &sum, unsafe {
                std::slice::from_raw_parts(job.tokens.0, rows)
            });
            if let Some((larger, count)) = dropped.take() {
                self.refining[step] = f64::clamp((larger - size) / count as f64, 20.0, 8000.0);
            }
            tries += 1;
            if let Some((larger, finer)) = before {
                let curve = f64::ln(larger / size) / f64::ln(AC_STEP[q] as f64 / AC_STEP[finer] as f64);
                self.curve[kind] += (curve.clamp(0.6, 3.0) - self.curve[kind]) * 0.7;
            }
            if size <= allowed * 1.4 || q == COARSEST || tries == 3 {
                break;
            }
            // Much bigger than expected, so once more: only the last step is repeated.
            for block in unsafe { job.all() } {
                block.stale |= block.differs;
                block.refine = false;
            }
            if refined > 0 {
                // Leaving this out may be enough. It also says what it takes, or the next pictures would fail like this one.
                dropped = Some((size, refined));
                refined = 0;
                tries = 0;
                continue;
            }
            let coarser = (AC_STEP[q] as f64 * (size / (allowed * 0.85)).powf(1.0 / self.curve[kind])).min(284.0);
            before = Some((size, q));
            q = (q + 1..COARSEST).find(|&q| AC_STEP[q] as f64 >= coarser).unwrap_or(COARSEST);
        }

        let level = if changed > 0 && !plain { smoothing(q) } else { 0 };
        if level > 0 {
            done.iter().for_each(|row| row.0.store(0, Ordering::Relaxed));
            each_row(&job, 1 + changed / CODE, &|_, row| unsafe { smooth_row(&job, Limits::new(level, key), row) });
        }
        let blocks = unsafe { job.all() };
        for i in 0..all {
            let touched = level > 0 && !blocks[i].changed
                && ((i % cols + 1 < cols && blocks[i + 1].changed) || (i + cols < all && blocks[i + cols].changed));
            blocks[i].touched = touched;
            blocks[i].differs |= level > 0 && blocks[i].changed;
            if touched {
                blocks[i].differs = true;
                blocks[i].after = blocks[i].after.max(TOUCHED);
            }
        }
        self.count += 1;

        // Learn from it. When only little was new, the rest says more about refining.
        let mut new_bits = 0.0;
        if changed > 0 && difference > 500.0 {
            new_bits = (size - refined as f64 * self.refining[step]).max(size * 0.3);
            let each = new_bits / difference;
            if let Some((other, other_q)) = self.seen[kind].replace((each, q)) {
                let (steps, sizes) = (f64::ln(AC_STEP[q] as f64 / AC_STEP[other_q] as f64), f64::ln(other / each));
                if tries == 1 && steps.abs() > 0.1 && (sizes / steps) > 0.0 {
                    self.curve[kind] += ((sizes / steps).clamp(0.6, 3.0) - self.curve[kind]) * 0.3;
                }
            }
            let rate = (each / shape(q)).clamp(0.005, 10.0);
            self.rate[kind] += (rate - self.rate[kind]) * if tries > 1 { 0.8 } else { 0.4 };
        } else if refined > 20 && changed == 0 {
            self.refining[step] += ((size / refined as f64).clamp(20.0, 8000.0) - self.refining[step]) * 0.5;
        }

        // The stream: one part with the decisions, and up to eight with the pixels.
        let parts = if size < 20_000.0 { 0 } else if size < 80_000.0 { 1 } else if size < 250_000.0 { 2 } else { 3 }.min(rows.ilog2() as usize);
        let flat: [u8; 1056 + 256] = std::array::from_fn(|i| if i < 1056 { probs[i / 264][i / 33 % 8][i / 11 % 3][i % 11] } else { (i - 1056) as u8 });
        let packed = Shared::new(&mut self.parts);
        let next = AtomicUsize::new(0);
        let tokens = &self.tokens;
        let work = |_: usize| loop {
            let part = next.fetch_add(1, Ordering::Relaxed);
            if part >= 1 << parts {
                return;
            }
            // Safety: each part is only given to one thread
            let to = unsafe { packed.at(part) };
            let mut buffer = std::mem::take(to);
            buffer.clear();
            let mut writer = Writer::new(buffer);
            for row in (part..rows).step_by(1 << parts) {
                unsafe { pack(&mut writer, &tokens[row], &flat) };
            }
            *to = writer.finish();
        };
        self.pool.run(1 + (size / PACK) as usize, &work);
        let first = self.decisions(key, q, (refined > 0).then_some(job.finer), level, parts as u32, &probs);
        if first.len() >= 1 << 19 || self.parts[..(1 << parts) - 1].iter().any(|part| part.len() >= 1 << 24) {
            return None;
        }
        self.probs = probs;

        self.out.clear();
        let tag = (first.len() as u32) << 5 | 1 << 4 | !key as u32;
        self.out.extend_from_slice(&tag.to_le_bytes()[..3]);
        if key {
            self.out.extend_from_slice(&[0x9D, 0x01, 0x2A]);
            self.out.extend_from_slice(&(self.width as u16).to_le_bytes());
            self.out.extend_from_slice(&(self.height as u16).to_le_bytes());
        }
        self.out.extend_from_slice(&first);
        for part in &self.parts[..(1 << parts) - 1] {
            self.out.extend_from_slice(&(part.len() as u32).to_le_bytes()[..3]);
        }
        for part in &self.parts[..1 << parts] {
            self.out.extend_from_slice(part);
        }
        for block in &mut self.blocks {
            block.quality = block.after;
        }
        self.debt += self.out.len() as f64 * 8.0 / speed;
        self.busy += ((new_bits / speed / since.max(0.002)).min(1.0) - self.busy) * 0.25;
        self.last_q = q;
        self.started = true;
        Some(key)
    }

    /// The first part (section 19.2): the header, and what was decided for each macroblock.
    fn decisions(&mut self, key: bool, q: usize, finer: Option<usize>, level: u8, parts: u32, probs: &Probabilities) -> Vec<u8> {
        let mut w = Writer::new(Vec::with_capacity(4096));
        if key {
            w.number(0, 2); // the usual colours, and values may need cutting off
            self.ymode = [112, 86, 140, 37];
            self.uvmode = [162, 101, 204];
        }
        // Segments: 0 is what changed, and 1 what stands still. Without smoothing, 1 is only what gets better.
        let second = |block: &Block| if level > 0 { !block.changed } else { block.refine };
        let mut segments = [0u32; 2];
        self.blocks.iter().for_each(|block| segments[second(block) as usize] += 1);
        let split = segments[1] > 0;
        w.flag(split);
        if split {
            let finer = finer.unwrap_or(q);
            w.number(0b11, 2);
            w.flag(true); // not as a difference
            for q in [q, finer, q, q] {
                w.flag(true);
                w.number(q as u32, 7);
                w.flag(false);
            }
            for level in [level, 0, level, level] {
                w.flag(true);
                w.number(level as u32, 6);
                w.flag(false);
            }
            w.flag(false); // never one of the last two
            w.flag(true);
            w.number(fair(segments) as u32, 8);
            w.flag(false);
        }
        w.flag(false); // the better one of two filters
        w.number(level as u32, 6);
        w.number(0, 3 + 1);
        w.number(parts, 2);
        w.number(q as u32, 7);
        w.number(0, 5);
        if !key {
            w.number(0, 1 + 1 + 2 + 2 + 1 + 1); // leave the other two pictures as they are
        }
        w.flag(true); // the probabilities stay for the next picture
        if !key {
            w.flag(true); // and so does this one
        }
        let old = if key { &COEFF_DEFAULT } else { &*self.probs };
        for i in 0..1056 {
            let [a, b, c, d] = [i / 264, i / 33 % 8, i / 11 % 3, i % 11];
            let new = probs[a][b][c][d] != old[a][b][c][d];
            w.put(new, COEFF_UPDATE[a][b][c][d]);
            if new {
                w.number(probs[a][b][c][d] as u32, 8);
            }
        }
        let empty = self.blocks.iter().filter(|block| block.skip).count() as u32;
        let full = self.blocks.len() as u32 - empty;
        let skip = fair([full, empty]);
        w.flag(true);
        w.number(skip as u32, 8);
        let mut inter = 0;
        if !key {
            let intra = self.blocks.iter().filter(|block| block.intra).count() as u32;
            inter = fair([intra, self.blocks.len() as u32 - intra]);
            w.number(inter as u32, 8);
            w.number(255, 8); // always the last picture
            w.number(128, 8);
            let mut modes = [[0u32; 2]; 4];
            let mut colours = [[0u32; 2]; 3];
            for block in self.blocks.iter().filter(|block| block.intra) {
                for &(at, bit) in YMODES[block.mode as usize] {
                    modes[at][bit as usize] += 1;
                }
                for &(at, bit) in UVMODES[block.colour as usize] {
                    colours[at][bit as usize] += 1;
                }
            }
            let better = |old: &[u8], counts: &[[u32; 2]]| {
                let price = |probs: &dyn Fn(usize) -> u8| -> u64 {
                    counts.iter().enumerate().map(|(i, n)| n[0] as u64 * cost(false, probs(i)) as u64 + n[1] as u64 * cost(true, probs(i)) as u64).sum()
                };
                price(&|i| fair(counts[i])) + 8 * 256 * counts.len() as u64 <= price(&|i| old[i])
            };
            for (old, counts) in [(&mut self.ymode[..], &modes[..]), (&mut self.uvmode[..], &colours[..])] {
                let update = better(old, counts);
                w.flag(update);
                if update {
                    for (old, &counts) in old.iter_mut().zip(counts) {
                        *old = fair(counts);
                        w.number(*old as u32, 8);
                    }
                }
            }
            MV_UPDATE.iter().flatten().for_each(|&prob| w.put(false, prob));
        }
        for (i, block) in self.blocks.iter().enumerate() {
            if split {
                w.put(false, 255);
                w.put(second(block), fair(segments));
            }
            w.put(block.skip, skip);
            if key {
                for &(at, bit) in KEY_YMODES[block.mode as usize] {
                    w.put(bit, [145, 156, 163, 128][at]);
                }
                if block.mode == BLOCKWISE {
                    for n in 0..16 {
                        let above = if n > 3 { block.ways[n - 4] } else if i >= self.cols { way_like(&self.blocks[i - self.cols], n + 12) } else { 0 };
                        let left = if n % 4 > 0 { block.ways[n - 1] } else if i % self.cols > 0 { way_like(&self.blocks[i - 1], n + 3) } else { 0 };
                        let probs = &KF_BMODE[above as usize][left as usize];
                        WAYS[block.ways[n] as usize].iter().for_each(|&(at, bit)| w.put(bit, probs[at]));
                    }
                }
                UVMODES[block.colour as usize].iter().for_each(|&(at, bit)| w.put(bit, [142, 114, 183][at]));
                continue;
            }
            w.put(!block.intra, inter);
            if block.intra {
                YMODES[block.mode as usize].iter().for_each(|&(at, bit)| w.put(bit, self.ymode[at]));
                if block.mode == BLOCKWISE {
                    for way in block.ways {
                        WAYS[way as usize].iter().for_each(|&(at, bit)| w.put(bit, WAYS_BETWEEN[at]));
                    }
                }
                UVMODES[block.colour as usize].iter().for_each(|&(at, bit)| w.put(bit, self.uvmode[at]));
                continue;
            }
            w.put(false, 255); // hence the last picture
            let around = around(&self.blocks, self.cols, self.rows, i);
            let said = [(0, 0), around.nearest, around.near].iter().position(|&to| to == block.to);
            for (at, &prob) in around.probs[..3].iter().enumerate() {
                let here = said == Some(at);
                w.put(!here, prob);
                if here {
                    break;
                }
            }
            if said.is_none() {
                w.put(false, around.probs[3]);
                distance_to(&mut w, (block.to.1 - around.best.1) as i32 * 4, &MV_DEFAULT[0]);
                distance_to(&mut w, (block.to.0 - around.best.0) as i32 * 4, &MV_DEFAULT[1]);
            }
        }
        w.finish()
    }
}

const YMODES: [&[(usize, bool)]; 5] = [&[(0, false)], &[(0, true), (1, false), (2, false)], &[(0, true), (1, false), (2, true)],
                                      &[(0, true), (1, true), (3, false)], &[(0, true), (1, true), (3, true)]];
const KEY_YMODES: [&[(usize, bool)]; 5] = [&[(0, true), (1, false), (2, false)], &[(0, true), (1, false), (2, true)],
                                          &[(0, true), (1, true), (3, false)], &[(0, true), (1, true), (3, true)], &[(0, false)]];
const UVMODES: [&[(usize, bool)]; 4] = [&[(0, false)], &[(0, true), (1, false)], &[(0, true), (1, true), (2, false)],
                                       &[(0, true), (1, true), (2, true)]];

/// One direction of a distance (section 17), in quarters of a pixel.
fn distance_to(w: &mut Writer, value: i32, probs: &[u8; 19]) {
    let size = value.unsigned_abs();
    debug_assert!(size < 1024);
    w.put(size > 7, probs[0]);
    if size > 7 {
        for bit in [0, 1, 2, 9, 8, 7, 6, 5, 4] {
            w.put(size >> bit & 1 != 0, probs[9 + bit]);
        }
        if size > 15 {
            w.put(size >> 3 & 1 != 0, probs[9 + 3]);
        }
    } else {
        let (a, b, c) = (size >> 2 & 1, size >> 1 & 1, size & 1);
        w.put(a != 0, probs[2]);
        w.put(b != 0, probs[3 + 3 * a as usize]);
        w.put(c != 0, probs[4 + 3 * a as usize + b as usize]);
    }
    if size > 0 {
        w.put(value < 0, probs[1]);
    }
}

fn around(blocks: &[Block], cols: usize, rows: usize, i: usize) -> Around {
    let (col, row) = (i % cols, i / cols);
    let still = |i: usize| blocks[i].to == (0, 0) && !blocks[i].intra;
    if row > 0 && col > 0 && still(i - cols) && still(i - 1) && still(i - cols - 1) { // the usual case, so quickly
        return Around { nearest: (0, 0), near: (0, 0), best: (0, 0), probs: [MODE_CONTEXTS[5][0], MODE_CONTEXTS[0][1], MODE_CONTEXTS[0][2], MODE_CONTEXTS[0][3]] };
    }
    let mut moves = [(0, 0); 4];
    let mut counts = [0usize; 4];
    let mut last = 0;
    let near = [(row > 0).then(|| i - cols), (col > 0).then(|| i - 1), (row > 0 && col > 0).then(|| i - cols - 1)];
    for (at, weight) in near.into_iter().zip([2, 2, 1]) {
        let Some(block) = at.map(|at| &blocks[at]).filter(|block| !block.intra) else { continue };
        if block.to == (0, 0) {
            counts[0] += weight;
            continue;
        }
        if last == 0 || block.to != moves[last] {
            last += 1;
            moves[last] = block.to;
        }
        counts[last] += weight;
    }
    if counts[3] > 0 && moves[last] == moves[1] {
        counts[1] += 1;
    }
    counts[3] = 0; // never split
    if counts[2] > counts[1] {
        counts.swap(1, 2);
        moves.swap(1, 2);
    }
    if counts[1] >= counts[0] {
        moves[0] = moves[1];
    }
    let inside = |to: Move| {
        let limit = |value: i16, at: usize, all: usize| {
            (value as i32).clamp(-(at as i32 + 1) * 16, (all - at) as i32 * 16) as i16
        };
        (limit(to.0, col, cols), limit(to.1, row, rows))
    };
    Around {
        nearest: inside(moves[1]),
        near: inside(moves[2]),
        best: inside(moves[0]),
        probs: std::array::from_fn(|n| MODE_CONTEXTS[counts[n]][n]),
    }
}

/// How much there is in a picture: what differs from the pixels to the left, in every fourth line.
///
/// # Safety
/// The picture must have this size, and nobody may write to it.
unsafe fn detail(at: Pixels, width: usize, height: usize) -> f64 {
    let line = |y: usize| unsafe { std::slice::from_raw_parts(at.at.add(y * at.stride), width) };
    let sum = |line: &[u8]| line.iter().zip(&line[1..]).map(|(a, b)| a.abs_diff(*b) as u32).sum::<u32>();
    (0..height).step_by(4).map(|y| sum(line(y)) as f64 * 4.0).sum()
}

/// Two distances in a row may be too far apart to say. That is rare: such a macroblock stays where it was.
fn reachable(blocks: &mut [Block], cols: usize, rows: usize) {
    if blocks.iter().all(|block| (block.to.0 as i32).abs().max((block.to.1 as i32).abs()) <= FARTHEST / 2) {
        return;
    }
    for i in 0..blocks.len() {
        let to = blocks[i].to;
        if to == (0, 0) {
            continue;
        }
        let around = around(blocks, cols, rows, i);
        let far = |a: i16, b: i16| (a as i32 - b as i32).abs() > FARTHEST;
        if to != around.nearest && to != around.near && (far(to.0, around.best.0) || far(to.1, around.best.1)) {
            blocks[i].to = (0, 0);
        }
    }
}

/// Changes those probabilities that save more bits than telling them costs. Returns them, and the size in bits.
fn choose(old: &Probabilities, counts: &Counts, tokens: &[Vec<u16>]) -> (Box<Probabilities>, f64) {
    let mut probs = Box::new(*old);
    let mut bits = 0u64;
    let mut all = 0u64;
    for (i, &count) in counts.iter().enumerate() {
        if count == [0, 0] {
            continue;
        }
        let [a, b, c, d] = [i / 264, i / 33 % 8, i / 11 % 3, i % 11];
        let price = |prob: u8| count[0] as u64 * cost(false, prob) as u64 + count[1] as u64 * cost(true, prob) as u64;
        let (new, update) = (fair(count), COEFF_UPDATE[a][b][c][d]);
        let telling = (8 * 256 + cost(true, update)) as u64;
        let before = price(old[a][b][c][d]) + cost(false, update) as u64;
        if price(new) + telling < before {
            probs[a][b][c][d] = new;
            bits += price(new) + telling;
        } else {
            bits += before;
        }
        all += count[0] as u64 + count[1] as u64;
    }
    let fixed = tokens.iter().map(|row| row.len() as u64).sum::<u64>() - all;
    (probs, bits as f64 / 256.0 + fixed as f64 * 0.9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_that_stands_still_gets_sharp() {
        let (width, height) = (320, 192);
        let mut seed = 1u32;
        let y: Vec<u8> = std::iter::repeat_with(|| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 24) as u8 }).take(width * height).collect();
        let uv = vec![128; width * height / 2];
        let mut encoder = Encoder::new(width, height, 1);
        for i in 0..400 {
            encoder.encode(Source::Nv12 { y: &y, y_stride: width, uv: &uv, uv_stride: width }, false, 5e5, i as f64 / 30.0);
        }
        let away: u64 = y.iter().zip(encoder.picture()).map(|(a, b)| a.abs_diff(*b) as u64).sum();
        assert!(away < 4 * y.len() as u64, "{}", away / y.len() as u64);
    }
}

//! What happens to the pixels of one macroblock (16x16, with 8x8 of each colour): prediction (sections 12 and 18), the
//! transforms (section 14) and how far two blocks are apart. Loops run over all blocks at once, so that the compiler
//! can use wide registers: `values[position in the 4x4 block][block]`.
//!
//! Pixels come as raw pointers: several threads work on different macroblocks of the same picture.

/// `at` points to the first pixel, and rows are `stride` apart.
#[derive(Clone, Copy)]
pub struct Pixels {
    pub at: *mut u8,
    pub stride: usize,
}

impl Pixels {
    /// # Safety
    /// The result has to be inside the picture whenever it is used.
    #[inline(always)]
    pub unsafe fn to(self, x: usize, y: usize) -> Self {
        Self { at: unsafe { self.at.add(y * self.stride + x) }, stride: self.stride }
    }

    #[inline(always)]
    unsafe fn row<const N: usize>(self, y: usize) -> [u8; N] {
        unsafe { self.at.add(y * self.stride).cast::<[u8; N]>().read_unaligned() }
    }

    #[inline(always)]
    unsafe fn set_row<const N: usize>(self, y: usize, row: [u8; N]) {
        unsafe { self.at.add(y * self.stride).cast::<[u8; N]>().write_unaligned(row) }
    }
}

/// # Safety
/// N x N pixels at both must be inside their pictures. The same goes for everything below.
#[inline(always)]
pub unsafe fn copy<const N: usize>(from: Pixels, to: Pixels) {
    for y in 0..N {
        unsafe { to.set_row::<N>(y, from.row(y)) }
    }
}

#[inline(always)]
pub unsafe fn same<const N: usize>(a: Pixels, b: Pixels) -> bool {
    let mut other = [0; N]; // no early end: that costs more than it saves
    for y in 0..N {
        let (a, b): ([u8; N], [u8; N]) = unsafe { (a.row(y), b.row(y)) };
        for x in 0..N {
            other[x] |= a[x] ^ b[x];
        }
    }
    other == [0; N]
}

/// Sum of the absolute differences.
#[inline(always)]
pub unsafe fn distance<const N: usize>(a: Pixels, b: Pixels) -> u32 {
    let mut sum = 0;
    for y in 0..N {
        let (a, b): ([u8; N], [u8; N]) = unsafe { (a.row(y), b.row(y)) };
        for x in 0..N {
            sum += a[x].abs_diff(b[x]) as u32;
        }
    }
    sum
}

/// Like that, but gives up once it is no better than `limit`.
#[inline(always)]
pub unsafe fn distance_below(a: Pixels, b: Pixels, limit: u32) -> u32 {
    let mut sum = 0;
    for y in [0, 4, 8, 12] {
        for line in y..y + 4 {
            let (a, b): ([u8; 16], [u8; 16]) = unsafe { (a.row(line), b.row(line)) };
            for x in 0..16 {
                sum += a[x].abs_diff(b[x]) as u32;
            }
        }
        if sum >= limit {
            break;
        }
    }
    sum
}

/// A value for each position in a 4x4 block and for each of N blocks. 16 bits are enough: differences are at most 255,
/// and the transforms make them 8 times as large, or 16 times on the way.
pub type Blocks<const N: usize> = [[i16; N]; 16];

/// Four rows of 16 pixels, sorted by where they are in their 4x4 block: `[place][block]`.
#[inline(always)]
fn deal(rows: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
    #[cfg(target_arch = "x86_64")]
    if cfg!(target_feature = "ssse3") || std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { wide::deal(rows) };
    }
    std::array::from_fn(|place| std::array::from_fn(|n| rows[n / 4][n % 4 * 4 + place]))
}

/// The opposite.
#[inline(always)]
fn collect(places: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
    #[cfg(target_arch = "x86_64")]
    if cfg!(target_feature = "ssse3") || std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { wide::collect(places) };
    }
    std::array::from_fn(|row| std::array::from_fn(|x| places[x % 4][row * 4 + x / 4]))
}

/// The same for newer processors: compilers do not find these.
#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;
    use std::mem::transmute;

    #[inline]
    #[target_feature(enable = "ssse3")]
    fn places() -> __m128i {
        _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    fn turn([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
        let (low, high) = ([_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d)], [_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d)]);
        [_mm_unpacklo_epi64(low[0], low[1]), _mm_unpackhi_epi64(low[0], low[1]), _mm_unpacklo_epi64(high[0], high[1]), _mm_unpackhi_epi64(high[0], high[1])]
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    pub fn deal(rows: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
        // Safety: any bytes are fine for both
        let [a, b, c, d]: [__m128i; 4] = unsafe { transmute(rows) };
        let sorted = turn([_mm_shuffle_epi8(a, places()), _mm_shuffle_epi8(b, places()), _mm_shuffle_epi8(c, places()), _mm_shuffle_epi8(d, places())]);
        unsafe { transmute(sorted) }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    pub fn collect(sorted: [[u8; 16]; 4]) -> [[u8; 16]; 4] {
        // Safety: as above
        let [a, b, c, d] = turn(unsafe { transmute::<[[u8; 16]; 4], [__m128i; 4]>(sorted) });
        unsafe { transmute([_mm_shuffle_epi8(a, places()), _mm_shuffle_epi8(b, places()), _mm_shuffle_epi8(c, places()), _mm_shuffle_epi8(d, places())]) }
    }
}

/// Rows `line`, `line + 4`, and so on. Of the colours there are half as many, so u comes first, then v, then nothing.
#[inline(always)]
unsafe fn every_fourth(from: &[Pixels], line: usize) -> [[u8; 16]; 4] {
    unsafe {
        match from {
            [y] => std::array::from_fn(|i| y.row(line + 4 * i)),
            _ => {
                let mut rows = [[0; 16]; 4];
                for (row, colour) in rows.iter_mut().zip(from) {
                    row[..8].copy_from_slice(&colour.row::<8>(line));
                    row[8..].copy_from_slice(&colour.row::<8>(line + 4));
                }
                rows
            }
        }
    }
}

/// All rows of a macroblock, sorted like that: `[position in the 4x4 block][block]`.
#[inline(always)]
unsafe fn sorted(from: &[Pixels]) -> [[u8; 16]; 16] {
    let mut all = [[0; 16]; 16];
    for (line, places) in all.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *places = deal(unsafe { every_fourth(from, line) });
    }
    all
}

/// The differences of two pictures of a macroblock: of the brightness, which is 16 blocks, or of both colours, 4 each.
#[inline(always)]
pub unsafe fn difference(a: &[Pixels], b: &[Pixels], out: &mut Blocks<16>) {
    let (a, b) = unsafe { (sorted(a), sorted(b)) };
    // One long loop, here and below: compilers make better code for it than for short ones.
    for ((out, a), b) in out.as_flattened_mut().iter_mut().zip(a.as_flattened()).zip(b.as_flattened()) {
        *out = *a as i16 - *b as i16;
    }
}

/// Adds what the transform gave back to the prediction.
#[inline(always)]
pub unsafe fn add(prediction: &[Pixels], values: &Blocks<16>, to: &[Pixels]) {
    let mut all = unsafe { sorted(prediction) };
    for (pixel, change) in all.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
        *pixel = (*pixel as i16 + change).clamp(0, 255) as u8;
    }
    for (line, &places) in all.as_chunks::<4>().0.iter().enumerate() {
        let rows = collect(places);
        unsafe {
            match to {
                [y] => (0..4).for_each(|i| y.set_row(line + 4 * i, rows[i])),
                _ => {
                    for (row, colour) in rows.iter().zip(to) {
                        colour.set_row::<8>(line, row[..8].try_into().unwrap());
                        colour.set_row::<8>(line + 4, row[8..].try_into().unwrap());
                    }
                }
            }
        }
    }
}

/// The opposite of `inverse`, as exact as whole numbers allow.
#[inline(always)]
pub fn forward<const N: usize>(v: &mut Blocks<N>) {
    // sqrt(2) times the cosine and sine of 22.5 degrees, in 1/4096
    const C: i32 = 5352;
    const S: i32 = 2217;
    for r in 0..4 {
        for n in 0..N {
            let [a, b, c, d] = [v[r * 4][n], v[r * 4 + 1][n], v[r * 4 + 2][n], v[r * 4 + 3][n]];
            let (outer, inner, far, near) = (a + d, b + c, a - d, b - c);
            v[r * 4][n] = (outer + inner) * 8;
            v[r * 4 + 1][n] = ((far as i32 * C + near as i32 * S + 256) >> 9) as i16;
            v[r * 4 + 2][n] = (outer - inner) * 8;
            v[r * 4 + 3][n] = ((far as i32 * S - near as i32 * C + 256) >> 9) as i16;
        }
    }
    for c in 0..4 {
        for n in 0..N {
            let [a, b, x, d] = [v[c][n], v[c + 4][n], v[c + 8][n], v[c + 12][n]];
            let (outer, inner, far, near) = (a + d, b + x, a - d, b - x);
            v[c][n] = (outer + inner + 7) >> 4; // at most 4 * 4 * 255 * 8 + 7, which just fits
            v[c + 4][n] = ((far as i32 * C + near as i32 * S + (1 << 15)) >> 16) as i16;
            v[c + 8][n] = (outer - inner + 7) >> 4;
            v[c + 12][n] = ((far as i32 * S - near as i32 * C + (1 << 15)) >> 16) as i16;
        }
    }
}

/// Section 14.3, to the bit: the guest does the same.
#[inline(always)]
pub fn inverse<const N: usize>(v: &mut Blocks<N>) {
    #[inline(always)]
    fn turn([a, b, c, d]: [i16; 4]) -> [i16; 4] {
        // the larger one is 35468 / 65536, which has to become negative to fit
        let small = |x: i16| ((x as i32 * 20091) >> 16) as i16;
        let large = |x: i16| ((x as i32 * (35468 - 65536)) >> 16) as i16 + x;
        let (even, odd) = (a + c, a - c);
        let low = large(b) - (d + small(d));
        let high = (b + small(b)) + large(d);
        [even + high, odd + low, odd - low, even - high]
    }
    for c in 0..4 {
        for n in 0..N {
            let out = turn([v[c][n], v[c + 4][n], v[c + 8][n], v[c + 12][n]]);
            for i in 0..4 {
                v[c + 4 * i][n] = out[i];
            }
        }
    }
    for r in 0..4 {
        for n in 0..N {
            let out = turn([v[r * 4][n], v[r * 4 + 1][n], v[r * 4 + 2][n], v[r * 4 + 3][n]]);
            for i in 0..4 {
                v[r * 4 + i][n] = (out[i] + 4) >> 3;
            }
        }
    }
}

/// The first values of the 16 blocks go through a transform of their own.
#[inline(always)]
pub fn forward_y2(dc: &[i16; 16]) -> [i16; 16] {
    let mut v = dc.map(i32::from);
    for step in [[1, 4], [4, 1]] {
        for i in 0..4 {
            let at = |n: usize| i * step[1] + n * step[0];
            let [a, b, c, d] = [v[at(0)], v[at(1)], v[at(2)], v[at(3)]];
            v[at(0)] = a + b + c + d;
            v[at(1)] = a + b - c - d;
            v[at(2)] = a - b - c + d;
            v[at(3)] = a - b + c - d;
        }
    }
    v.map(|x| ((x + (x > 0) as i32) >> 1) as i16)
}

/// Section 14.3, to the bit.
#[inline(always)]
pub fn inverse_y2(levels: &[i16; 16]) -> [i16; 16] {
    let mut v = levels.map(i32::from);
    for (step, round) in [([4, 1], 0), ([1, 4], 3)] {
        for i in 0..4 {
            let at = |n: usize| i * step[1] + n * step[0];
            let (a, b) = (v[at(0)] + v[at(3)], v[at(1)] + v[at(2)]);
            let (c, d) = (v[at(1)] - v[at(2)], v[at(0)] - v[at(3)]);
            let shift = if round > 0 { 3 } else { 0 };
            v[at(0)] = (a + b + round) >> shift;
            v[at(1)] = (c + d + round) >> shift;
            v[at(2)] = (a - b + round) >> shift;
            v[at(3)] = (d - c + round) >> shift;
        }
    }
    v.map(|x| x as i16)
}

/// The ways to predict a square from the pixels around it.
pub const DC: u8 = 0;
pub const VERTICAL: u8 = 1;
pub const HORIZONTAL: u8 = 2;
pub const TRUE_MOTION: u8 = 3;
/// Every 4x4 pixels in a way of their own.
pub const BLOCKWISE: u8 = 4;

/// The pixels above and to the left. Outside of the picture they are 127 and 129.
pub struct Edges<const N: usize> {
    pub above: [u8; N],
    pub left: [u8; N],
    pub corner: u8,
    pub has: [bool; 2],
}

#[inline(always)]
pub unsafe fn edges<const N: usize>(at: Pixels, has_above: bool, has_left: bool) -> Edges<N> {
    unsafe {
        let before = |n: usize| *at.at.sub(1).add(n * at.stride);
        Edges {
            above: if has_above { at.at.sub(at.stride).cast::<[u8; N]>().read_unaligned() } else { [127; N] },
            left: if has_left { std::array::from_fn(before) } else { [129; N] },
            corner: match (has_above, has_left) {
                (true, true) => *at.at.sub(1 + at.stride),
                (true, false) => 129,
                _ => 127,
            },
            has: [has_above, has_left],
        }
    }
}

#[inline(always)]
pub fn predict<const N: usize>(mode: u8, from: &Edges<N>, out: &mut [[u8; N]; N]) {
    match mode {
        DC => {
            let sum = |side: &[u8; N]| side.iter().map(|&p| p as usize).sum::<usize>();
            let value = match from.has {
                [true, true] => (sum(&from.above) + sum(&from.left) + N) / (2 * N),
                [true, false] => (sum(&from.above) + N / 2) / N,
                [false, true] => (sum(&from.left) + N / 2) / N,
                _ => 128,
            };
            *out = [[value as u8; N]; N];
        }
        VERTICAL => *out = [from.above; N],
        HORIZONTAL => *out = from.left.map(|p| [p; N]),
        _ => {
            for y in 0..N {
                let change = from.left[y] as i16 - from.corner as i16;
                for x in 0..N {
                    out[y][x] = (from.above[x] as i16 + change).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// The ten ways for 4x4 pixels. `e` is the edge from the lower left over the corner (4) to the upper right (12).
#[inline(always)]
pub fn predict4(mode: u8, e: &[u8; 13]) -> [u8; 16] {
    let two = |i: usize| ((e[i] as u16 + e[i + 1] as u16 + 1) >> 1) as u8;
    let three = |i: usize| ((e[i - 1] as u16 + 2 * e[i] as u16 + e[i + 1] as u16 + 2) >> 2) as u8;
    let wide = |a: u8, b: u8, c: u8| ((a as u16 + 2 * b as u16 + c as u16 + 2) >> 2) as u8;
    let mut out = [0; 16];
    match mode {
        0 => {
            let sum: u16 = (0..4).map(|i| e[i] as u16 + e[5 + i] as u16).sum();
            out = [((sum + 4) >> 3) as u8; 16];
        }
        1 => (0..16).for_each(|i| out[i] = (e[3 - i / 4] as i16 + e[5 + i % 4] as i16 - e[4] as i16).clamp(0, 255) as u8),
        2 => (0..16).for_each(|i| out[i] = three(5 + i % 4)),
        3 => {
            let rows = [three(3), three(2), three(1), wide(e[1], e[0], e[0])];
            (0..16).for_each(|i| out[i] = rows[i / 4]);
        }
        4 => (0..16).for_each(|i| {
            let n = i / 4 + i % 4;
            out[i] = if n == 6 { wide(e[11], e[12], e[12]) } else { three(6 + n) };
        }),
        5 => (0..16).for_each(|i| out[i] = three(4 + i % 4 - i / 4)),
        6 => {
            let (a, b) = ([two(4), two(5), two(6), two(7)], [three(4), three(5), three(6), three(7)]);
            out = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], three(3), a[0], a[1], a[2], three(2), b[0], b[1], b[2]];
        }
        7 => {
            let (a, b) = ([two(5), two(6), two(7), two(8)], [three(6), three(7), three(8), three(9)]);
            out = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], a[1], a[2], a[3], three(10), b[1], b[2], b[3], three(11)];
        }
        8 => {
            let (a, b) = ([two(3), two(2), two(1), two(0)], [three(4), three(3), three(2), three(1)]);
            out = [a[0], b[0], three(5), three(6), a[1], b[1], a[0], b[0], a[2], b[2], a[1], b[1], a[3], b[3], a[2], b[2]];
        }
        _ => {
            let (a, last) = ([two(2), two(1), two(0)], e[0]);
            let b = [three(2), three(1), wide(e[1], e[0], e[0])];
            out = [a[0], b[0], a[1], b[1], a[1], b[1], a[2], b[2], a[2], b[2], last, last, last, last, last, last];
        }
    }
    out
}

/// The 8x8 pixels of a colour from where they were before, in halves of a pixel (section 18). The luma always moves by
/// whole pixels, which text needs, so nothing else comes up here.
#[inline(always)]
pub unsafe fn moved(from: Pixels, size: (usize, usize), x: i32, y: i32, out: &mut [[u8; 8]; 8]) {
    let (left, top, half_x, half_y) = (x >> 1, y >> 1, x & 1 != 0, y & 1 != 0);
    let (width, height) = (size.0 as i32, size.1 as i32);
    let mut near = [[0u8; 13]; 13]; // two more pixels before and three more after
    if left >= 2 && top >= 2 && left + 11 <= width && top + 11 <= height {
        for (i, row) in near.iter_mut().enumerate() {
            *row = unsafe { from.to(left as usize - 2, top as usize - 2).row(i) };
        }
    } else {
        for (i, row) in near.iter_mut().enumerate() {
            for (j, pixel) in row.iter_mut().enumerate() {
                let (x, y) = ((left - 2 + j as i32).clamp(0, width - 1), (top - 2 + i as i32).clamp(0, height - 1));
                *pixel = unsafe { *from.to(x as usize, y as usize).at };
            }
        }
    }
    #[inline(always)]
    fn between(p: [u8; 6]) -> u8 {
        let [a, b, c, d, e, f] = p.map(i32::from);
        ((3 * (a + f) - 16 * (b + e) + 77 * (c + d) + 64) >> 7).clamp(0, 255) as u8
    }
    let mut rows = [[0u8; 8]; 13];
    for (row, near) in rows.iter_mut().zip(&near) {
        for i in 0..8 {
            row[i] = if half_x { between([near[i], near[i + 1], near[i + 2], near[i + 3], near[i + 4], near[i + 5]]) } else { near[i + 2] };
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let of = |n: usize| rows[y + n][x];
            out[y][x] = if half_y { between([of(0), of(1), of(2), of(3), of(4), of(5)]) } else { of(2) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_and_back() {
        let rows: [[u8; 16]; 4] = std::array::from_fn(|y| std::array::from_fn(|x| (y * 16 + x) as u8));
        let places = deal(rows);
        assert_eq!((places[0][..5].to_vec(), places[3][15]), (vec![0, 4, 8, 12, 16], 63));
        assert_eq!(collect(places), rows);
    }

    #[test]
    fn transforms_undo_each_other() {
        let mut seed = 7u32;
        for range in [1, 20, 254, 255] {
            for _ in 0..500 {
                let before: Blocks<16> = std::array::from_fn(|_| {
                    std::array::from_fn(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let value = (seed >> 17) as i16 % (2 * range + 1) - range;
                        if range == 255 { value.signum() * 255 } else { value } // the largest there can be
                    })
                });
                let mut v = before;
                forward(&mut v);
                let dc = v[0];
                let back = inverse_y2(&forward_y2(&dc));
                assert!(dc.iter().zip(back).all(|(a, b)| (a - b).abs() <= 1), "{dc:?} {back:?}");
                inverse(&mut v);
                assert!(before.iter().flatten().zip(v.iter().flatten()).all(|(a, b)| (a - b).abs() <= 2));
            }
        }
    }
}

//! A picture as the format has it: brightness, and two colours at half the size, in whole macroblocks.
use super::block::Pixels;

pub struct Picture {
    data: Vec<u8>,
    /// Of the brightness. Both are multiples of 16.
    pub width: usize,
    pub height: usize,
}

impl Picture {
    pub fn new(cols: usize, rows: usize) -> Self {
        Self { data: vec![0; cols * rows * 384], width: cols * 16, height: rows * 16 }
    }

    /// Several threads write to different macroblocks, so this hands out pointers.
    pub fn planes(&mut self) -> Planes {
        let (at, size) = (self.data.as_mut_ptr(), self.width * self.height);
        let half = self.width / 2;
        // Safety: these are the starts of the three parts of `data`
        unsafe {
            Planes {
                y: Pixels { at, stride: self.width },
                u: Pixels { at: at.add(size), stride: half },
                v: Pixels { at: at.add(size + size / 4), stride: half },
            }
        }
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

#[derive(Clone, Copy)]
pub struct Planes {
    pub y: Pixels,
    pub u: Pixels,
    pub v: Pixels,
}
// Safety: whoever uses the pointers makes sure that no two threads write to the same place
unsafe impl Send for Planes {}
unsafe impl Sync for Planes {}

impl Planes {
    /// # Safety
    /// The macroblock must be in the picture.
    #[inline(always)]
    pub unsafe fn block(self, col: usize, row: usize) -> Self {
        unsafe { Self { y: self.y.to(col * 16, row * 16), u: self.u.to(col * 8, row * 8), v: self.v.to(col * 8, row * 8) } }
    }
}

/// What comes in: four bytes for each pixel (blue, green, red, nothing), or NV12.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Bgrx { data: &'a [u8], stride: usize },
    Nv12 { y: &'a [u8], y_stride: usize, uv: &'a [u8], uv_stride: usize },
}

impl Source<'_> {
    pub fn fits(&self, width: usize, height: usize) -> bool {
        let enough = |data: &[u8], stride: usize, bytes: usize, rows: usize| {
            stride >= bytes && (rows - 1).checked_mul(stride).and_then(|n| n.checked_add(bytes)).is_some_and(|n| data.len() >= n)
        };
        match *self {
            Source::Bgrx { data, stride } => enough(data, stride, width * 4, height),
            Source::Nv12 { y, y_stride, uv, uv_stride } => {
                enough(y, y_stride, width, height) && enough(uv, uv_stride, width.div_ceil(2) * 2, height.div_ceil(2))
            }
        }
    }

    /// Fills one row of macroblocks. What is beyond the edge of the picture repeats its last pixel.
    ///
    /// # Safety
    /// No other thread may use this row, and `fits` must have said yes.
    #[inline(always)]
    pub unsafe fn take(&self, (width, height): (usize, usize), to: Planes, row: usize) {
        let full = to.y.stride;
        let line = |at: Pixels, y: usize, length: usize| unsafe { std::slice::from_raw_parts_mut(at.at.add(y * at.stride), length) };
        match *self {
            Source::Bgrx { data, stride } => {
                for y in 0..16 {
                    let from = &data[(row * 16 + y).min(height - 1) * stride..][..width * 4];
                    let out = line(to.y, row * 16 + y, full);
                    brightness(from, &mut out[..width]);
                    let last = out[width - 1];
                    out[width..].fill(last);
                }
                for y in 0..8 {
                    let line_of = |n: usize| &data[(row * 16 + n).min(height - 1) * stride..][..width * 4];
                    let (u, v) = (line(to.u, row * 8 + y, full / 2), line(to.v, row * 8 + y, full / 2));
                    let whole = width / 2;
                    let (above, below) = (line_of(y * 2), line_of(y * 2 + 1));
                    colour(above, below, &mut u[..whole], &mut v[..whole]);
                    if width % 2 == 1 {
                        let twice = |line: &[u8]| -> [u8; 8] { std::array::from_fn(|i| line[(width - 1) * 4 + i % 4]) };
                        colour(&twice(above), &twice(below), &mut u[whole..whole + 1], &mut v[whole..whole + 1]);
                    }
                    let real = width.div_ceil(2);
                    let (last_u, last_v) = (u[real - 1], v[real - 1]);
                    u[real..].fill(last_u);
                    v[real..].fill(last_v);
                }
            }
            Source::Nv12 { y: bright, y_stride, uv, uv_stride } => {
                for y in 0..16 {
                    let out = line(to.y, row * 16 + y, full);
                    out[..width].copy_from_slice(&bright[(row * 16 + y).min(height - 1) * y_stride..][..width]);
                    let last = out[width - 1];
                    out[width..].fill(last);
                }
                let (real, rows) = (width.div_ceil(2), height.div_ceil(2));
                for y in 0..8 {
                    let from = &uv[(row * 8 + y).min(rows - 1) * uv_stride..][..real * 2];
                    let (u, v) = (line(to.u, row * 8 + y, full / 2), line(to.v, row * 8 + y, full / 2));
                    for ((pair, u), v) in from.as_chunks::<2>().0.iter().zip(&mut u[..real]).zip(&mut v[..real]) {
                        [*u, *v] = *pair;
                    }
                    let (last_u, last_v) = (u[real - 1], v[real - 1]);
                    u[real..].fill(last_u);
                    v[real..].fill(last_v);
                }
            }
        }
    }
}

/// The colours of standard television (BT.601), which the format prescribes.
#[inline(always)]
fn brightness(from: &[u8], to: &mut [u8]) {
    let one = |pixel: u32| {
        let blue_red = (pixel & 0xFF00FF).wrapping_mul(66 | 25 << 16) >> 16; // both at once: 25 * blue + 66 * red
        ((blue_red + (pixel >> 8 & 255) * 129 + 4224) >> 8) as u8
    };
    let done = wide::brightness(from, to);
    let (from, to) = (&from[done * 4..], &mut to[done..]);
    let (from, rest) = from.as_chunks::<64>();
    let (to, to_rest) = to.as_chunks_mut::<16>();
    for (from, to) in from.iter().zip(to) {
        let from: &[[u8; 4]; 16] = from.as_chunks().0.try_into().unwrap();
        *to = from.map(|pixel| one(u32::from_le_bytes(pixel)));
    }
    for (from, to) in rest.as_chunks::<4>().0.iter().zip(to_rest) {
        *to = one(u32::from_le_bytes(*from));
    }
}

#[inline(always)]
fn colour(above: &[u8], below: &[u8], u: &mut [u8], v: &mut [u8]) {
    let mut done = wide::colour(above, below, u, v);
    colours::<16, 8>(&above[done * 8..], &below[done * 8..], &mut u[done..], &mut v[done..]);
    done = u.len() / 8 * 8;
    colours::<2, 1>(&above[done * 8..], &below[done * 8..], &mut u[done..], &mut v[done..]);
}

/// Each colour is the mean of four pixels. TWICE is 2 * N.
#[inline(always)]
fn colours<const TWICE: usize, const N: usize>(above: &[u8], below: &[u8], u: &mut [u8], v: &mut [u8]) {
    let (above, below) = (above.as_chunks::<4>().0.as_chunks::<TWICE>().0, below.as_chunks::<4>().0.as_chunks::<TWICE>().0);
    for (((a, b), u), v) in above.iter().zip(below).zip(u.as_chunks_mut::<N>().0).zip(v.as_chunks_mut::<N>().0) {
        let (a, b) = (a.map(u32::from_le_bytes), b.map(u32::from_le_bytes));
        for i in 0..N {
            let four = [a[2 * i], a[2 * i + 1], b[2 * i], b[2 * i + 1]];
            let ends = four[0] & 0xFF00FF;
            let ends = ends + (four[1] & 0xFF00FF) + (four[2] & 0xFF00FF) + (four[3] & 0xFF00FF) + 0x20002;
            let green = (four[0] >> 8 & 255) + (four[1] >> 8 & 255) + (four[2] >> 8 & 255) + (four[3] >> 8 & 255) + 2;
            let (blue, green, red) = ((ends >> 2 & 255) as i32, (green >> 2) as i32, (ends >> 18) as i32);
            u[i] = ((112 * blue - 74 * green - 38 * red + 32896) >> 8) as u8;
            v[i] = ((112 * red - 94 * green - 18 * blue + 32896) >> 8) as u8;
        }
    }
}

/// The same for processors with AVX2, to the bit: every picture goes through this, even if hardly anything changed.
/// Both return how many pixels they made.
#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::is_x86_feature_detected;
    use std::arch::x86_64::*;

    pub fn brightness(from: &[u8], to: &mut [u8]) -> usize {
        assert!(from.len() >= to.len() * 4);
        if !is_x86_feature_detected!("avx2") {
            return 0;
        }
        // Safety: the processor can do it, and there is enough at both
        unsafe { brightness_fast(from.as_ptr(), to) }
        to.len() / 32 * 32
    }

    #[target_feature(enable = "avx2")]
    unsafe fn brightness_fast(from: *const u8, to: &mut [u8]) {
        let (parts, half) = (_mm256_set1_epi32(25 | 129 << 8 | 66 << 16), _mm256_set1_epi8(-128));
        let more = _mm256_set1_epi16(4224 + 128 * (25 + 129 + 66)); // what taking half away left out
        for (n, to) in to.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            unsafe {
                let eight = |i: usize| {
                    let pixels = _mm256_loadu_si256(from.add(n * 128 + i * 32).cast());
                    _mm256_maddubs_epi16(parts, _mm256_xor_si256(pixels, half))
                };
                let sum = |a, b| _mm256_srli_epi16(_mm256_add_epi16(_mm256_hadd_epi16(a, b), more), 8);
                let mixed = _mm256_packus_epi16(sum(eight(0), eight(1)), sum(eight(2), eight(3)));
                _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm256_permutevar8x32_epi32(mixed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
            }
        }
    }

    pub fn colour(above: &[u8], below: &[u8], u: &mut [u8], v: &mut [u8]) -> usize {
        assert!(above.len() >= u.len() * 8 && below.len() >= u.len() * 8 && v.len() == u.len());
        if !is_x86_feature_detected!("avx2") {
            return 0;
        }
        // Safety: as above
        unsafe { colour_fast(above.as_ptr(), below.as_ptr(), u, v) }
        u.len() / 8 * 8
    }

    #[target_feature(enable = "avx2")]
    unsafe fn colour_fast(above: *const u8, below: *const u8, u: &mut [u8], v: &mut [u8]) {
        let pairs = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15));
        let parts = |blue: i64, green: i64, red: i64| _mm256_set1_epi64x(blue & 0xFFFF | (green & 0xFFFF) << 16 | (red & 0xFFFF) << 32);
        let (for_u, for_v) = (parts(112, -74, -38), parts(-18, -94, 112));
        for (n, (u, v)) in u.as_chunks_mut::<8>().0.iter_mut().zip(v.as_chunks_mut::<8>().0).enumerate() {
            unsafe {
                let two = |line: *const u8, i: usize| {
                    let pixels = _mm256_loadu_si256(line.add(n * 64 + i * 32).cast());
                    _mm256_maddubs_epi16(_mm256_shuffle_epi8(pixels, pairs), _mm256_set1_epi8(1))
                };
                let mean = |i| _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(two(above, i), two(below, i)), _mm256_set1_epi16(2)), 2);
                let (a, b) = (mean(0), mean(1));
                let sum = |parts| {
                    let sum = _mm256_hadd_epi32(_mm256_madd_epi16(a, parts), _mm256_madd_epi16(b, parts));
                    _mm256_srai_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(32896)), 8)
                };
                let mixed = _mm256_packs_epi32(sum(for_u), sum(for_v));
                let mixed = _mm256_packus_epi16(mixed, mixed);
                let both = _mm_unpacklo_epi16(_mm256_castsi256_si128(mixed), _mm256_extracti128_si256(mixed, 1));
                _mm_storel_epi64(u.as_mut_ptr().cast(), both);
                _mm_storel_epi64(v.as_mut_ptr().cast(), _mm_unpackhi_epi64(both, both));
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod wide {
    pub fn brightness(_: &[u8], _: &mut [u8]) -> usize {
        0
    }

    pub fn colour(_: &[u8], _: &[u8], _: &mut [u8], _: &mut [u8]) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_is_exact() {
        let mut seed = 1u32;
        let mut data: Vec<u8> = std::iter::repeat_with(|| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 24) as u8 }).take(32768).collect();
        data[..512].fill(255);
        data[512..1024].fill(0);
        let (above, below) = data.split_at(16384);
        let mut y = [0; 4096];
        assert!([0, 4096].contains(&wide::brightness(above, &mut y)));
        if y[0] == 0 {
            return; // this processor has no faster way
        }
        let one = |n: usize, line: &[u8]| [0, 1, 2].map(|i| line[n * 4 + i] as i32);
        for (n, &y) in y.iter().enumerate() {
            let [blue, green, red] = one(n, above);
            assert_eq!(y as i32, (25 * blue + 129 * green + 66 * red + 4224) >> 8);
        }
        let (mut fast, mut plain) = ([[0; 2048]; 2], [[0; 2048]; 2]);
        let ([u, v], [plain_u, plain_v]) = (&mut fast, &mut plain);
        wide::colour(above, below, u, v);
        colours::<2, 1>(above, below, plain_u, plain_v);
        assert_eq!(fast, plain);
    }

    #[test]
    fn known_colours() {
        for ([blue, green, red], want) in [([0, 0, 0], [16, 128, 128]), ([255, 255, 255], [235, 128, 128]), ([0, 0, 255], [82, 90, 240]),
                                           ([0, 255, 0], [144, 54, 34]), ([255, 0, 0], [41, 240, 110])] {
            for width in [1usize, 17, 40, 70] {
                let (cols, rows) = (width.div_ceil(16), 1);
                let data = [blue, green, red, 7].repeat(width * 3);
                let from = Source::Bgrx { data: &data, stride: width * 4 };
                assert!(from.fits(width, 3) && !from.fits(width, 4) && !from.fits(width + 1, 3));
                let mut picture = Picture::new(cols, rows);
                unsafe { from.take((width, 3), picture.planes(), 0) };
                let size = cols * 256;
                for (part, want) in [&picture.data()[..size], &picture.data()[size..size * 5 / 4], &picture.data()[size * 5 / 4..]].iter().zip(want) {
                    assert!(part.iter().all(|&p| p.abs_diff(want) <= 1), "{part:?} {want}");
                }
            }
        }
    }
}

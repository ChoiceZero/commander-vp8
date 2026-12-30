//! Smooths the edges between blocks (section 15), which coarse pictures need. The guest does the same, to the bit.
use super::block::Pixels;
use super::picture::Planes;

/// How different pixels next to each other may be, to be smoothed at all: more is something real.
#[derive(Clone, Copy)]
pub struct Limits {
    outer: i16,
    inner: i16,
    near: i16,
    strong: i16,
}

impl Limits {
    pub fn new(level: u8, key: bool) -> Self {
        let level = level as i16;
        let strong = (level >= 15) as i16 + (level >= 40) as i16 + (level >= 20 && !key) as i16;
        Self { outer: 2 * (level + 2) + level, inner: 2 * level + level, near: level.max(1), strong }
    }
}

/// N places along an edge at once, with the four pixels before and after it. `BIG` is for edges of macroblocks.
#[inline(always)]
fn edge<const N: usize, const BIG: bool>(pixels: &mut [[u8; N]; 8], limits: Limits) {
    let limit = if BIG { limits.outer } else { limits.inner };
    for i in 0..N {
        let [p3, p2, p1, p0, q0, q1, q2, q3]: [i16; 8] = std::array::from_fn(|n| pixels[n][i] as i16);
        let near = |a: i16, b: i16| (a - b).abs() <= limits.near;
        let smooth = ((p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= limit) & near(p3, p2) & near(p2, p1) & near(p1, p0) & near(q3, q2)
            & near(q2, q1) & near(q1, q0);
        let strong = ((p1 - p0).abs() > limits.strong) | ((q1 - q0).abs() > limits.strong);
        let small = |x: i16| x.clamp(-128, 127);
        let across = small(p1 - q1);
        let step = 3 * (q0 - p0);
        // One way for where the pixels differ much already, and another where they do not
        let a = small(step + if BIG | strong { across } else { 0 });
        let (f1, f2) = ((a + 4).min(127) >> 3, (a + 3).min(127) >> 3);
        let outer = (f1 + 1) >> 1;
        let (mut by0, mut by0q, mut by1, mut by2) = (f2, f1, if strong { 0 } else { outer }, 0);
        if BIG {
            let wide = [(27 * a + 63) >> 7, (18 * a + 63) >> 7, (9 * a + 63) >> 7];
            by0 = if strong { f2 } else { wide[0] };
            by0q = if strong { f1 } else { wide[0] };
            by1 = if strong { 0 } else { wide[1] };
            by2 = if strong { 0 } else { wide[2] };
        }
        let pixel = |x: i16, old: i16| if smooth { x.clamp(0, 255) as u8 } else { old as u8 };
        pixels[1][i] = pixel(p2 + by2, p2);
        pixels[2][i] = pixel(p1 + by1, p1);
        pixels[3][i] = pixel(p0 + by0, p0);
        pixels[4][i] = pixel(q0 - by0q, q0);
        pixels[5][i] = pixel(q1 - by1, q1);
        pixels[6][i] = pixel(q2 - by2, q2);
    }
}

/// An edge between the pixels left and right of `at`, N high.
#[inline(always)]
unsafe fn upright<const N: usize, const BIG: bool>(at: Pixels, limits: Limits) {
    unsafe {
        let start = |y: usize| at.at.add(y * at.stride).sub(4).cast::<[u8; 8]>();
        let rows: [[u8; 8]; N] = std::array::from_fn(|y| start(y).read());
        let mut pixels: [[u8; N]; 8] = std::array::from_fn(|n| std::array::from_fn(|y| rows[y][n]));
        edge::<N, BIG>(&mut pixels, limits);
        for y in 0..N {
            start(y).write(std::array::from_fn(|n| pixels[n][y]));
        }
    }
}

/// An edge between the pixels above and below `at`, N wide.
#[inline(always)]
unsafe fn level<const N: usize, const BIG: bool>(at: Pixels, limits: Limits) {
    unsafe {
        let start = |n: usize| at.at.sub(4 * at.stride).add(n * at.stride).cast::<[u8; N]>();
        let mut pixels: [[u8; N]; 8] = std::array::from_fn(|n| start(n).read());
        edge::<N, BIG>(&mut pixels, limits);
        for n in 1..7 {
            start(n).write(pixels[n]);
        }
    }
}

/// Smooths a macroblock and the three pixels before it. `inside` says whether its own blocks have edges, too.
///
/// # Safety
/// Those above, to the left and to the upper right must be done, and no other thread may be near.
#[inline(always)]
pub unsafe fn macroblock(at: Planes, limits: Limits, has_above: bool, has_left: bool, inside: bool) {
    unsafe {
        if has_left {
            upright::<16, true>(at.y, limits);
            upright::<8, true>(at.u, limits);
            upright::<8, true>(at.v, limits);
        }
        if inside {
            for x in [4, 8, 12] {
                upright::<16, false>(at.y.to(x, 0), limits);
            }
            upright::<8, false>(at.u.to(4, 0), limits);
            upright::<8, false>(at.v.to(4, 0), limits);
        }
        if has_above {
            level::<16, true>(at.y, limits);
            level::<8, true>(at.u, limits);
            level::<8, true>(at.v, limits);
        }
        if inside {
            for y in [4, 8, 12] {
                level::<16, false>(at.y.to(0, y), limits);
            }
            level::<8, false>(at.u.to(0, 4), limits);
            level::<8, false>(at.v.to(0, 4), limits);
        }
    }
}

//! Finds out what moved, and where from. On a desktop, most of what changes was somewhere else a moment ago: a page that
//! scrolls or a window that somebody drags moves by the same exact number of pixels everywhere.
use super::block::{Pixels, distance_below};

/// How far something may have moved, in pixels. The format can say no more than this.
pub const FARTHEST: i32 = 255;
pub type Move = (i16, i16);

/// A place whose surroundings look special, and how they look.
#[derive(Clone, Copy)]
pub struct Landmark {
    look: u64,
    x: u32,
    y: u32,
}

/// Lists a few places in a row of macroblocks, chosen only by how they look. So the same places come up wherever they
/// are now, and comparing them says how far they went, without trying any distance.
///
/// # Safety
/// The picture must have this size, and nobody may write to this row or the next.
#[inline(always)]
pub unsafe fn landmarks(at: Pixels, (width, height): (usize, usize), row: usize, found: &mut Vec<Landmark>) {
    found.clear();
    if width < 64 {
        return;
    }
    for y in row * 16..(row * 16 + 16).min(height - 4) {
        let (line, below) = unsafe {
            (std::slice::from_raw_parts(at.at.add(y * at.stride), width), std::slice::from_raw_parts(at.at.add((y + 4) * at.stride), width))
        };
        for start in (0..width - 40).step_by(32) {
            let (a, b): (&[u8; 40], &[u8; 40]) = (line[start..start + 40].try_into().unwrap(), below[start..start + 40].try_into().unwrap());
            let mut hits = [0u8; 32];
            for x in 0..32 {
                let look = (a[x] ^ a[x + 3].rotate_left(2)).wrapping_add(a[x + 6].rotate_left(5) ^ b[x + 2].rotate_left(3)) ^ b[x + 5];
                hits[x] = (look & 127 == 21) as u8 & (a[x] != a[x + 3] || b[x + 2] != b[x + 5]) as u8;
            }
            if hits == [0; 32] {
                continue;
            }
            for x in (0..32).filter(|&x| hits[x] != 0) {
                let part = |of: &[u8; 40]| u64::from_le_bytes(of[x..x + 8].try_into().unwrap());
                let look = (part(a).wrapping_mul(0x9E3779B97F4A7C15) ^ part(b).rotate_left(29)).wrapping_mul(0xD6E8FEB86659FD93);
                found.push(Landmark { look: look ^ look >> 32, x: (start + x) as u32, y: y as u32 });
            }
        }
    }
}

const PLACES: usize = 1 << 15;
const TWICE: u32 = u32::MAX;

pub struct Finder {
    /// Look -> place, or that it is there more than once.
    places: Vec<(u32, u32)>,
}

impl Finder {
    pub fn new() -> Self {
        Self { places: vec![(0, 0); PLACES] }
    }

    /// The distances that most of what changed went, from now to before. Both are lists of rows, and `changed` tells it
    /// for a macroblock.
    pub fn moves(&mut self, now: &[Vec<Landmark>], before: &[Vec<Landmark>], width: usize, changed: impl Fn(usize, usize) -> bool) -> Vec<Move> {
        self.places.fill((0, 0));
        let name = |mark: &Landmark| (mark.look >> 40) as u32 | 1;
        for mark in before.iter().flatten() {
            let place = &mut self.places[mark.look as usize % PLACES];
            *place = (name(mark), if place.0 == 0 { mark.y * width as u32 + mark.x } else { TWICE });
        }
        let mut votes: Vec<(Move, u32)> = Vec::new();
        for mark in now.iter().flatten() {
            let (look, place) = self.places[mark.look as usize % PLACES];
            if look != name(mark) || place == TWICE || !changed(mark.x as usize / 16, mark.y as usize / 16) {
                continue;
            }
            let (dx, dy) = ((place % width as u32) as i32 - mark.x as i32, (place / width as u32) as i32 - mark.y as i32);
            if (dx, dy) == (0, 0) || dx.abs() > FARTHEST || dy.abs() > FARTHEST {
                continue;
            }
            let distance = (dx as i16, dy as i16);
            if let Some(vote) = votes.iter_mut().find(|(to, _)| *to == distance) {
                vote.1 += 1;
            } else if votes.len() < 64 {
                votes.push((distance, 1));
            }
        }
        votes.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        votes.into_iter().take(4).filter(|&(_, count)| count > 2).map(|(to, _)| to).collect()
    }
}

/// Where the 16x16 pixels at `x`, `y` most likely were, and how different it was there. The first `guesses` of `tries` are
/// what others did, and the rest what `moves` found.
///
/// # Safety
/// The macroblock must be inside both pictures.
#[inline(always)]
pub unsafe fn search(now: Pixels, before: Pixels, (width, height): (usize, usize), (x, y): (usize, usize), tries: &[Move],
                     guesses: usize, price: u32) -> (Move, u32) {
    let block = unsafe { now.to(x, y) };
    let measure = |to: Move, limit: u32| {
        let (left, top) = (x as i32 + to.0 as i32, y as i32 + to.1 as i32);
        let inside = left >= 0 && top >= 0 && left + 16 <= width as i32 && top + 16 <= height as i32;
        if !inside || (to.0 as i32).abs() > FARTHEST || (to.1 as i32).abs() > FARTHEST {
            return u32::MAX;
        }
        unsafe { distance_below(block, before.to(left as usize, top as usize), limit) }
    };
    let mut best = ((0, 0), measure((0, 0), u32::MAX));
    let mut worth = best.1;
    for &to in tries {
        if worth < 96 {
            return best; // as good as the same
        }
        let is = measure(to, worth.saturating_sub(price));
        if is.saturating_add(price) < worth {
            best = (to, is);
            worth = is + price;
        }
    }
    // Something that moved as a whole is only this different because the picture before was coarse.
    let found = best.0 != (0, 0) && tries[guesses..].contains(&best.0);
    if best.1 < if found { 512 + 16 * price } else { 512 } {
        return best;
    }
    // Close already: then only look nearby.
    let steps = if best.1 < 2048 { &[2i16, 1][..] } else { &[8, 4, 2, 1] };
    for &step in steps {
        for _ in 0..4 {
            let from = best.0;
            for (dx, dy) in [(0, -step), (0, step), (-step, 0), (step, 0)] {
                let to = (from.0 + dx, from.1 + dy);
                let is = measure(to, worth.saturating_sub(price));
                if is.saturating_add(price) < worth {
                    best = (to, is);
                    worth = is + price;
                }
            }
            if best.0 == from {
                break;
            }
        }
    }
    best
}

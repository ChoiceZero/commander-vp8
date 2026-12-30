//! The arithmetic coder (section 7) and what goes into it: yes or no, with how likely "no" is, of 256.

/// Costs in 1/256 bit of a "no" that has this probability. A "yes" costs COST[256 - p].
pub fn cost(bit: bool, prob: u8) -> u32 {
    static COST: std::sync::LazyLock<[u32; 257]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|p| (-(p.max(1) as f64 / 256.0).log2() * 256.0).round() as u32));
    COST[if bit { 256 - prob as usize } else { prob as usize }]
}

pub struct Writer {
    pub out: Vec<u8>,
    low: u64,
    range: u32,
    /// How many bits `low` has beyond the 8 that the coder still works on.
    pending: u32,
}

impl Writer {
    pub fn new(out: Vec<u8>) -> Self {
        Self { out, low: 0, range: 255, pending: 0 }
    }

    #[inline(always)]
    pub fn put(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        // without a branch: nobody can guess these bits, the processor neither
        let yes = (bit as u32).wrapping_neg();
        self.low += (split & yes) as u64;
        self.range = split ^ ((split ^ (self.range - split)) & yes);
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.low <<= shift;
        self.pending += shift;
        if self.pending >= 32 {
            self.pending -= 32;
            let ready = self.low >> (self.pending + 8);
            self.low &= (1 << (self.pending + 8)) - 1;
            self.append(ready, 4);
        }
    }

    /// The bit above the bytes is a carry into what is already there.
    fn append(&mut self, ready: u64, bytes: u32) {
        if ready >> (bytes * 8) != 0 {
            for byte in self.out.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
        }
        self.out.extend_from_slice(&(ready as u32).to_be_bytes()[4 - bytes as usize..]);
    }

    /// A number, highest bit first, every bit as likely as not.
    pub fn number(&mut self, value: u32, bits: u32) {
        for bit in (0..bits).rev() {
            self.put(value >> bit & 1 != 0, 128);
        }
    }

    pub fn flag(&mut self, on: bool) {
        self.put(on, 128);
    }

    pub fn finish(mut self) -> Vec<u8> {
        let fill = (8 - self.pending % 8) % 8;
        self.low <<= fill;
        let bytes = (self.pending + fill) / 8 + 1;
        for _ in bytes..5 {
            self.low <<= 8; // whole bytes, so that there is one way to write the end
        }
        let (high, last) = (self.low >> 8, self.low as u8);
        self.append(high, 4);
        self.out.push(last);
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoder of section 7.3, one bit at a time.
    pub struct Reader<'a> {
        data: &'a [u8],
        at: usize,
        value: u32,
        range: u32,
        bits: u32,
    }

    impl<'a> Reader<'a> {
        pub fn new(data: &'a [u8]) -> Self {
            Self { value: (data[0] as u32) << 8 | *data.get(1).unwrap_or(&0) as u32, data, at: 2, range: 255, bits: 0 }
        }

        pub fn get(&mut self, prob: u8) -> bool {
            let split = 1 + (((self.range - 1) * prob as u32) >> 8);
            let bit = self.value >= split << 8;
            if bit {
                self.range -= split;
                self.value -= split << 8;
            } else {
                self.range = split;
            }
            while self.range < 128 {
                self.value <<= 1;
                self.range <<= 1;
                self.bits += 1;
                if self.bits == 8 {
                    self.bits = 0;
                    self.value |= *self.data.get(self.at).unwrap_or(&0) as u32;
                    self.at += 1;
                }
            }
            bit
        }
    }

    #[test]
    fn what_goes_in_comes_out() {
        let mut seed = 1u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        for length in (0..80).chain([1000, 100_000]) {
            // often a "yes" where it was unlikely, which makes long carries
            let bits: Vec<(bool, u8)> = (0..length)
                .map(|_| {
                    let prob = [1, 128, 254, 255, 1 + (random() % 255) as u8][random() as usize % 5];
                    (random() % 3 == 0 || prob < 3, prob)
                })
                .collect();
            let mut writer = Writer::new(Vec::new());
            bits.iter().for_each(|&(bit, prob)| writer.put(bit, prob));
            let data = writer.finish();
            let mut reader = Reader::new(&data);
            assert!(bits.iter().all(|&(bit, prob)| reader.get(prob) == bit), "{length}");
        }
    }
}

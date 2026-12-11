/// Precision 32-bit binary arithmetic coder (carryless range coder).
/// Probability p1 is in [1, 4095] representing P(bit == 1) = p1 / 4096.

pub struct BinaryEncoder {
    low: u32,
    high: u32,
    out: Vec<u8>,
}

impl BinaryEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            high: 0xFFFF_FFFF,
            out: Vec::with_capacity(4096),
        }
    }

    #[inline(always)]
    pub fn encode_bit(&mut self, bit: u8, p1: u16) {
        let p = (p1.clamp(1, 4095)) as u64;
        let range = (self.high - self.low) as u64;
        let mid = self.low + (((range * p) >> 12) as u32);
        if bit != 0 {
            self.high = mid;
        } else {
            self.low = mid + 1;
        }
        while ((self.low ^ self.high) & 0xFF00_0000) == 0 {
            self.out.push((self.high >> 24) as u8);
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

pub struct BinaryDecoder<'a> {
    low: u32,
    high: u32,
    code: u32,
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinaryDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            low: 0,
            high: 0xFFFF_FFFF,
            code: 0,
            data,
            pos: 0,
        };
        for _ in 0..4 {
            dec.code = (dec.code << 8) | (dec.read_byte() as u32);
        }
        dec
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn decode_bit(&mut self, p1: u16) -> u8 {
        let p = (p1.clamp(1, 4095)) as u64;
        let range = (self.high - self.low) as u64;
        let mid = self.low + (((range * p) >> 12) as u32);
        let bit = if self.code <= mid {
            self.high = mid;
            1
        } else {
            self.low = mid + 1;
            0
        };
        while ((self.low ^ self.high) & 0xFF00_0000) == 0 {
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
            self.code = (self.code << 8) | (self.read_byte() as u32);
        }
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bits() {
        let mut enc = BinaryEncoder::new();
        let bits = [1u8, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0];
        let probs = [3500u16, 500, 2048, 3900, 100, 200, 300, 3800, 2500, 2500, 1000, 3000, 1500, 500, 3500, 800];
        for (&b, &p) in bits.iter().zip(probs.iter()) {
            enc.encode_bit(b, p);
        }
        let bytes = enc.finish();
        let mut dec = BinaryDecoder::new(&bytes);
        for (&b, &p) in bits.iter().zip(probs.iter()) {
            assert_eq!(dec.decode_bit(p), b);
        }
    }
}

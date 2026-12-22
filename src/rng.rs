/// Minimal xorshift64 pseudo-random number generator (deterministic per seed).
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // xorshift gets stuck if the state is 0, so mix the seed and avoid that.
        let state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        Self { state: if state == 0 { 1 } else { state } }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Returns a value in `0..n`. (Slight modulo bias, which is fine for shuffling.)
    pub fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}
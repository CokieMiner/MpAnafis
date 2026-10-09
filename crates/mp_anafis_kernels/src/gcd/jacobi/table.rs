//! Jacobi quotient sign transitions from operand residues modulo four.

use super::Gcd;

impl Gcd {
    /// Exhaustive six-bit-state/two-bit-quotient transition table. Its dimensions
    /// follow the residue representation, independently of hardware tuning.
    /// Bits 0–1 and 2–3 hold operand residues; bit 4 holds the sign and bit 5
    /// identifies the most recent divisor. Each transition subtracts `q*b` from
    /// `a` and exchanges the operands, leaving that divisor index zero.
    #[expect(
        clippy::indexing_slicing,
        reason = "the bounded loop initializes this table at compile time; no indexed access executes in the runtime kernel"
    )]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "each generated state contains two two-bit residues and one sign bit, hence is below 32"
    )]
    pub const JACOBI_QUOTIENT: [u8; 256] = {
        let mut table = [0; 256];
        let mut index = 0_usize;
        while index < table.len() {
            let state = index >> 2;
            let quotient = index & 3;
            let first = state & 3;
            let second = (state >> 2) & 3;
            let mut negative = (state >> 4) & 1;
            if state & 32 == 0 && first == 3 && second == 3 {
                negative ^= 1;
            }
            if second == 2 {
                // For even b = 2 (mod 4), changing the odd denominator a
                // contributes q*(a-1)/2 + q*(q-1)/2 modulo two. Computing
                // in the usize ring preserves the required low two bits.
                negative ^= quotient
                    .wrapping_mul(first.wrapping_sub(1))
                    .wrapping_add(quotient.wrapping_mul(quotient.wrapping_sub(1)))
                    .wrapping_shr(1)
                    & 1;
            }
            let remainder = first.wrapping_sub(quotient.wrapping_mul(second)) & 3;
            table[index] = (second | (remainder << 2) | (negative << 4)) as u8;
            index = index.wrapping_add(1);
        }
        table
    };
}

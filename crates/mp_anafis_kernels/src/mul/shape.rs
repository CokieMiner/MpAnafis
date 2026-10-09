//! Mathematical operand-shape predicates for Toom-Cook and blocked multiplication.

#![expect(
    unsafe_code,
    reason = "Ratio identities subtract bounded integer quotients; ceiling chunk offsets fit every supported usize width"
)]

/// Balanced Toom-8 part count (8-by-8 split).
pub const TOOM8_BALANCED_PARTS: usize = 8;
/// Larger-operand part count for Toom-8.5 (9-by-8 split).
pub const TOOM8_HALF_LARGE_PARTS: usize = 9;
/// Smaller-operand part count for Toom-8.5 (9-by-8 split).
pub const TOOM8_HALF_SMALL_PARTS: usize = 8;

/// Performance preference for the balanced Toom-6 evaluator: `larger/smaller <= 18/17`.
const TOOM6_BALANCED_MAX_LARGER_UNITS: usize = 18;
/// Performance preference for the balanced Toom-8 evaluator: `larger/smaller <= 21/20`.
/// The separate nonempty-part checks below establish mathematical validity.
const TOOM8_BALANCED_MAX_LARGER_UNITS: usize = 21;

/// Shape selected for a six- or eight-way Toom-Cook multiplication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MulShape {
    /// Equal polynomial-degree split (`k`-by-`k`).
    Balanced,
    /// Adjacent polynomial-degree split (`(k+1)`-by-`k`).
    Half,
}

/// Two operand widths in ascending order (`smaller <= larger`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Widths {
    /// Smaller operand width in limbs.
    smaller: usize,
    /// Larger operand width in limbs.
    larger: usize,
}

impl Widths {
    /// Orders one operand pair into `(smaller, larger)`.
    #[must_use]
    #[inline]
    pub const fn new(len_a: usize, len_b: usize) -> Self {
        if len_a <= len_b {
            Self {
                smaller: len_a,
                larger: len_b,
            }
        } else {
            Self {
                smaller: len_b,
                larger: len_a,
            }
        }
    }

    /// Returns the smaller operand width.
    #[must_use]
    #[inline]
    pub const fn smaller(self) -> usize {
        self.smaller
    }

    /// Returns the larger operand width.
    #[must_use]
    #[inline]
    pub const fn larger(self) -> usize {
        self.larger
    }

    /// Whether a single operand has four nonempty radix-`B^split_len` chunks.
    #[must_use]
    #[inline]
    pub const fn operand_has_four_parts(len: usize, split_len: usize) -> bool {
        len > split_len.saturating_mul(3)
    }

    /// Whether a single operand has eight nonempty radix-`B^m` chunks.
    #[must_use]
    #[inline]
    pub const fn operand_has_eight_parts(len: usize) -> bool {
        if len < TOOM8_BALANCED_PARTS {
            return false;
        }
        let split_len = len.div_ceil(TOOM8_BALANCED_PARTS);
        // SAFETY: usize::MAX = 2^w-1 on 16/32/64-bit targets, so ceil(len/8)
        // <= 2^(w-3). Multiplication by seven is strictly below 2^w.
        len > unsafe { split_len.unchecked_mul(TOOM8_BALANCED_PARTS - 1) }
    }

    /// Whether the nonempty operand ratio is at least four to three.
    #[must_use]
    #[inline]
    pub const fn prefers_blocked_product(self) -> bool {
        // 3*l >= 4*s iff s <= floor(3*l/4) = l-ceil(l/4).
        // SAFETY: ceil(l/4) <= l for every usize value, including zero.
        let maximum_smaller = unsafe { self.larger.unchecked_sub(self.larger.div_ceil(4)) };
        self.smaller != 0 && self.smaller <= maximum_smaller
    }

    /// Whether the operands split three ways against two.
    ///
    /// With `m = ceil(larger/3)`, both high parts must be nonempty and the
    /// shorter operand must occupy at most two parts.
    #[must_use]
    #[inline]
    pub const fn toom32_suitable(self) -> bool {
        if self.smaller < 2 {
            return false;
        }
        let split_len = self.larger.div_ceil(3);
        // SAFETY: usize::MAX is divisible by three on 16/32/64-bit targets.
        // Thus ceil(larger/3) <= usize::MAX/3 and twice the split fits.
        let two_parts = unsafe { split_len.unchecked_mul(2) };
        self.larger > two_parts && self.smaller > split_len && self.smaller <= two_parts
    }

    /// Whether blocking would leave an unbalanced residue block.
    #[must_use]
    #[inline]
    pub const fn prefers_fractional_split(self) -> bool {
        if self.smaller == 0 || self.larger == self.smaller {
            return false;
        }
        let residue = self.larger.rem_euclid(self.smaller);
        let quarter_block = self.smaller.div_euclid(4);
        // SAFETY: quarter_block = smaller/4 <= smaller for every usize value.
        let upper_residue = unsafe { self.smaller.unchecked_sub(quarter_block) };
        residue > quarter_block && residue < upper_residue
    }

    /// Whether the operands split four ways against three.
    ///
    /// With `m = ceil(larger/4)`, the longer operand has four nonempty parts
    /// and the shorter operand has three.
    #[must_use]
    #[inline]
    pub const fn toom43_suitable(self) -> bool {
        if self.smaller < 3 {
            return false;
        }
        let split_len = self.larger.div_ceil(4);
        // SAFETY: ceil(larger/4) <= 2^(w-2), so twice and three times
        // this split are below 2^w on every supported pointer width.
        let (two_parts, three_parts) =
            unsafe { (split_len.unchecked_mul(2), split_len.unchecked_mul(3)) };
        self.larger > three_parts && self.smaller > two_parts && self.smaller <= three_parts
    }

    /// Whether a recursive Toom child is too lopsided for its own split.
    #[must_use]
    #[inline]
    pub const fn degenerate_child_split(self) -> bool {
        self.smaller != 0 && self.smaller <= self.larger.div_euclid(8)
    }

    /// Whether similarly sized operands are suitable for the balanced 4-way split.
    #[must_use]
    #[inline]
    pub const fn toom4_balanced(self) -> bool {
        // 4*s >= 3*l iff s >= ceil(3*l/4) = l-floor(l/4).
        // SAFETY: floor(l/4) <= l for every usize value.
        self.smaller >= unsafe { self.larger.unchecked_sub(self.larger.div_euclid(4)) }
    }

    /// Whether similarly sized operands are suitable for the balanced six-way split.
    #[must_use]
    #[inline]
    pub const fn toom6_balanced(self) -> bool {
        // 18*s >= 17*l iff s >= l-floor(l/18).
        // SAFETY: floor(l/18) <= l for every usize value.
        self.smaller
            >= unsafe {
                self.larger
                    .unchecked_sub(self.larger.div_euclid(TOOM6_BALANCED_MAX_LARGER_UNITS))
            }
    }

    /// Whether operands fit the adjacent seven-by-six Toom-6.5 split.
    #[must_use]
    #[inline]
    pub const fn toom6_half_suitable(self) -> bool {
        if self.smaller < 6 || !self.toom4_balanced() {
            return false;
        }
        let split_len = Self::new(self.larger.div_ceil(7), self.smaller.div_ceil(6)).larger;
        self.larger > split_len.saturating_mul(6) && self.smaller > split_len.saturating_mul(5)
    }

    /// Whether similarly sized operands fit an eight-by-eight split.
    #[must_use]
    #[inline]
    pub const fn toom8_balanced(self) -> bool {
        // 21*s >= 20*l iff s >= l-floor(l/21).
        // SAFETY: floor(l/21) <= l for every usize value.
        let minimum_smaller = unsafe {
            self.larger
                .unchecked_sub(self.larger.div_euclid(TOOM8_BALANCED_MAX_LARGER_UNITS))
        };
        if self.smaller < TOOM8_BALANCED_PARTS || self.smaller < minimum_smaller {
            return false;
        }
        let split_len = self.larger.div_ceil(TOOM8_BALANCED_PARTS);
        // SAFETY: ceil(larger/8) <= 2^(w-3), so seven times the split fits.
        self.smaller > unsafe { split_len.unchecked_mul(TOOM8_BALANCED_PARTS - 1) }
    }

    /// Whether operands fit the adjacent nine-by-eight Toom-8.5 split.
    #[must_use]
    #[inline]
    pub const fn toom8_half_suitable(self) -> bool {
        // 5*s >= 4*l iff s >= l-floor(l/5).
        // SAFETY: floor(l/5) <= l for every usize value.
        let minimum_smaller = unsafe { self.larger.unchecked_sub(self.larger.div_euclid(5)) };
        if self.smaller < TOOM8_HALF_SMALL_PARTS || self.smaller < minimum_smaller {
            return false;
        }
        let split_len = Self::new(
            self.larger.div_ceil(TOOM8_HALF_LARGE_PARTS),
            self.smaller.div_ceil(TOOM8_HALF_SMALL_PARTS),
        )
        .larger;
        self.larger > split_len.saturating_mul(TOOM8_HALF_LARGE_PARTS - 1)
            && self.smaller > split_len.saturating_mul(TOOM8_HALF_SMALL_PARTS - 1)
    }

    /// Selects the multiplication shape for six-way Toom-Cook operands.
    #[must_use]
    #[inline]
    pub const fn toom6_shape(self) -> Option<MulShape> {
        if self.toom6_balanced() {
            Some(MulShape::Balanced)
        } else if self.toom6_half_suitable() {
            Some(MulShape::Half)
        } else {
            None
        }
    }

    /// Selects the multiplication shape for eight-way Toom-Cook operands.
    #[must_use]
    #[inline]
    pub const fn toom8_shape(self) -> Option<MulShape> {
        if self.toom8_balanced() {
            Some(MulShape::Balanced)
        } else if self.toom8_half_suitable() {
            Some(MulShape::Half)
        } else {
            None
        }
    }
}

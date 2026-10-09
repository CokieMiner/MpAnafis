//! RISC-V 64-bit (`+m`) register-resident fixed-width (`N = 2, 3, 4`)
//! Montgomery multiplication and squaring kernels.
//!
//! Uses `mul`/`mulhu` and flagless `sltu` carry propagation across RISC-V's
//! 31 general-purpose registers with zero stack spills and branchless final
//! conditional subtraction.

use core::arch::asm;

use core_anafis::Limb;

/// RISC-V 64-bit fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct Riscv64MontyFixed;

/// Emits one flagless multiply-add step `(acc, carry) += x * y + carry` where
/// `carry <= B - 1` (`lo/hi` are scratch temps).
macro_rules! rv_mac {
    ($acc:literal, $carry:literal, $x:literal, $y:literal) => {
        concat!(
            "mul {lo}, ",
            $x,
            ", ",
            $y,
            "\n",
            "mulhu {hi}, ",
            $x,
            ", ",
            $y,
            "\n",
            "add ",
            $acc,
            ", ",
            $acc,
            ", {lo}\n",
            "sltu {c0}, ",
            $acc,
            ", {lo}\n",
            "add ",
            $acc,
            ", ",
            $acc,
            ", ",
            $carry,
            "\n",
            "sltu {c1}, ",
            $acc,
            ", ",
            $carry,
            "\n",
            "add ",
            $carry,
            ", {hi}, {c0}\n",
            "add ",
            $carry,
            ", ",
            $carry,
            ", {c1}\n"
        )
    };
}

/// Emits step `j = 0` of a REDC row: computes `q = t0 * m_inv`, cancels `t0`,
/// and leaves `carry = (t0 + q * m0) >> 64` without storing the zero low limb.
macro_rules! rv_redc_head {
    ($t0:literal, $m0:literal, $carry:literal) => {
        concat!(
            "mul {q}, ",
            $t0,
            ", {m_inv}\n",
            "mulhu ",
            $carry,
            ", {q}, ",
            $m0,
            "\n",
            "snez {c0}, ",
            $t0,
            "\n",
            "add ",
            $carry,
            ", ",
            $carry,
            ", {c0}\n"
        )
    };
}

impl Riscv64MontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^128`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb RISC-V Montgomery multiplication register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn mul_2_unchecked(
        a: &[Limb; 2],
        b: &[Limb; 2],
        m: &[Limb; 2],
        m_inv: Limb,
    ) -> [Limb; 2] {
        let r0: Limb;
        let r1: Limb;
        // SAFETY: references cover 2 initialized 64-bit limbs each; `+m` provides `mul`/`mulhu`.
        unsafe {
            asm!(
                // Iter 0: (t0, t1, t2) = a0 * (b0, b1)
                "mul {t0}, {a0}, {b0}",
                "mulhu {t1}, {a0}, {b0}",
                "mul {lo}, {a0}, {b1}",
                "mulhu {t2}, {a0}, {b1}",
                "add {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add {t2}, {t2}, {c0}",

                // Reduce 0 -> (t1, t2, c)
                rv_redc_head!("{t0}", "{m0}", "{carry}"),
                rv_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                "add {t2}, {t2}, {carry}",
                "sltu {c}, {t2}, {carry}",

                // Iter 1: (t1, t2, c) + a1 * (b0, b1) -> (t1, t2, t0, c)
                "li {carry}, 0",
                rv_mac!("{t1}", "{carry}", "{a1}", "{b0}"),
                rv_mac!("{t2}", "{carry}", "{a1}", "{b1}"),
                "add {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t0, c)
                rv_redc_head!("{t1}", "{m0}", "{carry}"),
                rv_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                "add {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add {c}, {c}, {c0}",

                // Branchless final subtraction: borrow_final == 0 iff c*B^2 + (t0, t2) >= m.
                "sub {lo}, {t2}, {m0}",
                "sltu {c0}, {t2}, {m0}",
                "sub {hi}, {t0}, {m1}",
                "sltu {c1}, {t0}, {m1}",
                "sltu {carry}, {hi}, {c0}",
                "sub {hi}, {hi}, {c0}",
                "or {c0}, {c1}, {carry}",
                "sltu {c0}, {c}, {c0}",                 // 1 iff keep T (borrow > c), 0 iff use T-m
                "neg {c0}, {c0}",                       // mask = !0 to keep T, 0 to use T-m
                "xor {t2}, {t2}, {lo}",
                "xor {t0}, {t0}, {hi}",
                "and {t2}, {t2}, {c0}",
                "and {t0}, {t0}, {c0}",
                "xor {t2}, {t2}, {lo}",
                "xor {t0}, {t0}, {hi}",

                a0 = in(reg) a[0],
                a1 = in(reg) a[1],
                b0 = in(reg) b[0],
                b1 = in(reg) b[1],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m_inv = in(reg) m_inv,
                t2 = out(reg) r0,
                t0 = out(reg) r1,
                t1 = out(reg) _,
                c = out(reg) _,
                carry = out(reg) _,
                q = out(reg) _,
                lo = out(reg) _,
                hi = out(reg) _,
                c0 = out(reg) _,
                c1 = out(reg) _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1]
    }

    /// Computes `a^2 * R^-1 mod m` for a 2-limb odd modulus (`a^2 < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a^2 < m * 2^128`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb RISC-V Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        // SAFETY: `a` aliases both operands cleanly in `mul_2_unchecked`.
        unsafe { Self::mul_2_unchecked(a, a, m, m_inv) }
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^192`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 3-limb RISC-V Montgomery multiplication register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn mul_3_unchecked(
        a: &[Limb; 3],
        b: &[Limb; 3],
        m: &[Limb; 3],
        m_inv: Limb,
    ) -> [Limb; 3] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        // SAFETY: references cover 3 initialized 64-bit limbs each; 20 GPRs, 0 spills.
        unsafe {
            asm!(
                // Iter 0: (t0, t1, t2, t3) = a[0] * b[0..3]
                "ld {ai}, 0({a})",
                "mul {t0}, {ai}, {b0}",
                "mulhu {t1}, {ai}, {b0}",
                "mul {lo}, {ai}, {b1}",
                "mulhu {t2}, {ai}, {b1}",
                "add {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add {t2}, {t2}, {c0}",
                "mul {lo}, {ai}, {b2}",
                "mulhu {t3}, {ai}, {b2}",
                "add {t2}, {t2}, {lo}",
                "sltu {c0}, {t2}, {lo}",
                "add {t3}, {t3}, {c0}",

                // Reduce 0 -> (t1, t2, t3, c)
                rv_redc_head!("{t0}", "{m0}", "{carry}"),
                rv_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t2}", "{carry}", "{q}", "{m2}"),
                "add {t3}, {t3}, {carry}",
                "sltu {c}, {t3}, {carry}",

                // Iter 1: (t1, t2, t3, c) + a[1]*b -> (t1, t2, t3, t0, c)
                "ld {ai}, 8({a})",
                "li {carry}, 0",
                rv_mac!("{t1}", "{carry}", "{ai}", "{b0}"),
                rv_mac!("{t2}", "{carry}", "{ai}", "{b1}"),
                rv_mac!("{t3}", "{carry}", "{ai}", "{b2}"),
                "add {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t3, t0, c)
                rv_redc_head!("{t1}", "{m0}", "{carry}"),
                rv_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t3}", "{carry}", "{q}", "{m2}"),
                "add {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add {c}, {c}, {c0}",

                // Iter 2: (t2, t3, t0, c) + a[2]*b -> (t2, t3, t0, t1, c)
                "ld {ai}, 16({a})",
                "li {carry}, 0",
                rv_mac!("{t2}", "{carry}", "{ai}", "{b0}"),
                rv_mac!("{t3}", "{carry}", "{ai}", "{b1}"),
                rv_mac!("{t0}", "{carry}", "{ai}", "{b2}"),
                "add {t1}, {carry}, {c}",
                "sltu {c}, {t1}, {c}",

                // Reduce 2 -> (t3, t0, t1, c)
                rv_redc_head!("{t2}", "{m0}", "{carry}"),
                rv_mac!("{t3}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t0}", "{carry}", "{q}", "{m2}"),
                "add {t1}, {t1}, {carry}",
                "sltu {c0}, {t1}, {carry}",
                "add {c}, {c}, {c0}",

                // Branchless final subtraction on (t3, t0, t1) - (m0, m1, m2).
                "sub {lo}, {t3}, {m0}",
                "sltu {carry}, {t3}, {m0}",
                "sub {hi}, {t0}, {m1}",
                "sltu {c0}, {t0}, {m1}",
                "sltu {c1}, {hi}, {carry}",
                "sub {hi}, {hi}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub {q}, {t1}, {m2}",
                "sltu {c0}, {t1}, {m2}",
                "sltu {c1}, {q}, {carry}",
                "sub {q}, {q}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sltu {c0}, {c}, {carry}",
                "neg {c0}, {c0}",
                "xor {t3}, {t3}, {lo}",
                "xor {t0}, {t0}, {hi}",
                "xor {t1}, {t1}, {q}",
                "and {t3}, {t3}, {c0}",
                "and {t0}, {t0}, {c0}",
                "and {t1}, {t1}, {c0}",
                "xor {t3}, {t3}, {lo}",
                "xor {t0}, {t0}, {hi}",
                "xor {t1}, {t1}, {q}",

                a = in(reg) a.as_ptr(),
                b0 = in(reg) b[0],
                b1 = in(reg) b[1],
                b2 = in(reg) b[2],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m2 = in(reg) m[2],
                m_inv = in(reg) m_inv,
                t3 = out(reg) r0,
                t0 = out(reg) r1,
                t1 = out(reg) r2,
                t2 = out(reg) _,
                c = out(reg) _,
                carry = out(reg) _,
                ai = out(reg) _,
                q = out(reg) _,
                lo = out(reg) _,
                hi = out(reg) _,
                c0 = out(reg) _,
                c1 = out(reg) _,
                options(nostack, readonly)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a^2 * R^-1 mod m` for a 3-limb odd modulus (`a^2 < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a^2 < m * 2^192`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 3-limb RISC-V Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        // SAFETY: `a` aliases both operands cleanly in `mul_3_unchecked`.
        unsafe { Self::mul_3_unchecked(a, a, m, m_inv) }
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^256`.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb RISC-V rotating CIOS spill-free across 23 GPRs"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn mul_4_unchecked(
        a: &[Limb; 4],
        b: &[Limb; 4],
        m: &[Limb; 4],
        m_inv: Limb,
    ) -> [Limb; 4] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        let r3: Limb;
        // SAFETY: references cover 4 initialized 64-bit limbs each; 23 GPRs, 0 spills.
        unsafe {
            asm!(
                // Iter 0: (t0..t4) = a[0] * b[0..4]
                "ld {ai}, 0({a})",
                "mul {t0}, {ai}, {b0}",
                "mulhu {t1}, {ai}, {b0}",
                "mul {lo}, {ai}, {b1}",
                "mulhu {t2}, {ai}, {b1}",
                "add {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add {t2}, {t2}, {c0}",
                "mul {lo}, {ai}, {b2}",
                "mulhu {t3}, {ai}, {b2}",
                "add {t2}, {t2}, {lo}",
                "sltu {c0}, {t2}, {lo}",
                "add {t3}, {t3}, {c0}",
                "mul {lo}, {ai}, {b3}",
                "mulhu {t4}, {ai}, {b3}",
                "add {t3}, {t3}, {lo}",
                "sltu {c0}, {t3}, {lo}",
                "add {t4}, {t4}, {c0}",

                // Reduce 0 -> (t1, t2, t3, t4, c)
                rv_redc_head!("{t0}", "{m0}", "{carry}"),
                rv_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t2}", "{carry}", "{q}", "{m2}"),
                rv_mac!("{t3}", "{carry}", "{q}", "{m3}"),
                "add {t4}, {t4}, {carry}",
                "sltu {c}, {t4}, {carry}",

                // Iter 1: (t1..t4, c) + a[1]*b -> (t1..t4, t0, c)
                "ld {ai}, 8({a})",
                "li {carry}, 0",
                rv_mac!("{t1}", "{carry}", "{ai}", "{b0}"),
                rv_mac!("{t2}", "{carry}", "{ai}", "{b1}"),
                rv_mac!("{t3}", "{carry}", "{ai}", "{b2}"),
                rv_mac!("{t4}", "{carry}", "{ai}", "{b3}"),
                "add {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t3, t4, t0, c)
                rv_redc_head!("{t1}", "{m0}", "{carry}"),
                rv_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t3}", "{carry}", "{q}", "{m2}"),
                rv_mac!("{t4}", "{carry}", "{q}", "{m3}"),
                "add {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add {c}, {c}, {c0}",

                // Iter 2: (t2..t4, t0, c) + a[2]*b -> (t2..t4, t0, t1, c)
                "ld {ai}, 16({a})",
                "li {carry}, 0",
                rv_mac!("{t2}", "{carry}", "{ai}", "{b0}"),
                rv_mac!("{t3}", "{carry}", "{ai}", "{b1}"),
                rv_mac!("{t4}", "{carry}", "{ai}", "{b2}"),
                rv_mac!("{t0}", "{carry}", "{ai}", "{b3}"),
                "add {t1}, {carry}, {c}",
                "sltu {c}, {t1}, {c}",

                // Reduce 2 -> (t3, t4, t0, t1, c)
                rv_redc_head!("{t2}", "{m0}", "{carry}"),
                rv_mac!("{t3}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t4}", "{carry}", "{q}", "{m2}"),
                rv_mac!("{t0}", "{carry}", "{q}", "{m3}"),
                "add {t1}, {t1}, {carry}",
                "sltu {c0}, {t1}, {carry}",
                "add {c}, {c}, {c0}",

                // Iter 3: (t3, t4, t0, t1, c) + a[3]*b -> (t3, t4, t0, t1, t2, c)
                "ld {ai}, 24({a})",
                "li {carry}, 0",
                rv_mac!("{t3}", "{carry}", "{ai}", "{b0}"),
                rv_mac!("{t4}", "{carry}", "{ai}", "{b1}"),
                rv_mac!("{t0}", "{carry}", "{ai}", "{b2}"),
                rv_mac!("{t1}", "{carry}", "{ai}", "{b3}"),
                "add {t2}, {carry}, {c}",
                "sltu {c}, {t2}, {c}",

                // Reduce 3 -> (t4, t0, t1, t2, c)
                rv_redc_head!("{t3}", "{m0}", "{carry}"),
                rv_mac!("{t4}", "{carry}", "{q}", "{m1}"),
                rv_mac!("{t0}", "{carry}", "{q}", "{m2}"),
                rv_mac!("{t1}", "{carry}", "{q}", "{m3}"),
                "add {t2}, {t2}, {carry}",
                "sltu {c0}, {t2}, {carry}",
                "add {c}, {c}, {c0}",

                // Branchless final subtraction on (t4, t0, t1, t2) - (m0..m3); ai holds d3.
                "sub {lo}, {t4}, {m0}",
                "sltu {carry}, {t4}, {m0}",
                "sub {hi}, {t0}, {m1}",
                "sltu {c0}, {t0}, {m1}",
                "sltu {c1}, {hi}, {carry}",
                "sub {hi}, {hi}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub {q}, {t1}, {m2}",
                "sltu {c0}, {t1}, {m2}",
                "sltu {c1}, {q}, {carry}",
                "sub {q}, {q}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub {ai}, {t2}, {m3}",
                "sltu {c0}, {t2}, {m3}",
                "sltu {c1}, {ai}, {carry}",
                "sub {ai}, {ai}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sltu {c0}, {c}, {carry}",
                "neg {c0}, {c0}",
                "xor {t4}, {t4}, {lo}",
                "xor {t0}, {t0}, {hi}",
                "xor {t1}, {t1}, {q}",
                "xor {t2}, {t2}, {ai}",
                "and {t4}, {t4}, {c0}",
                "and {t0}, {t0}, {c0}",
                "and {t1}, {t1}, {c0}",
                "and {t2}, {t2}, {c0}",
                "xor {t4}, {t4}, {lo}",
                "xor {t0}, {t0}, {hi}",
                "xor {t1}, {t1}, {q}",
                "xor {t2}, {t2}, {ai}",

                a = in(reg) a.as_ptr(),
                b0 = in(reg) b[0],
                b1 = in(reg) b[1],
                b2 = in(reg) b[2],
                b3 = in(reg) b[3],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m2 = in(reg) m[2],
                m3 = in(reg) m[3],
                m_inv = in(reg) m_inv,
                t4 = out(reg) r0,
                t0 = out(reg) r1,
                t1 = out(reg) r2,
                t2 = out(reg) r3,
                t3 = out(reg) _,
                c = out(reg) _,
                carry = out(reg) _,
                ai = out(reg) _,
                q = out(reg) _,
                lo = out(reg) _,
                hi = out(reg) _,
                c0 = out(reg) _,
                c1 = out(reg) _,
                options(nostack, readonly)
            );
        }
        [r0, r1, r2, r3]
    }

    /// Computes `a^2 * R^-1 mod m` for a 4-limb odd modulus (`a^2 < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a^2 < m * 2^256`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 4-limb RISC-V Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        // SAFETY: `a` aliases both operands cleanly in `mul_4_unchecked`.
        unsafe { Self::mul_4_unchecked(a, a, m, m_inv) }
    }
}

//! `LoongArch64` register-resident fixed-width (`N = 2, 3, 4`) Montgomery
//! multiplication and squaring kernels.
//!
//! Uses `mul.d`/`mulh.du` and flagless `sltu` carry propagation across 31 GPRs
//! with zero stack spills and branchless final conditional subtraction.

use core::arch::asm;

use core_anafis::Limb;

/// `LoongArch64` fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct LoongArch64MontyFixed;

macro_rules! la_mac {
    ($acc:literal, $carry:literal, $x:literal, $y:literal) => {
        concat!(
            "mul.d {lo}, ",
            $x,
            ", ",
            $y,
            "\n",
            "mulh.du {hi}, ",
            $x,
            ", ",
            $y,
            "\n",
            "add.d ",
            $acc,
            ", ",
            $acc,
            ", {lo}\n",
            "sltu {c0}, ",
            $acc,
            ", {lo}\n",
            "add.d ",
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
            "add.d ",
            $carry,
            ", {hi}, {c0}\n",
            "add.d ",
            $carry,
            ", ",
            $carry,
            ", {c1}\n"
        )
    };
}

macro_rules! la_redc_head {
    ($t0:literal, $m0:literal, $carry:literal) => {
        concat!(
            "mul.d {q}, ",
            $t0,
            ", {m_inv}\n",
            "mulh.du ",
            $carry,
            ", {q}, ",
            $m0,
            "\n",
            "sltu {c0}, $zero, ",
            $t0,
            "\n",
            "add.d ",
            $carry,
            ", ",
            $carry,
            ", {c0}\n"
        )
    };
}

impl LoongArch64MontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^128`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb LoongArch64 Montgomery multiplication register-resident"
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
        // SAFETY: references cover 2 initialized 64-bit limbs each.
        unsafe {
            asm!(
                // Iter 0: (t0, t1, t2) = a0 * (b0, b1)
                "mul.d {t0}, {a0}, {b0}",
                "mulh.du {t1}, {a0}, {b0}",
                "mul.d {lo}, {a0}, {b1}",
                "mulh.du {t2}, {a0}, {b1}",
                "add.d {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add.d {t2}, {t2}, {c0}",

                // Reduce 0 -> (t1, t2, c)
                la_redc_head!("{t0}", "{m0}", "{carry}"),
                la_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                "add.d {t2}, {t2}, {carry}",
                "sltu {c}, {t2}, {carry}",

                // Iter 1: (t1, t2, c) + a1 * (b0, b1) -> (t1, t2, t0, c)
                "move {carry}, $zero",
                la_mac!("{t1}", "{carry}", "{a1}", "{b0}"),
                la_mac!("{t2}", "{carry}", "{a1}", "{b1}"),
                "add.d {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t0, c)
                la_redc_head!("{t1}", "{m0}", "{carry}"),
                la_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                "add.d {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Branchless final subtraction using `masknez`/`maskeqz`.
                "sub.d {lo}, {t2}, {m0}",
                "sltu {c0}, {t2}, {m0}",
                "sub.d {hi}, {t0}, {m1}",
                "sltu {c1}, {t0}, {m1}",
                "sltu {carry}, {hi}, {c0}",
                "sub.d {hi}, {hi}, {c0}",
                "or {c0}, {c1}, {carry}",
                "sltu {c0}, {c}, {c0}",                 // 1 iff keep T, 0 iff use T-m
                "maskeqz {t2}, {t2}, {c0}",
                "masknez {lo}, {lo}, {c0}",
                "or {t2}, {t2}, {lo}",
                "maskeqz {t0}, {t0}, {c0}",
                "masknez {hi}, {hi}, {c0}",
                "or {t0}, {t0}, {hi}",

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
        reason = "Inlining keeps 2-limb LoongArch64 Montgomery squaring register-resident"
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
        reason = "Inlining keeps 3-limb LoongArch64 Montgomery multiplication register-resident"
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
                "ld.d {ai}, {a}, 0",
                "mul.d {t0}, {ai}, {b0}",
                "mulh.du {t1}, {ai}, {b0}",
                "mul.d {lo}, {ai}, {b1}",
                "mulh.du {t2}, {ai}, {b1}",
                "add.d {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add.d {t2}, {t2}, {c0}",
                "mul.d {lo}, {ai}, {b2}",
                "mulh.du {t3}, {ai}, {b2}",
                "add.d {t2}, {t2}, {lo}",
                "sltu {c0}, {t2}, {lo}",
                "add.d {t3}, {t3}, {c0}",

                // Reduce 0 -> (t1, t2, t3, c)
                la_redc_head!("{t0}", "{m0}", "{carry}"),
                la_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t2}", "{carry}", "{q}", "{m2}"),
                "add.d {t3}, {t3}, {carry}",
                "sltu {c}, {t3}, {carry}",

                // Iter 1: (t1, t2, t3, c) + a[1]*b -> (t1, t2, t3, t0, c)
                "ld.d {ai}, {a}, 8",
                "move {carry}, $zero",
                la_mac!("{t1}", "{carry}", "{ai}", "{b0}"),
                la_mac!("{t2}", "{carry}", "{ai}", "{b1}"),
                la_mac!("{t3}", "{carry}", "{ai}", "{b2}"),
                "add.d {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t3, t0, c)
                la_redc_head!("{t1}", "{m0}", "{carry}"),
                la_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t3}", "{carry}", "{q}", "{m2}"),
                "add.d {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Iter 2: (t2, t3, t0, c) + a[2]*b -> (t2, t3, t0, t1, c)
                "ld.d {ai}, {a}, 16",
                "move {carry}, $zero",
                la_mac!("{t2}", "{carry}", "{ai}", "{b0}"),
                la_mac!("{t3}", "{carry}", "{ai}", "{b1}"),
                la_mac!("{t0}", "{carry}", "{ai}", "{b2}"),
                "add.d {t1}, {carry}, {c}",
                "sltu {c}, {t1}, {c}",

                // Reduce 2 -> (t3, t0, t1, c)
                la_redc_head!("{t2}", "{m0}", "{carry}"),
                la_mac!("{t3}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t0}", "{carry}", "{q}", "{m2}"),
                "add.d {t1}, {t1}, {carry}",
                "sltu {c0}, {t1}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Branchless final subtraction using `masknez`/`maskeqz`.
                "sub.d {lo}, {t3}, {m0}",
                "sltu {carry}, {t3}, {m0}",
                "sub.d {hi}, {t0}, {m1}",
                "sltu {c0}, {t0}, {m1}",
                "sltu {c1}, {hi}, {carry}",
                "sub.d {hi}, {hi}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub.d {q}, {t1}, {m2}",
                "sltu {c0}, {t1}, {m2}",
                "sltu {c1}, {q}, {carry}",
                "sub.d {q}, {q}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sltu {c0}, {c}, {carry}",
                "maskeqz {t3}, {t3}, {c0}",
                "masknez {lo}, {lo}, {c0}",
                "or {t3}, {t3}, {lo}",
                "maskeqz {t0}, {t0}, {c0}",
                "masknez {hi}, {hi}, {c0}",
                "or {t0}, {t0}, {hi}",
                "maskeqz {t1}, {t1}, {c0}",
                "masknez {q}, {q}, {c0}",
                "or {t1}, {t1}, {q}",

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
        reason = "Inlining keeps 3-limb LoongArch64 Montgomery squaring register-resident"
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
        reason = "Inlining keeps 4-limb LoongArch64 rotating CIOS spill-free across 23 GPRs"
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
                "ld.d {ai}, {a}, 0",
                "mul.d {t0}, {ai}, {b0}",
                "mulh.du {t1}, {ai}, {b0}",
                "mul.d {lo}, {ai}, {b1}",
                "mulh.du {t2}, {ai}, {b1}",
                "add.d {t1}, {t1}, {lo}",
                "sltu {c0}, {t1}, {lo}",
                "add.d {t2}, {t2}, {c0}",
                "mul.d {lo}, {ai}, {b2}",
                "mulh.du {t3}, {ai}, {b2}",
                "add.d {t2}, {t2}, {lo}",
                "sltu {c0}, {t2}, {lo}",
                "add.d {t3}, {t3}, {c0}",
                "mul.d {lo}, {ai}, {b3}",
                "mulh.du {t4}, {ai}, {b3}",
                "add.d {t3}, {t3}, {lo}",
                "sltu {c0}, {t3}, {lo}",
                "add.d {t4}, {t4}, {c0}",

                // Reduce 0 -> (t1, t2, t3, t4, c)
                la_redc_head!("{t0}", "{m0}", "{carry}"),
                la_mac!("{t1}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t2}", "{carry}", "{q}", "{m2}"),
                la_mac!("{t3}", "{carry}", "{q}", "{m3}"),
                "add.d {t4}, {t4}, {carry}",
                "sltu {c}, {t4}, {carry}",

                // Iter 1: (t1..t4, c) + a[1]*b -> (t1..t4, t0, c)
                "ld.d {ai}, {a}, 8",
                "move {carry}, $zero",
                la_mac!("{t1}", "{carry}", "{ai}", "{b0}"),
                la_mac!("{t2}", "{carry}", "{ai}", "{b1}"),
                la_mac!("{t3}", "{carry}", "{ai}", "{b2}"),
                la_mac!("{t4}", "{carry}", "{ai}", "{b3}"),
                "add.d {t0}, {carry}, {c}",
                "sltu {c}, {t0}, {c}",

                // Reduce 1 -> (t2, t3, t4, t0, c)
                la_redc_head!("{t1}", "{m0}", "{carry}"),
                la_mac!("{t2}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t3}", "{carry}", "{q}", "{m2}"),
                la_mac!("{t4}", "{carry}", "{q}", "{m3}"),
                "add.d {t0}, {t0}, {carry}",
                "sltu {c0}, {t0}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Iter 2: (t2..t4, t0, c) + a[2]*b -> (t2..t4, t0, t1, c)
                "ld.d {ai}, {a}, 16",
                "move {carry}, $zero",
                la_mac!("{t2}", "{carry}", "{ai}", "{b0}"),
                la_mac!("{t3}", "{carry}", "{ai}", "{b1}"),
                la_mac!("{t4}", "{carry}", "{ai}", "{b2}"),
                la_mac!("{t0}", "{carry}", "{ai}", "{b3}"),
                "add.d {t1}, {carry}, {c}",
                "sltu {c}, {t1}, {c}",

                // Reduce 2 -> (t3, t4, t0, t1, c)
                la_redc_head!("{t2}", "{m0}", "{carry}"),
                la_mac!("{t3}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t4}", "{carry}", "{q}", "{m2}"),
                la_mac!("{t0}", "{carry}", "{q}", "{m3}"),
                "add.d {t1}, {t1}, {carry}",
                "sltu {c0}, {t1}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Iter 3: (t3, t4, t0, t1, c) + a[3]*b -> (t3, t4, t0, t1, t2, c)
                "ld.d {ai}, {a}, 24",
                "move {carry}, $zero",
                la_mac!("{t3}", "{carry}", "{ai}", "{b0}"),
                la_mac!("{t4}", "{carry}", "{ai}", "{b1}"),
                la_mac!("{t0}", "{carry}", "{ai}", "{b2}"),
                la_mac!("{t1}", "{carry}", "{ai}", "{b3}"),
                "add.d {t2}, {carry}, {c}",
                "sltu {c}, {t2}, {c}",

                // Reduce 3 -> (t4, t0, t1, t2, c)
                la_redc_head!("{t3}", "{m0}", "{carry}"),
                la_mac!("{t4}", "{carry}", "{q}", "{m1}"),
                la_mac!("{t0}", "{carry}", "{q}", "{m2}"),
                la_mac!("{t1}", "{carry}", "{q}", "{m3}"),
                "add.d {t2}, {t2}, {carry}",
                "sltu {c0}, {t2}, {carry}",
                "add.d {c}, {c}, {c0}",

                // Branchless final subtraction using `masknez`/`maskeqz`; ai holds d3.
                "sub.d {lo}, {t4}, {m0}",
                "sltu {carry}, {t4}, {m0}",
                "sub.d {hi}, {t0}, {m1}",
                "sltu {c0}, {t0}, {m1}",
                "sltu {c1}, {hi}, {carry}",
                "sub.d {hi}, {hi}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub.d {q}, {t1}, {m2}",
                "sltu {c0}, {t1}, {m2}",
                "sltu {c1}, {q}, {carry}",
                "sub.d {q}, {q}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sub.d {ai}, {t2}, {m3}",
                "sltu {c0}, {t2}, {m3}",
                "sltu {c1}, {ai}, {carry}",
                "sub.d {ai}, {ai}, {carry}",
                "or {carry}, {c0}, {c1}",
                "sltu {c0}, {c}, {carry}",
                "maskeqz {t4}, {t4}, {c0}",
                "masknez {lo}, {lo}, {c0}",
                "or {t4}, {t4}, {lo}",
                "maskeqz {t0}, {t0}, {c0}",
                "masknez {hi}, {hi}, {c0}",
                "or {t0}, {t0}, {hi}",
                "maskeqz {t1}, {t1}, {c0}",
                "masknez {q}, {q}, {c0}",
                "or {t1}, {t1}, {q}",
                "maskeqz {t2}, {t2}, {c0}",
                "masknez {ai}, {ai}, {c0}",
                "or {t2}, {t2}, {ai}",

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
        reason = "Inlining keeps 4-limb LoongArch64 Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        // SAFETY: `a` aliases both operands cleanly in `mul_4_unchecked`.
        unsafe { Self::mul_4_unchecked(a, a, m, m_inv) }
    }
}

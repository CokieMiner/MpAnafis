//! `PowerPC64` POWER9/POWER10 register-resident fixed-width (`N = 2, 3, 4`)
//! Montgomery multiplication and squaring kernels using `maddld`/`maddhdu`.
//!
//! Each fused `maddld`/`maddhdu` pair adds the existing accumulator limb into
//! the 128-bit product before a single `addc`/`adde` carry chain, halving carry
//! propagation relative to separate multiply-then-add sequences.

use core::arch::asm;

use core_anafis::Limb;

/// `PowerPC64` POWER9/10 fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct Power9MontyFixed;

impl Power9MontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^128`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb POWER9 Montgomery multiplication register-resident inside inline exponentiation"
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
        // SAFETY: references cover 2 initialized 64-bit limbs each; dispatch proves POWER9+.
        // Two fused CIOS steps leave `(t2, t3) + t0 * B^2 < 2m`; branchless `subfc`/`subfe`
        // mask selects `T - m` iff `T >= m`.
        unsafe {
            asm!(
                "li {zero}, 0",
                // Iter 0: (t0, t1, t2) = a0 * (b0, b1)
                "maddld {t0}, {a0}, {b0}, {zero}",
                "maddhdu {h0}, {a0}, {b0}, {zero}",
                "maddld {t1}, {a0}, {b1}, {h0}",
                "maddhdu {t2}, {a0}, {b1}, {h0}",

                // Reduce 0: q = t0 * m_inv -> (t1, t2, c=t3)
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {h1}, {q}, {m1}, {t1}",
                "addc {t1}, {l1}, {h0}",
                "adde {t2}, {t2}, {h1}",
                "addze {t3}, {zero}",

                // Iter 1: (t1, t2, c=t3) + a1 * (b0, b1) -> (t1, t2, t3, t0)
                "maddld {l0}, {a1}, {b0}, {t1}",
                "maddhdu {h0}, {a1}, {b0}, {t1}",
                "maddld {l1}, {a1}, {b1}, {t2}",
                "maddhdu {h1}, {a1}, {b1}, {t2}",
                "mr {t1}, {l0}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {t3}, {h1}",
                "addze {t0}, {zero}",

                // Reduce 1: q = t1 * m_inv -> (t2, t3, c=t0)
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {h1}, {q}, {m1}, {t2}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {t3}, {h1}",
                "addze {t0}, {t0}",

                // Branchless subtraction: mask = 0 if T >= m else !0.
                "subfc {l0}, {m0}, {t2}",
                "subfe {l1}, {m1}, {t3}",
                "subfe {h0}, {zero}, {t0}",
                "subfe {h1}, {zero}, {zero}",
                "xor {t2}, {t2}, {l0}",
                "xor {t3}, {t3}, {l1}",
                "and {t2}, {t2}, {h1}",
                "and {t3}, {t3}, {h1}",
                "xor {t2}, {t2}, {l0}",
                "xor {t3}, {t3}, {l1}",

                a0 = in(reg) a[0],
                a1 = in(reg) a[1],
                b0 = in(reg) b[0],
                b1 = in(reg) b[1],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m_inv = in(reg) m_inv,
                t2 = out(reg) r0,
                t3 = out(reg) r1,
                t0 = out(reg) _,
                t1 = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                out("xer") _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1]
    }

    /// Computes `a^2 * R^-1 mod m` for a 2-limb odd modulus (`a^2 < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^128`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb POWER9 Montgomery squaring register-resident inside inline exponentiation"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        let r0: Limb;
        let r1: Limb;
        // SAFETY: references cover 2 initialized 64-bit limbs each; dispatch proves POWER9+.
        unsafe {
            asm!(
                "li {zero}, 0",
                // Exact 4-limb square a^2 in (t0, t1, t2, t3).
                "mulld {t1}, {a0}, {a1}",
                "mulhdu {t2}, {a0}, {a1}",
                "addc {t1}, {t1}, {t1}",
                "adde {t2}, {t2}, {t2}",
                "addze {t3}, {zero}",
                "mulld {t0}, {a0}, {a0}",
                "mulhdu {l0}, {a0}, {a0}",
                "mulld {l1}, {a1}, {a1}",
                "mulhdu {h1}, {a1}, {a1}",
                "addc {t1}, {t1}, {l0}",
                "adde {t2}, {t2}, {l1}",
                "adde {t3}, {t3}, {h1}",

                // Row 0: cancel t0 -> pending0 in p.
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {h1}, {q}, {m1}, {t1}",
                "addc {t1}, {l1}, {h0}",
                "adde {t2}, {t2}, {h1}",
                "addze {p}, {zero}",

                // Row 1: cancel t1, merge p into t3 -> final carry in p.
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {h1}, {q}, {m1}, {t2}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {t3}, {h1}",
                "addze {l0}, {zero}",
                "addc {t3}, {t3}, {p}",
                "addze {p}, {l0}",

                // Branchless subtraction.
                "subfc {l0}, {m0}, {t2}",
                "subfe {l1}, {m1}, {t3}",
                "subfe {h0}, {zero}, {p}",
                "subfe {h1}, {zero}, {zero}",
                "xor {t2}, {t2}, {l0}",
                "xor {t3}, {t3}, {l1}",
                "and {t2}, {t2}, {h1}",
                "and {t3}, {t3}, {h1}",
                "xor {t2}, {t2}, {l0}",
                "xor {t3}, {t3}, {l1}",

                a0 = in(reg) a[0],
                a1 = in(reg) a[1],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m_inv = in(reg) m_inv,
                t2 = out(reg) r0,
                t3 = out(reg) r1,
                t0 = out(reg) _,
                t1 = out(reg) _,
                p = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                out("xer") _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1]
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^192`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb POWER9 rotating CIOS register-resident inside inline exponentiation"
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
        // SAFETY: references cover 3 initialized 64-bit limbs each; dispatch proves POWER9+.
        unsafe {
            asm!(
                "li {zero}, 0",
                // Iter 0: (t0, t1, t2, t3) = a[0] * b[0..3]
                "ld {q}, 0({a})",
                "maddld {t0}, {q}, {b0}, {zero}",
                "maddhdu {h0}, {q}, {b0}, {zero}",
                "maddld {t1}, {q}, {b1}, {h0}",
                "maddhdu {h1}, {q}, {b1}, {h0}",
                "maddld {t2}, {q}, {b2}, {h1}",
                "maddhdu {t3}, {q}, {b2}, {h1}",

                // Reduce 0 -> (t1, t2, t3), c = t4
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {h1}, {q}, {m1}, {t1}",
                "maddld {l2}, {q}, {m2}, {t2}",
                "maddhdu {h2}, {q}, {m2}, {t2}",
                "addc {t1}, {l1}, {h0}",
                "adde {t2}, {l2}, {h1}",
                "adde {t3}, {t3}, {h2}",
                "addze {t4}, {zero}",

                // Iter 1: (t1, t2, t3, c=t4) + a[1] * b -> (t1..t4, t0)
                "ld {q}, 8({a})",
                "maddld {l0}, {q}, {b0}, {t1}",
                "maddhdu {h0}, {q}, {b0}, {t1}",
                "maddld {l1}, {q}, {b1}, {t2}",
                "maddhdu {h1}, {q}, {b1}, {t2}",
                "maddld {l2}, {q}, {b2}, {t3}",
                "maddhdu {h2}, {q}, {b2}, {t3}",
                "mr {t1}, {l0}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {l2}, {h1}",
                "adde {t4}, {t4}, {h2}",
                "addze {t0}, {zero}",

                // Reduce 1 -> (t2, t3, t4), c = t0
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {h1}, {q}, {m1}, {t2}",
                "maddld {l2}, {q}, {m2}, {t3}",
                "maddhdu {h2}, {q}, {m2}, {t3}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {l2}, {h1}",
                "adde {t4}, {t4}, {h2}",
                "addze {t0}, {t0}",

                // Iter 2: (t2, t3, t4, c=t0) + a[2] * b -> (t2..t4, t0, t1)
                "ld {q}, 16({a})",
                "maddld {l0}, {q}, {b0}, {t2}",
                "maddhdu {h0}, {q}, {b0}, {t2}",
                "maddld {l1}, {q}, {b1}, {t3}",
                "maddhdu {h1}, {q}, {b1}, {t3}",
                "maddld {l2}, {q}, {b2}, {t4}",
                "maddhdu {h2}, {q}, {b2}, {t4}",
                "mr {t2}, {l0}",
                "addc {t3}, {l1}, {h0}",
                "adde {t4}, {l2}, {h1}",
                "adde {t0}, {t0}, {h2}",
                "addze {t1}, {zero}",

                // Reduce 2 -> (t3, t4, t0), c = t1
                "mulld {q}, {t2}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t2}",
                "maddld {l1}, {q}, {m1}, {t3}",
                "maddhdu {h1}, {q}, {m1}, {t3}",
                "maddld {l2}, {q}, {m2}, {t4}",
                "maddhdu {h2}, {q}, {m2}, {t4}",
                "addc {t3}, {l1}, {h0}",
                "adde {t4}, {l2}, {h1}",
                "adde {t0}, {t0}, {h2}",
                "addze {t1}, {t1}",

                // Branchless subtraction.
                "subfc {l0}, {m0}, {t3}",
                "subfe {l1}, {m1}, {t4}",
                "subfe {l2}, {m2}, {t0}",
                "subfe {h0}, {zero}, {t1}",
                "subfe {h1}, {zero}, {zero}",
                "xor {t3}, {t3}, {l0}",
                "xor {t4}, {t4}, {l1}",
                "xor {t0}, {t0}, {l2}",
                "and {t3}, {t3}, {h1}",
                "and {t4}, {t4}, {h1}",
                "and {t0}, {t0}, {h1}",
                "xor {t3}, {t3}, {l0}",
                "xor {t4}, {t4}, {l1}",
                "xor {t0}, {t0}, {l2}",

                a = in(reg_nonzero) a.as_ptr(),
                b0 = in(reg) b[0],
                b1 = in(reg) b[1],
                b2 = in(reg) b[2],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m2 = in(reg) m[2],
                m_inv = in(reg) m_inv,
                t3 = out(reg) r0,
                t4 = out(reg) r1,
                t0 = out(reg) r2,
                t1 = out(reg) _,
                t2 = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                h2 = out(reg) _,
                out("xer") _,
                options(nostack, readonly)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a^2 * R^-1 mod m` for a 3-limb odd modulus (`a^2 < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^192`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb POWER9 Montgomery squaring register-resident inside inline exponentiation"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        // SAFETY: references cover 3 initialized 64-bit limbs each; dispatch proves POWER9+.
        unsafe {
            asm!(
                "li {zero}, 0",
                // Exact 6-limb square a^2 in (t0..t5).
                "mulld {t1}, {a0}, {a1}",
                "mulhdu {h0}, {a0}, {a1}",
                "mulld {l0}, {a0}, {a2}",
                "mulhdu {t3}, {a0}, {a2}",
                "mulld {l1}, {a1}, {a2}",
                "mulhdu {t4}, {a1}, {a2}",
                "addc {t2}, {h0}, {l0}",
                "adde {t3}, {t3}, {l1}",
                "addze {t4}, {t4}",
                "addc {t1}, {t1}, {t1}",
                "adde {t2}, {t2}, {t2}",
                "adde {t3}, {t3}, {t3}",
                "adde {t4}, {t4}, {t4}",
                "addze {t5}, {zero}",
                "mulld {t0}, {a0}, {a0}",
                "mulhdu {l0}, {a0}, {a0}",
                "mulld {l1}, {a1}, {a1}",
                "mulhdu {l2}, {a1}, {a1}",
                "mulld {h0}, {a2}, {a2}",
                "mulhdu {h1}, {a2}, {a2}",
                "addc {t1}, {t1}, {l0}",
                "adde {t2}, {t2}, {l1}",
                "adde {t3}, {t3}, {l2}",
                "adde {t4}, {t4}, {h0}",
                "adde {t5}, {t5}, {h1}",

                // Row 0: cancel t0 -> pending0 in p.
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {h1}, {q}, {m1}, {t1}",
                "maddld {l2}, {q}, {m2}, {t2}",
                "maddhdu {h2}, {q}, {m2}, {t2}",
                "addc {t1}, {l1}, {h0}",
                "adde {t2}, {l2}, {h1}",
                "adde {t3}, {t3}, {h2}",
                "addze {p}, {zero}",

                // Row 1: cancel t1, merge p into t4 -> pending1 in p.
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {h1}, {q}, {m1}, {t2}",
                "maddld {l2}, {q}, {m2}, {t3}",
                "maddhdu {h2}, {q}, {m2}, {t3}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {l2}, {h1}",
                "adde {t4}, {t4}, {h2}",
                "addze {l0}, {zero}",
                "addc {t4}, {t4}, {p}",
                "addze {p}, {l0}",

                // Row 2: cancel t2, merge p into t5 -> final carry in p.
                "mulld {q}, {t2}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t2}",
                "maddld {l1}, {q}, {m1}, {t3}",
                "maddhdu {h1}, {q}, {m1}, {t3}",
                "maddld {l2}, {q}, {m2}, {t4}",
                "maddhdu {h2}, {q}, {m2}, {t4}",
                "addc {t3}, {l1}, {h0}",
                "adde {t4}, {l2}, {h1}",
                "adde {t5}, {t5}, {h2}",
                "addze {l0}, {zero}",
                "addc {t5}, {t5}, {p}",
                "addze {p}, {l0}",

                // Branchless subtraction.
                "subfc {l0}, {m0}, {t3}",
                "subfe {l1}, {m1}, {t4}",
                "subfe {l2}, {m2}, {t5}",
                "subfe {h0}, {zero}, {p}",
                "subfe {h1}, {zero}, {zero}",
                "xor {t3}, {t3}, {l0}",
                "xor {t4}, {t4}, {l1}",
                "xor {t5}, {t5}, {l2}",
                "and {t3}, {t3}, {h1}",
                "and {t4}, {t4}, {h1}",
                "and {t5}, {t5}, {h1}",
                "xor {t3}, {t3}, {l0}",
                "xor {t4}, {t4}, {l1}",
                "xor {t5}, {t5}, {l2}",

                a0 = in(reg) a[0],
                a1 = in(reg) a[1],
                a2 = in(reg) a[2],
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m2 = in(reg) m[2],
                m_inv = in(reg) m_inv,
                t3 = out(reg) r0,
                t4 = out(reg) r1,
                t5 = out(reg) r2,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                p = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                h2 = out(reg) _,
                out("xer") _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^256`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb POWER9 rotating CIOS register-resident inside inline exponentiation"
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
        // SAFETY: references cover 4 initialized 64-bit limbs each; dispatch proves POWER9+.
        // 24 GPRs fit cleanly in PowerPC64's 28 usable GPRs with zero stack spills.
        unsafe {
            asm!(
                "li {zero}, 0",
                // Iter 0: (t0..t4) = a[0] * b[0..4]
                "ld {q}, 0({a})",
                "maddld {t0}, {q}, {b0}, {zero}",
                "maddhdu {h0}, {q}, {b0}, {zero}",
                "maddld {t1}, {q}, {b1}, {h0}",
                "maddhdu {h1}, {q}, {b1}, {h0}",
                "maddld {t2}, {q}, {b2}, {h1}",
                "maddhdu {h2}, {q}, {b2}, {h1}",
                "maddld {t3}, {q}, {b3}, {h2}",
                "maddhdu {t4}, {q}, {b3}, {h2}",

                // Reduce 0 -> (t1, t2, t3, t4), c = t5
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {h1}, {q}, {m1}, {t1}",
                "maddld {l2}, {q}, {m2}, {t2}",
                "maddhdu {h2}, {q}, {m2}, {t2}",
                "maddld {l3}, {q}, {m3}, {t3}",
                "maddhdu {h3}, {q}, {m3}, {t3}",
                "addc {t1}, {l1}, {h0}",
                "adde {t2}, {l2}, {h1}",
                "adde {t3}, {l3}, {h2}",
                "adde {t4}, {t4}, {h3}",
                "addze {t5}, {zero}",

                // Iter 1: (t1..t4, c=t5) + a[1] * b -> (t1..t5, t0)
                "ld {q}, 8({a})",
                "maddld {l0}, {q}, {b0}, {t1}",
                "maddhdu {h0}, {q}, {b0}, {t1}",
                "maddld {l1}, {q}, {b1}, {t2}",
                "maddhdu {h1}, {q}, {b1}, {t2}",
                "maddld {l2}, {q}, {b2}, {t3}",
                "maddhdu {h2}, {q}, {b2}, {t3}",
                "maddld {l3}, {q}, {b3}, {t4}",
                "maddhdu {h3}, {q}, {b3}, {t4}",
                "mr {t1}, {l0}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {l2}, {h1}",
                "adde {t4}, {l3}, {h2}",
                "adde {t5}, {t5}, {h3}",
                "addze {t0}, {zero}",

                // Reduce 1 -> (t2, t3, t4, t5), c = t0
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {h1}, {q}, {m1}, {t2}",
                "maddld {l2}, {q}, {m2}, {t3}",
                "maddhdu {h2}, {q}, {m2}, {t3}",
                "maddld {l3}, {q}, {m3}, {t4}",
                "maddhdu {h3}, {q}, {m3}, {t4}",
                "addc {t2}, {l1}, {h0}",
                "adde {t3}, {l2}, {h1}",
                "adde {t4}, {l3}, {h2}",
                "adde {t5}, {t5}, {h3}",
                "addze {t0}, {t0}",

                // Iter 2: (t2..t5, c=t0) + a[2] * b -> (t2..t5, t0, t1)
                "ld {q}, 16({a})",
                "maddld {l0}, {q}, {b0}, {t2}",
                "maddhdu {h0}, {q}, {b0}, {t2}",
                "maddld {l1}, {q}, {b1}, {t3}",
                "maddhdu {h1}, {q}, {b1}, {t3}",
                "maddld {l2}, {q}, {b2}, {t4}",
                "maddhdu {h2}, {q}, {b2}, {t4}",
                "maddld {l3}, {q}, {b3}, {t5}",
                "maddhdu {h3}, {q}, {b3}, {t5}",
                "mr {t2}, {l0}",
                "addc {t3}, {l1}, {h0}",
                "adde {t4}, {l2}, {h1}",
                "adde {t5}, {l3}, {h2}",
                "adde {t0}, {t0}, {h3}",
                "addze {t1}, {zero}",

                // Reduce 2 -> (t3, t4, t5, t0), c = t1
                "mulld {q}, {t2}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t2}",
                "maddld {l1}, {q}, {m1}, {t3}",
                "maddhdu {h1}, {q}, {m1}, {t3}",
                "maddld {l2}, {q}, {m2}, {t4}",
                "maddhdu {h2}, {q}, {m2}, {t4}",
                "maddld {l3}, {q}, {m3}, {t5}",
                "maddhdu {h3}, {q}, {m3}, {t5}",
                "addc {t3}, {l1}, {h0}",
                "adde {t4}, {l2}, {h1}",
                "adde {t5}, {l3}, {h2}",
                "adde {t0}, {t0}, {h3}",
                "addze {t1}, {t1}",

                // Iter 3: (t3..t5, t0, c=t1) + a[3] * b -> (t3..t5, t0, t1, t2)
                "ld {q}, 24({a})",
                "maddld {l0}, {q}, {b0}, {t3}",
                "maddhdu {h0}, {q}, {b0}, {t3}",
                "maddld {l1}, {q}, {b1}, {t4}",
                "maddhdu {h1}, {q}, {b1}, {t4}",
                "maddld {l2}, {q}, {b2}, {t5}",
                "maddhdu {h2}, {q}, {b2}, {t5}",
                "maddld {l3}, {q}, {b3}, {t0}",
                "maddhdu {h3}, {q}, {b3}, {t0}",
                "mr {t3}, {l0}",
                "addc {t4}, {l1}, {h0}",
                "adde {t5}, {l2}, {h1}",
                "adde {t0}, {l3}, {h2}",
                "adde {t1}, {t1}, {h3}",
                "addze {t2}, {zero}",

                // Reduce 3 -> (t4, t5, t0, t1), c = t2
                "mulld {q}, {t3}, {m_inv}",
                "maddhdu {h0}, {q}, {m0}, {t3}",
                "maddld {l1}, {q}, {m1}, {t4}",
                "maddhdu {h1}, {q}, {m1}, {t4}",
                "maddld {l2}, {q}, {m2}, {t5}",
                "maddhdu {h2}, {q}, {m2}, {t5}",
                "maddld {l3}, {q}, {m3}, {t0}",
                "maddhdu {h3}, {q}, {m3}, {t0}",
                "addc {t4}, {l1}, {h0}",
                "adde {t5}, {l2}, {h1}",
                "adde {t0}, {l3}, {h2}",
                "adde {t1}, {t1}, {h3}",
                "addze {t2}, {t2}",

                // Branchless subtraction.
                "subfc {l0}, {m0}, {t4}",
                "subfe {l1}, {m1}, {t5}",
                "subfe {l2}, {m2}, {t0}",
                "subfe {l3}, {m3}, {t1}",
                "subfe {h0}, {zero}, {t2}",
                "subfe {h1}, {zero}, {zero}",
                "xor {t4}, {t4}, {l0}",
                "xor {t5}, {t5}, {l1}",
                "xor {t0}, {t0}, {l2}",
                "xor {t1}, {t1}, {l3}",
                "and {t4}, {t4}, {h1}",
                "and {t5}, {t5}, {h1}",
                "and {t0}, {t0}, {h1}",
                "and {t1}, {t1}, {h1}",
                "xor {t4}, {t4}, {l0}",
                "xor {t5}, {t5}, {l1}",
                "xor {t0}, {t0}, {l2}",
                "xor {t1}, {t1}, {l3}",

                a = in(reg_nonzero) a.as_ptr(),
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
                t5 = out(reg) r1,
                t0 = out(reg) r2,
                t1 = out(reg) r3,
                t2 = out(reg) _,
                t3 = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                l3 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                h2 = out(reg) _,
                h3 = out(reg) _,
                out("xer") _,
                options(nostack, readonly)
            );
        }
        [r0, r1, r2, r3]
    }

    /// Computes `a^2 * R^-1 mod m` for a 4-limb odd modulus (`a^2 < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^256`,
    /// and the executing CPU must support Power ISA 3.0 (`maddld`/`maddhdu`).
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb POWER9 Montgomery squaring register-resident inside inline exponentiation"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        let r3: Limb;
        // SAFETY: references cover 4 initialized 64-bit limbs each; dispatch proves POWER9+.
        // Step 1 forms exact 8-limb `a^2` in `(t0..t7)`; then `a0..a3` are dead and reused
        // as high-half `maddhdu` scratch across the 4 REDC rows (23 GPRs total, 0 spills).
        unsafe {
            asm!(
                "li {zero}, 0",
                // Exact 8-limb square a^2 in (t0..t7).
                "mulld {t1}, {a0}, {a1}",
                "mulhdu {t2}, {a0}, {a1}",
                "mulld {l0}, {a0}, {a2}",
                "mulhdu {t3}, {a0}, {a2}",
                "mulld {l1}, {a0}, {a3}",
                "mulhdu {t4}, {a0}, {a3}",
                "addc {t2}, {t2}, {l0}",
                "adde {t3}, {t3}, {l1}",
                "addze {t4}, {t4}",

                "mulld {l0}, {a1}, {a2}",
                "mulhdu {l1}, {a1}, {a2}",
                "mulld {l2}, {a1}, {a3}",
                "mulhdu {t5}, {a1}, {a3}",
                "addc {l1}, {l1}, {l2}",
                "addze {t5}, {t5}",
                "addc {t3}, {t3}, {l0}",
                "adde {t4}, {t4}, {l1}",
                "addze {t5}, {t5}",

                "mulld {l0}, {a2}, {a3}",
                "mulhdu {t6}, {a2}, {a3}",
                "addc {t5}, {t5}, {l0}",
                "addze {t6}, {t6}",

                "addc {t1}, {t1}, {t1}",
                "adde {t2}, {t2}, {t2}",
                "adde {t3}, {t3}, {t3}",
                "adde {t4}, {t4}, {t4}",
                "adde {t5}, {t5}, {t5}",
                "adde {t6}, {t6}, {t6}",
                "addze {t7}, {zero}",

                "mulld {t0}, {a0}, {a0}",
                "mulhdu {l0}, {a0}, {a0}",
                "mulld {l1}, {a1}, {a1}",
                "mulhdu {l2}, {a1}, {a1}",
                "mulld {l3}, {a2}, {a2}",
                "mulhdu {p}, {a2}, {a2}",
                "mulld {q}, {a3}, {a3}",
                "mulhdu {a0}, {a3}, {a3}",
                "addc {t1}, {t1}, {l0}",
                "adde {t2}, {t2}, {l1}",
                "adde {t3}, {t3}, {l2}",
                "adde {t4}, {t4}, {l3}",
                "adde {t5}, {t5}, {p}",
                "adde {t6}, {t6}, {q}",
                "adde {t7}, {t7}, {a0}",

                // 4 REDC rows; a0..a3 are now dead and hold `maddhdu` highs.
                // Row 0: cancel t0 -> pending0 in p.
                "mulld {q}, {t0}, {m_inv}",
                "maddhdu {a0}, {q}, {m0}, {t0}",
                "maddld {l1}, {q}, {m1}, {t1}",
                "maddhdu {a1}, {q}, {m1}, {t1}",
                "maddld {l2}, {q}, {m2}, {t2}",
                "maddhdu {a2}, {q}, {m2}, {t2}",
                "maddld {l3}, {q}, {m3}, {t3}",
                "maddhdu {a3}, {q}, {m3}, {t3}",
                "addc {t1}, {l1}, {a0}",
                "adde {t2}, {l2}, {a1}",
                "adde {t3}, {l3}, {a2}",
                "adde {t4}, {t4}, {a3}",
                "addze {p}, {zero}",

                // Row 1: cancel t1, merge p into t5 -> pending1 in p.
                "mulld {q}, {t1}, {m_inv}",
                "maddhdu {a0}, {q}, {m0}, {t1}",
                "maddld {l1}, {q}, {m1}, {t2}",
                "maddhdu {a1}, {q}, {m1}, {t2}",
                "maddld {l2}, {q}, {m2}, {t3}",
                "maddhdu {a2}, {q}, {m2}, {t3}",
                "maddld {l3}, {q}, {m3}, {t4}",
                "maddhdu {a3}, {q}, {m3}, {t4}",
                "addc {t2}, {l1}, {a0}",
                "adde {t3}, {l2}, {a1}",
                "adde {t4}, {l3}, {a2}",
                "adde {t5}, {t5}, {a3}",
                "addze {l0}, {zero}",
                "addc {t5}, {t5}, {p}",
                "addze {p}, {l0}",

                // Row 2: cancel t2, merge p into t6 -> pending2 in p.
                "mulld {q}, {t2}, {m_inv}",
                "maddhdu {a0}, {q}, {m0}, {t2}",
                "maddld {l1}, {q}, {m1}, {t3}",
                "maddhdu {a1}, {q}, {m1}, {t3}",
                "maddld {l2}, {q}, {m2}, {t4}",
                "maddhdu {a2}, {q}, {m2}, {t4}",
                "maddld {l3}, {q}, {m3}, {t5}",
                "maddhdu {a3}, {q}, {m3}, {t5}",
                "addc {t3}, {l1}, {a0}",
                "adde {t4}, {l2}, {a1}",
                "adde {t5}, {l3}, {a2}",
                "adde {t6}, {t6}, {a3}",
                "addze {l0}, {zero}",
                "addc {t6}, {t6}, {p}",
                "addze {p}, {l0}",

                // Row 3: cancel t3, merge p into t7 -> final carry in p.
                "mulld {q}, {t3}, {m_inv}",
                "maddhdu {a0}, {q}, {m0}, {t3}",
                "maddld {l1}, {q}, {m1}, {t4}",
                "maddhdu {a1}, {q}, {m1}, {t4}",
                "maddld {l2}, {q}, {m2}, {t5}",
                "maddhdu {a2}, {q}, {m2}, {t5}",
                "maddld {l3}, {q}, {m3}, {t6}",
                "maddhdu {a3}, {q}, {m3}, {t6}",
                "addc {t4}, {l1}, {a0}",
                "adde {t5}, {l2}, {a1}",
                "adde {t6}, {l3}, {a2}",
                "adde {t7}, {t7}, {a3}",
                "addze {l0}, {zero}",
                "addc {t7}, {t7}, {p}",
                "addze {p}, {l0}",

                // Branchless subtraction.
                "subfc {l0}, {m0}, {t4}",
                "subfe {l1}, {m1}, {t5}",
                "subfe {l2}, {m2}, {t6}",
                "subfe {l3}, {m3}, {t7}",
                "subfe {a0}, {zero}, {p}",
                "subfe {a1}, {zero}, {zero}",
                "xor {t4}, {t4}, {l0}",
                "xor {t5}, {t5}, {l1}",
                "xor {t6}, {t6}, {l2}",
                "xor {t7}, {t7}, {l3}",
                "and {t4}, {t4}, {a1}",
                "and {t5}, {t5}, {a1}",
                "and {t6}, {t6}, {a1}",
                "and {t7}, {t7}, {a1}",
                "xor {t4}, {t4}, {l0}",
                "xor {t5}, {t5}, {l1}",
                "xor {t6}, {t6}, {l2}",
                "xor {t7}, {t7}, {l3}",

                a0 = inout(reg) a[0] => _,
                a1 = inout(reg) a[1] => _,
                a2 = inout(reg) a[2] => _,
                a3 = inout(reg) a[3] => _,
                m0 = in(reg) m[0],
                m1 = in(reg) m[1],
                m2 = in(reg) m[2],
                m3 = in(reg) m[3],
                m_inv = in(reg) m_inv,
                t4 = out(reg) r0,
                t5 = out(reg) r1,
                t6 = out(reg) r2,
                t7 = out(reg) r3,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                p = out(reg) _,
                zero = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                l3 = out(reg) _,
                out("xer") _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1, r2, r3]
    }
}

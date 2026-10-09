//! Register-resident `AArch64` fixed-width (`N = 2, 3, 4`) Montgomery
//! multiplication and squaring kernels.
//!
//! All operand, modulus, and accumulator limbs stay in general-purpose registers
//! across the entire operation using `mul`/`umulh`, two-chain `adds`/`adcs`, and
//! branchless `subs`/`sbcs`/`csel` final reduction with zero stack spills.

use core::arch::asm;

use core_anafis::Limb;

/// `AArch64` fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct AArch64MontyFixed;

impl AArch64MontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^128`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb register-resident Montgomery multiplication directly inside the inline exponentiation ladder"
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
        // SAFETY: references cover 2 initialized 64-bit limbs each. Two CIOS steps
        // preserve `T_i < 2 * R` in 2 limbs plus binary carry, leaving `T_2 < 2m`
        // for the branchless `subs`/`sbcs`/`csel` reduction (`hs` iff `T_2 >= m`).
        unsafe {
            asm!(
                // Iteration 0: (t0, t1, t2) = a0 * (b0, b1)
                "mul {t0}, {a0}, {b0}",
                "umulh {t1}, {a0}, {b0}",
                "mul {l0}, {a0}, {b1}",
                "umulh {t2}, {a0}, {b1}",
                "adds {t1}, {t1}, {l0}",
                "adc {t2}, {t2}, xzr",

                // Reduce 0: q = t0 * m_inv; (t1, t2, c=t3) = (T + q*m) / B
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, xzr",
                "adc {t3}, xzr, xzr",
                "adds {t1}, {t1}, {h0}",
                "adcs {t2}, {t2}, {h1}",
                "adc {t3}, {t3}, xzr",

                // Iteration 1: (t1, t2, t3, t0) = (t1, t2, c=t3) + a1 * (b0, b1)
                "mul {l0}, {a1}, {b0}",
                "umulh {h0}, {a1}, {b0}",
                "mul {l1}, {a1}, {b1}",
                "umulh {h1}, {a1}, {b1}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adc {t3}, {t3}, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adc {t0}, xzr, xzr",

                // Reduce 1: q = t1 * m_inv; (t2, t3, c=t0) = (T + q*m) / B
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, xzr",
                "adc {t0}, {t0}, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adc {t0}, {t0}, xzr",

                // Branchless conditional subtraction: C == 1 (hs) iff t0*B^2 + (t3, t2) >= m.
                "subs {l0}, {t2}, {m0}",
                "sbcs {l1}, {t3}, {m1}",
                "sbcs xzr, {t0}, xzr",
                "csel {t2}, {l0}, {t2}, hs",
                "csel {t3}, {l1}, {t3}, hs",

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
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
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
        reason = "Inlining keeps 2-limb register-resident Montgomery squaring directly inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        let r0: Limb;
        let r1: Limb;
        // SAFETY: references cover 2 initialized 64-bit limbs each. Exact 4-limb square
        // occupies `(t0..t3)` (3 mul+umulh); 2 REDC rows yield `T < 2m` in `(t2, t3)` + `p`.
        unsafe {
            asm!(
                // Exact 4-limb square a^2 in (t0, t1, t2, t3).
                "mul {t1}, {a0}, {a1}",
                "umulh {t2}, {a0}, {a1}",
                "adds {t1}, {t1}, {t1}",
                "adcs {t2}, {t2}, {t2}",
                "adc {t3}, xzr, xzr",
                "mul {t0}, {a0}, {a0}",
                "umulh {l0}, {a0}, {a0}",
                "mul {l1}, {a1}, {a1}",
                "umulh {h1}, {a1}, {a1}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adc {t3}, {t3}, {h1}",

                // Row 0: cancel t0, pending0 -> p (in {0, 1}).
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, xzr",
                "adc {p}, xzr, xzr",
                "adds {t1}, {t1}, {h0}",
                "adcs {t2}, {t2}, {h1}",
                "adc {p}, {p}, xzr",

                // Row 1: cancel t1, merge pending0 into t3, final carry -> p (in {0, 1}).
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adc {p}, {p}, xzr",

                // Branchless conditional subtraction.
                "subs {l0}, {t2}, {m0}",
                "sbcs {l1}, {t3}, {m1}",
                "sbcs xzr, {p}, xzr",
                "csel {t2}, {l0}, {t2}, hs",
                "csel {t3}, {l1}, {t3}, hs",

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
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1]
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^192`.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb register-resident rotating CIOS spill-free inside the inline exponentiation ladder"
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
        // SAFETY: references cover 3 initialized 64-bit limbs each. Three rotating
        // CIOS steps keep `T_i < 2 * R` in 3 limbs + binary carry, leaving
        // `(t3, t4, t0) + t1 * B^3 < 2m` for branchless subtraction.
        unsafe {
            asm!(
                // Iteration 0: (t0, t1, t2, t3) = a[0] * (b0, b1, b2)
                "ldr {q}, [{a}]",
                "mul {t0}, {q}, {b0}",
                "umulh {t1}, {q}, {b0}",
                "mul {l0}, {q}, {b1}",
                "umulh {t2}, {q}, {b1}",
                "mul {l1}, {q}, {b2}",
                "umulh {t3}, {q}, {b2}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adc {t3}, {t3}, xzr",

                // Reduce 0 -> (t1, t2, t3), c = t4
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, {l2}",
                "adcs {t3}, {t3}, xzr",
                "adc {t4}, xzr, xzr",
                "adds {t1}, {t1}, {h0}",
                "adcs {t2}, {t2}, {h1}",
                "adcs {t3}, {t3}, {h2}",
                "adc {t4}, {t4}, xzr",

                // Iteration 1: (t1, t2, t3, c=t4) + a[1] * b -> (t1..t4, t0)
                "ldr {q}, [{a}, #8]",
                "mul {l0}, {q}, {b0}",
                "umulh {h0}, {q}, {b0}",
                "mul {l1}, {q}, {b1}",
                "umulh {h1}, {q}, {b1}",
                "mul {l2}, {q}, {b2}",
                "umulh {h2}, {q}, {b2}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adc {t4}, {t4}, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adcs {t4}, {t4}, {h2}",
                "adc {t0}, xzr, xzr",

                // Reduce 1 -> (t2, t3, t4), c = t0
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, xzr",
                "adc {t0}, {t0}, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adcs {t4}, {t4}, {h2}",
                "adc {t0}, {t0}, xzr",

                // Iteration 2: (t2, t3, t4, c=t0) + a[2] * b -> (t2..t4, t0, t1)
                "ldr {q}, [{a}, #16]",
                "mul {l0}, {q}, {b0}",
                "umulh {h0}, {q}, {b0}",
                "mul {l1}, {q}, {b1}",
                "umulh {h1}, {q}, {b1}",
                "mul {l2}, {q}, {b2}",
                "umulh {h2}, {q}, {b2}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adc {t0}, {t0}, xzr",
                "adds {t3}, {t3}, {h0}",
                "adcs {t4}, {t4}, {h1}",
                "adcs {t0}, {t0}, {h2}",
                "adc {t1}, xzr, xzr",

                // Reduce 2 -> (t3, t4, t0), c = t1
                "mul {q}, {t2}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t0}, {t0}, xzr",
                "adc {t1}, {t1}, xzr",
                "adds {t3}, {t3}, {h0}",
                "adcs {t4}, {t4}, {h1}",
                "adcs {t0}, {t0}, {h2}",
                "adc {t1}, {t1}, xzr",

                // Branchless conditional subtraction.
                "subs {l0}, {t3}, {m0}",
                "sbcs {l1}, {t4}, {m1}",
                "sbcs {l2}, {t0}, {m2}",
                "sbcs xzr, {t1}, xzr",
                "csel {t3}, {l0}, {t3}, hs",
                "csel {t4}, {l1}, {t4}, hs",
                "csel {t0}, {l2}, {t0}, hs",

                a = in(reg) a.as_ptr(),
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
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                h2 = out(reg) _,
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
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb register-resident 15-mul squaring spill-free inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        // SAFETY: references cover 3 initialized 64-bit limbs each. Exact 6-limb
        // square sits in `(t0..t5)` (6 mul+umulh); 3 REDC rows preserve binary
        // pending carry `p in {0, 1}` and leave `(t3, t4, t5) + p*B^3 < 2m`.
        unsafe {
            asm!(
                // Exact 6-limb square a^2 in (t0..t5).
                "mul {t1}, {a0}, {a1}",
                "umulh {t2}, {a0}, {a1}",
                "mul {l0}, {a0}, {a2}",
                "umulh {t3}, {a0}, {a2}",
                "mul {l1}, {a1}, {a2}",
                "umulh {t4}, {a1}, {a2}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adc {t4}, {t4}, xzr",
                "adds {t1}, {t1}, {t1}",
                "adcs {t2}, {t2}, {t2}",
                "adcs {t3}, {t3}, {t3}",
                "adcs {t4}, {t4}, {t4}",
                "adc {t5}, xzr, xzr",
                "mul {t0}, {a0}, {a0}",
                "umulh {l0}, {a0}, {a0}",
                "mul {l1}, {a1}, {a1}",
                "umulh {l2}, {a1}, {a1}",
                "mul {h0}, {a2}, {a2}",
                "umulh {h1}, {a2}, {a2}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {h0}",
                "adc {t5}, {t5}, {h1}",

                // Row 0: cancel t0, pending0 -> p (in {0, 1}).
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, {l2}",
                "adcs {t3}, {t3}, xzr",
                "adc {p}, xzr, xzr",
                "adds {t1}, {t1}, {h0}",
                "adcs {t2}, {t2}, {h1}",
                "adcs {t3}, {t3}, {h2}",
                "adc {p}, {p}, xzr",

                // Row 1: cancel t1, merge pending0 into t4, pending1 -> p.
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t2}, {t2}, {h0}",
                "adcs {t3}, {t3}, {h1}",
                "adcs {t4}, {t4}, {h2}",
                "adc {p}, {p}, xzr",

                // Row 2: cancel t2, merge pending1 into t5, final carry -> p.
                "mul {q}, {t2}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {h0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {h1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {h2}, {q}, {m2}",
                "adds xzr, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t3}, {t3}, {h0}",
                "adcs {t4}, {t4}, {h1}",
                "adcs {t5}, {t5}, {h2}",
                "adc {p}, {p}, xzr",

                // Branchless conditional subtraction.
                "subs {l0}, {t3}, {m0}",
                "sbcs {l1}, {t4}, {m1}",
                "sbcs {l2}, {t5}, {m2}",
                "sbcs xzr, {p}, xzr",
                "csel {t3}, {l0}, {t3}, hs",
                "csel {t4}, {l1}, {t4}, hs",
                "csel {t5}, {l2}, {t5}, hs",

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
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                h0 = out(reg) _,
                h1 = out(reg) _,
                h2 = out(reg) _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64` and `a * b < m * 2^256`.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb register-resident rotating CIOS spill-free (21 GPRs) inside the inline exponentiation ladder"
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
        // SAFETY: references cover 4 initialized 64-bit limbs each. Four rotating
        // CIOS steps keep `T_i < 2 * R` in 4 limbs + binary carry using 21 GPRs
        // (zero spills, zero `b`/`m` reloads), leaving `(t4, t5, t0, t1) + t2*B^4 < 2m`.
        unsafe {
            asm!(
                // Iteration 0: (t0..t4) = a[0] * b[0..4]
                "ldr {q}, [{a}]",
                "mul {t0}, {q}, {b0}",
                "umulh {t1}, {q}, {b0}",
                "mul {l0}, {q}, {b1}",
                "umulh {t2}, {q}, {b1}",
                "mul {l1}, {q}, {b2}",
                "umulh {t3}, {q}, {b2}",
                "mul {l2}, {q}, {b3}",
                "umulh {t4}, {q}, {b3}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adc {t4}, {t4}, xzr",

                // Reduce 0 -> (t1, t2, t3, t4), c = t5
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, {l2}",
                "adcs {t3}, {t3}, {l3}",
                "adcs {t4}, {t4}, xzr",
                "adc {t5}, xzr, xzr",
                "umulh {l0}, {q}, {m0}",
                "umulh {l1}, {q}, {m1}",
                "umulh {l2}, {q}, {m2}",
                "umulh {l3}, {q}, {m3}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {l3}",
                "adc {t5}, {t5}, xzr",

                // Iteration 1: (t1..t4, c=t5) + a[1] * b -> (t1..t5, t0)
                "ldr {q}, [{a}, #8]",
                "mul {l0}, {q}, {b0}",
                "mul {l1}, {q}, {b1}",
                "mul {l2}, {q}, {b2}",
                "mul {l3}, {q}, {b3}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {l3}",
                "adc {t5}, {t5}, xzr",
                "umulh {l0}, {q}, {b0}",
                "umulh {l1}, {q}, {b1}",
                "umulh {l2}, {q}, {b2}",
                "umulh {l3}, {q}, {b3}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {l3}",
                "adc {t0}, xzr, xzr",

                // Reduce 1 -> (t2, t3, t4, t5), c = t0
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {l3}",
                "adcs {t5}, {t5}, xzr",
                "adc {t0}, {t0}, xzr",
                "umulh {l0}, {q}, {m0}",
                "umulh {l1}, {q}, {m1}",
                "umulh {l2}, {q}, {m2}",
                "umulh {l3}, {q}, {m3}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {l3}",
                "adc {t0}, {t0}, xzr",

                // Iteration 2: (t2..t5, c=t0) + a[2] * b -> (t2..t5, t0, t1)
                "ldr {q}, [{a}, #16]",
                "mul {l0}, {q}, {b0}",
                "mul {l1}, {q}, {b1}",
                "mul {l2}, {q}, {b2}",
                "mul {l3}, {q}, {b3}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {l3}",
                "adc {t0}, {t0}, xzr",
                "umulh {l0}, {q}, {b0}",
                "umulh {l1}, {q}, {b1}",
                "umulh {l2}, {q}, {b2}",
                "umulh {l3}, {q}, {b3}",
                "adds {t3}, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adcs {t5}, {t5}, {l2}",
                "adcs {t0}, {t0}, {l3}",
                "adc {t1}, xzr, xzr",

                // Reduce 2 -> (t3, t4, t5, t0), c = t1
                "mul {q}, {t2}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "adds xzr, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {l3}",
                "adcs {t0}, {t0}, xzr",
                "adc {t1}, {t1}, xzr",
                "umulh {l0}, {q}, {m0}",
                "umulh {l1}, {q}, {m1}",
                "umulh {l2}, {q}, {m2}",
                "umulh {l3}, {q}, {m3}",
                "adds {t3}, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adcs {t5}, {t5}, {l2}",
                "adcs {t0}, {t0}, {l3}",
                "adc {t1}, {t1}, xzr",

                // Iteration 3: (t3..t5, t0, c=t1) + a[3] * b -> (t3..t5, t0, t1, t2)
                "ldr {q}, [{a}, #24]",
                "mul {l0}, {q}, {b0}",
                "mul {l1}, {q}, {b1}",
                "mul {l2}, {q}, {b2}",
                "mul {l3}, {q}, {b3}",
                "adds {t3}, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adcs {t5}, {t5}, {l2}",
                "adcs {t0}, {t0}, {l3}",
                "adc {t1}, {t1}, xzr",
                "umulh {l0}, {q}, {b0}",
                "umulh {l1}, {q}, {b1}",
                "umulh {l2}, {q}, {b2}",
                "umulh {l3}, {q}, {b3}",
                "adds {t4}, {t4}, {l0}",
                "adcs {t5}, {t5}, {l1}",
                "adcs {t0}, {t0}, {l2}",
                "adcs {t1}, {t1}, {l3}",
                "adc {t2}, xzr, xzr",

                // Reduce 3 -> (t4, t5, t0, t1), c = t2
                "mul {q}, {t3}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "adds xzr, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adcs {t5}, {t5}, {l2}",
                "adcs {t0}, {t0}, {l3}",
                "adcs {t1}, {t1}, xzr",
                "adc {t2}, {t2}, xzr",
                "umulh {l0}, {q}, {m0}",
                "umulh {l1}, {q}, {m1}",
                "umulh {l2}, {q}, {m2}",
                "umulh {l3}, {q}, {m3}",
                "adds {t4}, {t4}, {l0}",
                "adcs {t5}, {t5}, {l1}",
                "adcs {t0}, {t0}, {l2}",
                "adcs {t1}, {t1}, {l3}",
                "adc {t2}, {t2}, xzr",

                // Branchless conditional subtraction.
                "subs {l0}, {t4}, {m0}",
                "sbcs {l1}, {t5}, {m1}",
                "sbcs {l2}, {t0}, {m2}",
                "sbcs {l3}, {t1}, {m3}",
                "sbcs xzr, {t2}, xzr",
                "csel {t4}, {l0}, {t4}, hs",
                "csel {t5}, {l1}, {t5}, hs",
                "csel {t0}, {l2}, {t0}, hs",
                "csel {t1}, {l3}, {t1}, hs",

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
                t5 = out(reg) r1,
                t0 = out(reg) r2,
                t1 = out(reg) r3,
                t2 = out(reg) _,
                t3 = out(reg) _,
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                l3 = out(reg) _,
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
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb register-resident 26-mul squaring spill-free (23 GPRs) inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        let r3: Limb;
        // SAFETY: references cover 4 initialized 64-bit limbs each. Step 1 writes the
        // exact 8-limb square `a^2` in `(t0..t7)` (10 mul+umulh), after which `a0..a3`
        // are dead and reused as `umulh` high temps for the 4 REDC rows (16 mul+umulh).
        // Each REDC row preserves binary pending carry `p in {0, 1}`.
        unsafe {
            asm!(
                // Step 1: exact 8-limb square a^2 in (t0..t7).
                // Off-diagonals a0*(a1, a2, a3) -> (t1..t4).
                "mul {t1}, {a0}, {a1}",
                "umulh {t2}, {a0}, {a1}",
                "mul {l0}, {a0}, {a2}",
                "umulh {t3}, {a0}, {a2}",
                "mul {l1}, {a0}, {a3}",
                "umulh {t4}, {a0}, {a3}",
                "adds {t2}, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adc {t4}, {t4}, xzr",

                // Off-diagonals a1*(a2, a3) -> add into (t3, t4, t5).
                "mul {l0}, {a1}, {a2}",
                "umulh {l1}, {a1}, {a2}",
                "mul {l2}, {a1}, {a3}",
                "umulh {t5}, {a1}, {a3}",
                "adds {l1}, {l1}, {l2}",
                "adc {t5}, {t5}, xzr",
                "adds {t3}, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adc {t5}, {t5}, xzr",

                // Off-diagonal a2*a3 -> add into (t5, t6).
                "mul {l0}, {a2}, {a3}",
                "umulh {t6}, {a2}, {a3}",
                "adds {t5}, {t5}, {l0}",
                "adc {t6}, {t6}, xzr",

                // Double off-diagonals into (t1..t7).
                "adds {t1}, {t1}, {t1}",
                "adcs {t2}, {t2}, {t2}",
                "adcs {t3}, {t3}, {t3}",
                "adcs {t4}, {t4}, {t4}",
                "adcs {t5}, {t5}, {t5}",
                "adcs {t6}, {t6}, {t6}",
                "adc {t7}, xzr, xzr",

                // Add diagonal squares a0^2, a1^2, a2^2, a3^2 into (t0..t7).
                "mul {t0}, {a0}, {a0}",
                "umulh {l0}, {a0}, {a0}",
                "mul {l1}, {a1}, {a1}",
                "umulh {l2}, {a1}, {a1}",
                "mul {l3}, {a2}, {a2}",
                "umulh {p}, {a2}, {a2}",
                "mul {q}, {a3}, {a3}",
                "umulh {a0}, {a3}, {a3}",
                "adds {t1}, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {l3}",
                "adcs {t5}, {t5}, {p}",
                "adcs {t6}, {t6}, {q}",
                "adc {t7}, {t7}, {a0}",

                // Step 2: 4 REDC rows; a0..a3 are now dead and serve as high product regs.
                // Row 0: cancel t0, pending0 -> p (in {0, 1}).
                "mul {q}, {t0}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {a0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {a1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {a2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "umulh {a3}, {q}, {m3}",
                "adds xzr, {t0}, {l0}",
                "adcs {t1}, {t1}, {l1}",
                "adcs {t2}, {t2}, {l2}",
                "adcs {t3}, {t3}, {l3}",
                "adcs {t4}, {t4}, xzr",
                "adc {p}, xzr, xzr",
                "adds {t1}, {t1}, {a0}",
                "adcs {t2}, {t2}, {a1}",
                "adcs {t3}, {t3}, {a2}",
                "adcs {t4}, {t4}, {a3}",
                "adc {p}, {p}, xzr",

                // Row 1: cancel t1, merge pending0 into t5, pending1 -> p.
                "mul {q}, {t1}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {a0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {a1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {a2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "umulh {a3}, {q}, {m3}",
                "adds xzr, {t1}, {l0}",
                "adcs {t2}, {t2}, {l1}",
                "adcs {t3}, {t3}, {l2}",
                "adcs {t4}, {t4}, {l3}",
                "adcs {t5}, {t5}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t2}, {t2}, {a0}",
                "adcs {t3}, {t3}, {a1}",
                "adcs {t4}, {t4}, {a2}",
                "adcs {t5}, {t5}, {a3}",
                "adc {p}, {p}, xzr",

                // Row 2: cancel t2, merge pending1 into t6, pending2 -> p.
                "mul {q}, {t2}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {a0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {a1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {a2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "umulh {a3}, {q}, {m3}",
                "adds xzr, {t2}, {l0}",
                "adcs {t3}, {t3}, {l1}",
                "adcs {t4}, {t4}, {l2}",
                "adcs {t5}, {t5}, {l3}",
                "adcs {t6}, {t6}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t3}, {t3}, {a0}",
                "adcs {t4}, {t4}, {a1}",
                "adcs {t5}, {t5}, {a2}",
                "adcs {t6}, {t6}, {a3}",
                "adc {p}, {p}, xzr",

                // Row 3: cancel t3, merge pending2 into t7, final carry -> p.
                "mul {q}, {t3}, {m_inv}",
                "mul {l0}, {q}, {m0}",
                "umulh {a0}, {q}, {m0}",
                "mul {l1}, {q}, {m1}",
                "umulh {a1}, {q}, {m1}",
                "mul {l2}, {q}, {m2}",
                "umulh {a2}, {q}, {m2}",
                "mul {l3}, {q}, {m3}",
                "umulh {a3}, {q}, {m3}",
                "adds xzr, {t3}, {l0}",
                "adcs {t4}, {t4}, {l1}",
                "adcs {t5}, {t5}, {l2}",
                "adcs {t6}, {t6}, {l3}",
                "adcs {t7}, {t7}, {p}",
                "adc {p}, xzr, xzr",
                "adds {t4}, {t4}, {a0}",
                "adcs {t5}, {t5}, {a1}",
                "adcs {t6}, {t6}, {a2}",
                "adcs {t7}, {t7}, {a3}",
                "adc {p}, {p}, xzr",

                // Branchless conditional subtraction.
                "subs {l0}, {t4}, {m0}",
                "sbcs {l1}, {t5}, {m1}",
                "sbcs {l2}, {t6}, {m2}",
                "sbcs {l3}, {t7}, {m3}",
                "sbcs xzr, {p}, xzr",
                "csel {t4}, {l0}, {t4}, hs",
                "csel {t5}, {l1}, {t5}, hs",
                "csel {t6}, {l2}, {t6}, hs",
                "csel {t7}, {l3}, {t7}, hs",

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
                q = out(reg) _,
                l0 = out(reg) _,
                l1 = out(reg) _,
                l2 = out(reg) _,
                l3 = out(reg) _,
                options(nostack, pure, nomem)
            );
        }
        [r0, r1, r2, r3]
    }
}

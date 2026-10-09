//! ARM 32-bit (`ARMv6` / ARMv7-A non-Thumb) fixed-width (`N = 2, 3, 4`)
//! Montgomery multiplication and squaring kernels using single-cycle `umaal`.
//!
//! `umaal` accumulates `Rn * Rm + RdLo + RdHi` in one instruction with zero
//! flag clobbers, and predicated `movhs` performs branchless final reduction.

use core::arch::asm;

use core_anafis::Limb;

/// ARM 32-bit `umaal` fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct ArmMontyFixed;

impl ArmMontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^64`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a * b < m * 2^64`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb ARM umaal Montgomery multiplication register-resident"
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
        // SAFETY: references cover 2 initialized 32-bit limbs each. Uses 11 GPRs, 0 spills.
        unsafe {
            asm!(
                // Iter 0: (t0, t1, t2) = a0 * (b0, b1)
                "mov {t0}, #0",
                "mov {t1}, #0",
                "mov {t2}, #0",
                "ldr {v}, [{a}]",
                "ldr {w}, [{b}]",
                "umaal {t0}, {t1}, {v}, {w}",
                "ldr {w}, [{b}, #4]",
                "umaal {t1}, {t2}, {v}, {w}",

                // Reduce 0 -> (t1, t2, c=c)
                "mul {v}, {t0}, {m_inv}",
                "mov {c}, #0",
                "ldr {w}, [{m}]",
                "umaal {t0}, {c}, {v}, {w}",            // t0 == 0, c = carry0
                "ldr {w}, [{m}, #4]",
                "umaal {t1}, {c}, {v}, {w}",
                "adds {t2}, {t2}, {c}",
                "mov {c}, #0",
                "adc {c}, {c}, #0",

                // Iter 1: (t1, t2, c) + a1 * (b0, b1) -> (t1, t2, t0, c)
                "ldr {v}, [{a}, #4]",
                "mov {t0}, #0",
                "ldr {w}, [{b}]",
                "umaal {t1}, {t0}, {v}, {w}",
                "ldr {w}, [{b}, #4]",
                "umaal {t2}, {t0}, {v}, {w}",
                "adds {t0}, {t0}, {c}",
                "mov {c}, #0",
                "adc {c}, {c}, #0",

                // Reduce 1 -> (t2, t0, c)
                "mul {v}, {t1}, {m_inv}",
                "mov {w}, #0",
                "ldr {d0}, [{m}]",
                "umaal {t1}, {w}, {v}, {d0}",
                "ldr {d1}, [{m}, #4]",
                "umaal {t2}, {w}, {v}, {d1}",
                "adds {t0}, {t0}, {w}",
                "adc {c}, {c}, #0",

                // Predicated branchless subtraction (`hs` iff c*B^2 + (t0, t2) >= (d1, d0)).
                "subs {d0}, {t2}, {d0}",
                "sbcs {d1}, {t0}, {d1}",
                "sbcs {c}, {c}, #0",
                "movhs {t2}, {d0}",
                "movhs {t0}, {d1}",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                t2 = out(reg) r0,
                t0 = out(reg) r1,
                t1 = out(reg) _,
                c = out(reg) _,
                v = out(reg) _,
                w = out(reg) _,
                d0 = out(reg) _,
                d1 = out(reg) _,
                options(nostack, readonly)
            );
        }
        [r0, r1]
    }

    /// Computes `a^2 * R^-1 mod m` for a 2-limb odd modulus (`a^2 < m * 2^64`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a^2 < m * 2^64`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb ARM umaal Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        // SAFETY: `a` aliases both operands cleanly via `readonly` loads in `mul_2_unchecked`.
        unsafe { Self::mul_2_unchecked(a, a, m, m_inv) }
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * 2^96`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a * b < m * 2^96`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 3-limb ARM umaal rotating CIOS spill-free in 12 GPRs"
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
        // SAFETY: references cover 3 initialized 32-bit limbs each. 12 GPRs, 0 spills.
        unsafe {
            asm!(
                // Iter 0: (t0, t1, t2, t3) = a0 * b[0..3]
                "mov {t0}, #0",
                "mov {t1}, #0",
                "mov {t2}, #0",
                "mov {t3}, #0",
                "ldr {v}, [{a}]",
                "ldr {w}, [{b}]",
                "umaal {t0}, {t1}, {v}, {w}",
                "ldr {w}, [{b}, #4]",
                "umaal {t1}, {t2}, {v}, {w}",
                "ldr {w}, [{b}, #8]",
                "umaal {t2}, {t3}, {v}, {w}",

                // Reduce 0 -> (t1, t2, t3, c)
                "mul {v}, {t0}, {m_inv}",
                "mov {c}, #0",
                "ldr {w}, [{m}]",
                "umaal {t0}, {c}, {v}, {w}",
                "ldr {w}, [{m}, #4]",
                "umaal {t1}, {c}, {v}, {w}",
                "ldr {w}, [{m}, #8]",
                "umaal {t2}, {c}, {v}, {w}",
                "adds {t3}, {t3}, {c}",
                "mov {c}, #0",
                "adc {c}, {c}, #0",

                // Iter 1: (t1, t2, t3, c) + a1 * b[0..3] -> (t1, t2, t3, t0, c)
                "ldr {v}, [{a}, #4]",
                "mov {t0}, #0",
                "ldr {w}, [{b}]",
                "umaal {t1}, {t0}, {v}, {w}",
                "ldr {w}, [{b}, #4]",
                "umaal {t2}, {t0}, {v}, {w}",
                "ldr {w}, [{b}, #8]",
                "umaal {t3}, {t0}, {v}, {w}",
                "adds {t0}, {t0}, {c}",
                "mov {c}, #0",
                "adc {c}, {c}, #0",

                // Reduce 1 -> (t2, t3, t0, c)
                "mul {v}, {t1}, {m_inv}",
                "mov {w}, #0",
                "ldr {k}, [{m}]",
                "umaal {t1}, {w}, {v}, {k}",
                "ldr {k}, [{m}, #4]",
                "umaal {t2}, {w}, {v}, {k}",
                "ldr {k}, [{m}, #8]",
                "umaal {t3}, {w}, {v}, {k}",
                "adds {t0}, {t0}, {w}",
                "adc {c}, {c}, #0",

                // Iter 2: (t2, t3, t0, c) + a2 * b[0..3] -> (t2, t3, t0, t1, c)
                "ldr {v}, [{a}, #8]",
                "mov {t1}, #0",
                "ldr {w}, [{b}]",
                "umaal {t2}, {t1}, {v}, {w}",
                "ldr {w}, [{b}, #4]",
                "umaal {t3}, {t1}, {v}, {w}",
                "ldr {w}, [{b}, #8]",
                "umaal {t0}, {t1}, {v}, {w}",
                "adds {t1}, {t1}, {c}",
                "mov {c}, #0",
                "adc {c}, {c}, #0",

                // Reduce 2 -> (t3, t0, t1, c)
                "mul {v}, {t2}, {m_inv}",
                "mov {w}, #0",
                "ldr {k}, [{m}]",
                "umaal {t2}, {w}, {v}, {k}",
                "ldr {k}, [{m}, #4]",
                "umaal {t3}, {w}, {v}, {k}",
                "ldr {k}, [{m}, #8]",
                "umaal {t0}, {w}, {v}, {k}",
                "adds {t1}, {t1}, {w}",
                "adc {c}, {c}, #0",

                // Predicated branchless subtraction (`a` and `b` are dead and hold diff limbs).
                "ldr {k}, [{m}]",
                "subs {a}, {t3}, {k}",
                "ldr {k}, [{m}, #4]",
                "sbcs {b}, {t0}, {k}",
                "ldr {k}, [{m}, #8]",
                "sbcs {v}, {t1}, {k}",
                "sbcs {c}, {c}, #0",
                "movhs {t3}, {a}",
                "movhs {t0}, {b}",
                "movhs {t1}, {v}",

                a = inout(reg) a.as_ptr() => _,
                b = inout(reg) b.as_ptr() => _,
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                t3 = out(reg) r0,
                t0 = out(reg) r1,
                t1 = out(reg) r2,
                t2 = out(reg) _,
                c = out(reg) _,
                v = out(reg) _,
                w = out(reg) _,
                k = out(reg) _,
                options(nostack, readonly)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a^2 * R^-1 mod m` for a 3-limb odd modulus (`a^2 < m * 2^96`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a^2 < m * 2^96`.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 3-limb ARM umaal Montgomery squaring register-resident"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        // SAFETY: `a` aliases both operands cleanly via `readonly` loads in `mul_3_unchecked`.
        unsafe { Self::mul_3_unchecked(a, a, m, m_inv) }
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a * b < m * 2^128`.
    #[inline]
    #[must_use]
    pub unsafe fn mul_4_unchecked(
        a: &[Limb; 4],
        b: &[Limb; 4],
        m: &[Limb; 4],
        m_inv: Limb,
    ) -> [Limb; 4] {
        let mut out = [0_usize; 4];
        // SAFETY: `out`, `a`, `b`, `m` each hold 4 initialized 32-bit limbs. Four CIOS
        // rows use `umaal` directly on the 4-limb accumulator with 0 inner-loop branches.
        unsafe {
            let mut c_prev: Limb = 0;
            for &a_i in a {
                asm!(
                    // Pass 1: out[0..4] += a_i * b[0..4], carry -> c1
                    "mov {c1}, #0",
                    "ldr {val}, [{b}]",
                    "ldr {acc}, [{out}]",
                    "umaal {acc}, {c1}, {val}, {a_i}",
                    "str {acc}, [{out}]",
                    "ldr {val}, [{b}, #4]",
                    "ldr {acc}, [{out}, #4]",
                    "umaal {acc}, {c1}, {val}, {a_i}",
                    "str {acc}, [{out}, #4]",
                    "ldr {val}, [{b}, #8]",
                    "ldr {acc}, [{out}, #8]",
                    "umaal {acc}, {c1}, {val}, {a_i}",
                    "str {acc}, [{out}, #8]",
                    "ldr {val}, [{b}, #12]",
                    "ldr {acc}, [{out}, #12]",
                    "umaal {acc}, {c1}, {val}, {a_i}",
                    "str {acc}, [{out}, #12]",

                    // Pass 2 & 3: q = out[0] * m_inv; (out + q*m) >> 32
                    "ldr {acc}, [{out}]",
                    "mul {a_i}, {acc}, {m_inv}",
                    "mov {c2}, #0",
                    "ldr {val}, [{m}]",
                    "umaal {acc}, {c2}, {val}, {a_i}",
                    "ldr {val}, [{m}, #4]",
                    "ldr {acc}, [{out}, #4]",
                    "umaal {acc}, {c2}, {val}, {a_i}",
                    "str {acc}, [{out}]",
                    "ldr {val}, [{m}, #8]",
                    "ldr {acc}, [{out}, #8]",
                    "umaal {acc}, {c2}, {val}, {a_i}",
                    "str {acc}, [{out}, #4]",
                    "ldr {val}, [{m}, #12]",
                    "ldr {acc}, [{out}, #12]",
                    "umaal {acc}, {c2}, {val}, {a_i}",
                    "str {acc}, [{out}, #8]",

                    // Top limb = c1 + c2 + c_prev, next carry -> c_prev in {0, 1}.
                    "adds {acc}, {c1}, {c2}",
                    "mov {val}, #0",
                    "adc {val}, {val}, #0",
                    "adds {acc}, {acc}, {c_prev}",
                    "adc {c_prev}, {val}, #0",
                    "str {acc}, [{out}, #12]",

                    out = in(reg) out.as_mut_ptr(),
                    b = in(reg) b.as_ptr(),
                    m = in(reg) m.as_ptr(),
                    m_inv = in(reg) m_inv,
                    a_i = inout(reg) a_i => _,
                    c_prev = inout(reg) c_prev,
                    c1 = out(reg) _,
                    c2 = out(reg) _,
                    val = out(reg) _,
                    acc = out(reg) _,
                    options(nostack)
                );
            }
            // Branchless final subtraction on `out[0..4]`.
            let (d0, b0) = out[0].overflowing_sub(m[0]);
            let (d1, b1) = out[1].borrowing_sub(m[1], b0);
            let (d2, b2) = out[2].borrowing_sub(m[2], b1);
            let (d3, b3) = out[3].borrowing_sub(m[3], b2);
            if (c_prev != 0) == b3 {
                out = [d0, d1, d2, d3];
            }
        }
        out
    }

    /// Computes `a^2 * R^-1 mod m` for a 4-limb odd modulus (`a^2 < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^32` and `a^2 < m * 2^128`.
    #[inline]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        // SAFETY: `a` aliases both operands cleanly in `mul_4_unchecked`.
        unsafe { Self::mul_4_unchecked(a, a, m, m_inv) }
    }
}

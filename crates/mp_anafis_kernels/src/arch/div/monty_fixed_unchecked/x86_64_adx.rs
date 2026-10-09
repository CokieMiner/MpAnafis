//! Register-resident ADX/BMI2 x86-64 fixed-width (`N = 2, 3, 4`) Montgomery
//! multiplication and squaring kernels.
//!
//! - Multiplication (`N = 2, 3, 4`) uses fused rotating-register CIOS (`mulx`,
//!   `adcx`, `adox`) with 0 stack spills and branchless `cmovnc` reduction.
//! - Squaring (`N = 2, 3, 4`) keeps all `2N` square limbs in registers
//!   (7 / 15 / 26 `mulx` total) with 0 stack spills and branchless `cmovnc`
//!   reduction, handling all odd `N`-limb moduli `< 2^(64*N)` without top-bit
//!   restrictions.

use core::arch::asm;

use core_anafis::Limb;

/// ADX/BMI2 fixed-width (`N = 2, 3, 4`) Montgomery kernel namespace.
pub struct AdxMontyFixed;

impl AdxMontyFixed {
    /// Computes `a * b * R^-1 mod m` for a 2-limb odd modulus (`a * b < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^128`,
    /// and the executing CPU must support ADX and BMI2.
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
        // SAFETY: references cover 2 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. CIOS keeps `T_i < 2 * R` at every iteration, so deferred carry stays
        // in `{0, 1}` and `sbbq $0, %r8` sets `CF == 0` iff `T_2 >= m`.
        unsafe {
            asm!(
                // Iteration 0: (r8, r9, r10) = a[0] * b[0..2]
                "movq 0({a}), %rdx",
                "mulxq 0({b}), %r8, %r9",
                "mulxq 8({b}), %rax, %r10",
                "addq %rax, %r9",
                "adcq $0, %r10",

                // Reduce 0: q = r8 * m_inv; (r9, r10, c=r11) = (T + q*m) / B
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r11d, %r11d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "adcxq %r8, %r10",
                "adoxq %r8, %r11",
                "adcxq %r8, %r11",

                // Iteration 1: (r9, r10, r11, r8) = (r9, r10, c=r11) + a[1] * b[0..2]
                "movq 8({a}), %rdx",
                "xorl %r8d, %r8d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "adcxq %r8, %r11",
                "movl $0, %eax",
                "adoxq %rax, %r8",
                "adcxq %rax, %r8",

                // Reduce 1: q = r9 * m_inv; (r10, r11, c=r8) = (T + q*m) / B
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "adcxq %r9, %r11",
                "adoxq %r9, %r8",
                "adcxq %r9, %r8",

                // Final branchless subtraction: select T - m iff (r8 * B^2 + (r11, r10)) >= m.
                "movq %r10, %rax",
                "movq %r11, %rcx",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq $0, %r8",
                "cmovncq %rax, %r10",
                "cmovncq %rcx, %r11",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r10") r0,
                out("r11") r1,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r8") _,
                out("r9") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1]
    }

    /// Computes `a^2 * R^-1 mod m` for a 2-limb odd modulus (`a^2 < m * 2^128`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^128`,
    /// and the executing CPU must support ADX and BMI2.
    #[expect(
        clippy::inline_always,
        reason = "Inlining keeps 2-limb register-resident Montgomery squaring directly inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_2_unchecked(a: &[Limb; 2], m: &[Limb; 2], m_inv: Limb) -> [Limb; 2] {
        let r0: Limb;
        let r1: Limb;
        // SAFETY: references cover 2 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. Exact 4-limb square occupies `(r8..r11)`; 2 REDC rows yield `T < 2m`
        // in `(r10, r11)` plus binary carry `r9`.
        unsafe {
            asm!(
                // 4-limb square a^2 in (r8, r9, r10, r11) using 3 mulx.
                "movq 0({a}), %rdx",
                "mulxq 8({a}), %r9, %r10",
                "xorl %r11d, %r11d",
                "addq %r9, %r9",
                "adcq %r10, %r10",
                "adcq %r11, %r11",
                "mulxq %rdx, %r8, %rax",
                "addq %rax, %r9",
                "movq 8({a}), %rdx",
                "mulxq %rdx, %rax, %rdx",
                "adcq %rax, %r10",
                "adcq %rdx, %r11",

                // Reduce row 0: cancel r8, add into r9..r10, pending0 -> r8.
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "adcxq %r8, %r10",
                "movl $0, %eax",
                "adoxq %rax, %r8",
                "adcxq %rax, %r8",

                // Reduce row 1: cancel r9, add into r10..r11 + pending0 (r8) -> pending1 in r9.
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "adcxq %r8, %r11",
                "movl $0, %eax",
                "adoxq %rax, %r9",
                "adcxq %rax, %r9",

                // Final branchless subtraction.
                "movq %r10, %rax",
                "movq %r11, %rcx",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq $0, %r9",
                "cmovncq %rax, %r10",
                "cmovncq %rcx, %r11",

                a = in(reg) a.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r10") r0,
                out("r11") r1,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r8") _,
                out("r9") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1]
    }

    /// Computes `a * b * R^-1 mod m` for a 3-limb odd modulus (`a * b < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^192`,
    /// and the executing CPU must support ADX and BMI2.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb fused rotating-register CIOS spill-free inside the inline exponentiation ladder"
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
        // SAFETY: references cover 3 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. Three rotating CIOS passes keep `T_i < 2 * R` in 3 limbs + 1 carry bit,
        // leaving `(r11, r12, r8) + r9 * B^3 < 2m` for the final branchless subtraction.
        unsafe {
            asm!(
                // Iteration 0: (r8, r9, r10, r11) = a[0] * b[0..3]
                "movq 0({a}), %rdx",
                "mulxq 0({b}), %r8, %r9",
                "mulxq 8({b}), %rax, %r10",
                "addq %rax, %r9",
                "mulxq 16({b}), %rax, %r11",
                "adcq %rax, %r10",
                "adcq $0, %r11",

                // Reduce 0 -> (r9, r10, r11), c = r12
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r12d, %r12d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "adcxq %r8, %r11",
                "adoxq %r8, %r12",
                "adcxq %r8, %r12",

                // Iteration 1: (r9, r10, r11, c=r12) + a[1] * b[0..3] -> (r9..r12, t4=r8)
                "movq 8({a}), %rdx",
                "xorl %r8d, %r8d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({b}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "adcxq %r8, %r12",
                "movl $0, %eax",
                "adoxq %rax, %r8",
                "adcxq %rax, %r8",

                // Reduce 1 -> (r10, r11, r12), c = r8
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "adcxq %r9, %r12",
                "adoxq %r9, %r8",
                "adcxq %r9, %r8",

                // Iteration 2: (r10, r11, r12, c=r8) + a[2] * b[0..3] -> (r10..r12, r8, t4=r9)
                "movq 16({a}), %rdx",
                "xorl %r9d, %r9d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({b}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r8",
                "adcxq %r9, %r8",
                "movl $0, %eax",
                "adoxq %rax, %r9",
                "adcxq %rax, %r9",

                // Reduce 2 -> (r11, r12, r8), c = r9
                "movq %r10, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r8",
                "adcxq %r10, %r8",
                "adoxq %r10, %r9",
                "adcxq %r10, %r9",

                // Final branchless subtraction.
                "movq %r11, %rax",
                "movq %r12, %rcx",
                "movq %r8, %rdx",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq 16({m}), %rdx",
                "sbbq $0, %r9",
                "cmovncq %rax, %r11",
                "cmovncq %rcx, %r12",
                "cmovncq %rdx, %r8",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r11") r0,
                out("r12") r1,
                out("r8") r2,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r9") _,
                out("r10") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a^2 * R^-1 mod m` for a 3-limb odd modulus (`a^2 < m * 2^192`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^192`,
    /// and the executing CPU must support ADX and BMI2.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 3-limb 15-mulx register-resident squaring spill-free inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_3_unchecked(a: &[Limb; 3], m: &[Limb; 3], m_inv: Limb) -> [Limb; 3] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        // SAFETY: references cover 3 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. Full 6-limb square sits in `(r8..r13)` (6 mulx); 3 REDC rows cancel
        // `(r8, r9, r10)` with bounded pending carries `<= 2`, leaving final `pending2 in {0, 1}`.
        unsafe {
            asm!(
                // 6-limb square a^2 in (r8..r13) using 6 mulx.
                "movq 0({a}), %rdx",
                "mulxq 8({a}), %r9, %r10",
                "mulxq 16({a}), %rax, %r11",
                "addq %rax, %r10",
                "adcq $0, %r11",
                "movq 8({a}), %rdx",
                "mulxq 16({a}), %rax, %r12",
                "addq %rax, %r11",
                "adcq $0, %r12",
                "xorl %r13d, %r13d",
                "addq %r9, %r9",
                "adcq %r10, %r10",
                "adcq %r11, %r11",
                "adcq %r12, %r12",
                "adcq %r13, %r13",
                "movq 0({a}), %rdx",
                "mulxq %rdx, %r8, %rax",
                "addq %rax, %r9",
                "movq 8({a}), %rdx",
                "mulxq %rdx, %rax, %rdx",
                "adcq %rax, %r10",
                "adcq %rdx, %r11",
                "movq 16({a}), %rdx",
                "mulxq %rdx, %rax, %rdx",
                "adcq %rax, %r12",
                "adcq %rdx, %r13",

                // Reduce row 0: cancel r8, pending0 -> r8.
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "adcxq %r8, %r11",
                "movl $0, %eax",
                "adoxq %rax, %r8",
                "adcxq %rax, %r8",

                // Reduce row 1: cancel r9, merge pending0 (r8) into r12, pending1 -> r9.
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "adcxq %r8, %r12",
                "movl $0, %eax",
                "adoxq %rax, %r9",
                "adcxq %rax, %r9",

                // Reduce row 2: cancel r10, merge pending1 (r9) into r13, final carry -> r10.
                "movq %r10, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "adcxq %r9, %r13",
                "movl $0, %eax",
                "adoxq %rax, %r10",
                "adcxq %rax, %r10",

                // Final branchless subtraction.
                "movq %r11, %rax",
                "movq %r12, %rcx",
                "movq %r13, %rdx",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq 16({m}), %rdx",
                "sbbq $0, %r10",
                "cmovncq %rax, %r11",
                "cmovncq %rcx, %r12",
                "cmovncq %rdx, %r13",

                a = in(reg) a.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r11") r0,
                out("r12") r1,
                out("r13") r2,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r8") _,
                out("r9") _,
                out("r10") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1, r2]
    }

    /// Computes `a * b * R^-1 mod m` for a 4-limb odd modulus (`a * b < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a * b < m * 2^256`,
    /// and the executing CPU must support ADX and BMI2.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb fused rotating-register CIOS spill-free (13 GPRs, 32 mulx) inside the inline exponentiation ladder"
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
        // SAFETY: references cover 4 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. Four rotating CIOS passes keep `T_i < 2 * R` in 4 limbs + 1 carry bit,
        // leaving `(r12, r13, r8, r9) + r10 * B^4 < 2m` for the final branchless subtraction.
        unsafe {
            asm!(
                // Iteration 0: (r8, r9, r10, r11, r12) = a[0] * b[0..4]
                "movq 0({a}), %rdx",
                "mulxq 0({b}), %r8, %r9",
                "mulxq 8({b}), %rax, %r10",
                "addq %rax, %r9",
                "mulxq 16({b}), %rax, %r11",
                "adcq %rax, %r10",
                "mulxq 24({b}), %rax, %r12",
                "adcq %rax, %r11",
                "adcq $0, %r12",

                // Reduce 0 -> (r9, r10, r11, r12), c = r13
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r13d, %r13d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "adcxq %r8, %r12",
                "adoxq %r8, %r13",
                "adcxq %r8, %r13",

                // Iteration 1: (r9..r12, c=r13) + a[1] * b[0..4] -> (r9..r13, t5=r8)
                "movq 8({a}), %rdx",
                "xorl %r8d, %r8d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({b}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 24({b}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "adcxq %r8, %r13",
                "movl $0, %eax",
                "adoxq %rax, %r8",
                "adcxq %rax, %r8",

                // Reduce 1 -> (r10, r11, r12, r13), c = r8
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "adcxq %r9, %r13",
                "adoxq %r9, %r8",
                "adcxq %r9, %r8",

                // Iteration 2: (r10..r13, c=r8) + a[2] * b[0..4] -> (r10..r13, r8, t5=r9)
                "movq 16({a}), %rdx",
                "xorl %r9d, %r9d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({b}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 24({b}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "adcxq %r9, %r8",
                "movl $0, %eax",
                "adoxq %rax, %r9",
                "adcxq %rax, %r9",

                // Reduce 2 -> (r11, r12, r13, r8), c = r9
                "movq %r10, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "adcxq %r10, %r8",
                "adoxq %r10, %r9",
                "adcxq %r10, %r9",

                // Iteration 3: (r11..r13, r8, c=r9) + a[3] * b[0..4] -> (r11..r13, r8, r9, t5=r10)
                "movq 24({a}), %rdx",
                "xorl %r10d, %r10d",
                "mulxq 0({b}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 8({b}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 16({b}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "mulxq 24({b}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "adcxq %r10, %r9",
                "movl $0, %eax",
                "adoxq %rax, %r10",
                "adcxq %rax, %r10",

                // Reduce 3 -> (r12, r13, r8, r9), c = r10
                "movq %r11, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "adcxq %r11, %r9",
                "adoxq %r11, %r10",
                "adcxq %r11, %r10",

                // Final branchless subtraction.
                "movq %r12, %rax",
                "movq %r13, %rcx",
                "movq %r8, %rdx",
                "movq %r9, %r11",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq 16({m}), %rdx",
                "sbbq 24({m}), %r11",
                "sbbq $0, %r10",
                "cmovncq %rax, %r12",
                "cmovncq %rcx, %r13",
                "cmovncq %rdx, %r8",
                "cmovncq %r11, %r9",

                a = in(reg) a.as_ptr(),
                b = in(reg) b.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r12") r0,
                out("r13") r1,
                out("r8") r2,
                out("r9") r3,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r10") _,
                out("r11") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1, r2, r3]
    }

    /// Computes `a^2 * R^-1 mod m` for a 4-limb odd modulus (`a^2 < m * 2^256`).
    ///
    /// # Safety
    ///
    /// `m` must be odd with `m_inv = -m[0]^-1 mod 2^64`, `a^2 < m * 2^256`,
    /// and the executing CPU must support ADX and BMI2.
    #[expect(
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Inlining keeps 4-limb 26-mulx block-interleaved Montgomery squaring completely spill-free (13 GPRs) inside the inline exponentiation ladder"
    )]
    #[inline(always)]
    #[must_use]
    pub unsafe fn sqr_4_unchecked(a: &[Limb; 4], m: &[Limb; 4], m_inv: Limb) -> [Limb; 4] {
        let r0: Limb;
        let r1: Limb;
        let r2: Limb;
        let r3: Limb;
        // SAFETY: references cover 4 initialized 64-bit limbs each; ADX + BMI2 are established
        // by dispatch. Splitting `a^2` into `S0 = a0^2 + 2*a0*(a1*B + a2*B^2 + a3*B^3)`,
        // `S1*B^2 = (a1^2 + 2*a1*(a2*B + a3*B^2))*B^2`, and `S2*B^4 = (a2^2 + 2*a2*a3*B + a3^2*B^2)*B^4`
        // lets REDC rows 0..1 run before `S1` (which starts at `B^2`) and rows 2..3 run before `S2`
        // (which starts at `B^4`), keeping all intermediate carries bounded (`<= 3`) and leaving
        // final `(r12, r13, r8, r9) + r10 * B^4 = (a^2 + Q * m) / B^4 < 2m` with `r10 in {0, 1}`.
        unsafe {
            asm!(
                // S0 (4 mulx): (r8..r12, c=r13) = a0^2 + 2*a0*(a1*B + a2*B^2 + a3*B^3) < 2*B^5.
                // Plain add/adc stays off the ADX pipe (Port 6 / Zn4ALU1) while r8 is ready in 4 cycles.
                "movq 0({a}), %rdx",
                "mulxq %rdx, %r8, %rcx",
                "mulxq 8({a}), %r9, %r10",
                "mulxq 16({a}), %rax, %r11",
                "addq %rax, %r10",
                "mulxq 24({a}), %rax, %r12",
                "adcq %rax, %r11",
                "adcq $0, %r12",
                "xorl %r13d, %r13d",
                "addq %r9, %r9",
                "adcq %r10, %r10",
                "adcq %r11, %r11",
                "adcq %r12, %r12",
                "adcq $0, %r13",
                "addq %rcx, %r9",
                "adcq $0, %r10",
                "adcq $0, %r11",
                "adcq $0, %r12",
                "adcq $0, %r13",

                // Reduce 0 (4 mulx): cancel r8 -> (r9, r10, r11, r12), c = r13 <= 2.
                "movq %r8, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %eax, %eax",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "adcxq %r8, %r12",
                "adoxq %r8, %r13",
                "adcxq %r8, %r13",

                // Reduce 1 (4 mulx): cancel r9 (no later term touches B^1) -> (r10..r13), c = r8 <= 1.
                "movq %r9, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r8d, %r8d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r9",
                "adoxq %rcx, %r10",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "adcxq %r9, %r13",
                "adoxq %r9, %r8",
                "adcxq %r9, %r8",

                // S1 (3 mulx): add a1^2 + 2*a1*(a2*B + a3*B^2) at weight B^2 into (r10..r13, r8).
                "movq 8({a}), %rdx",
                "mulxq %rdx, %rax, %rcx",
                "addq %rax, %r10",
                "adcq %rcx, %r11",
                "adcq $0, %r12",
                "adcq $0, %r13",
                "adcq $0, %r8",
                "mulxq 16({a}), %rax, %rcx",
                "mulxq 24({a}), %r9, %r14",
                "addq %r9, %rcx",
                "adcq $0, %r14",
                "xorl %r9d, %r9d",
                "addq %rax, %rax",
                "adcq %rcx, %rcx",
                "adcq %r14, %r14",
                "adcq $0, %r9",
                "addq %rax, %r11",
                "adcq %rcx, %r12",
                "adcq %r14, %r13",
                "adcq %r9, %r8",

                // Reduce 2 (4 mulx): cancel r10 -> (r11, r12, r13, r8), c = r9 <= 1.
                "movq %r10, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r9d, %r9d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r10",
                "adoxq %rcx, %r11",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "adcxq %r10, %r8",
                "adoxq %r10, %r9",
                "adcxq %r10, %r9",

                // Reduce 3 (4 mulx): cancel r11 (no later term touches B^3) -> (r12, r13, r8, r9), c = r10 <= 1.
                "movq %r11, %rdx",
                "imulq {m_inv}, %rdx",
                "xorl %r10d, %r10d",
                "mulxq 0({m}), %rax, %rcx",
                "adcxq %rax, %r11",
                "adoxq %rcx, %r12",
                "mulxq 8({m}), %rax, %rcx",
                "adcxq %rax, %r12",
                "adoxq %rcx, %r13",
                "mulxq 16({m}), %rax, %rcx",
                "adcxq %rax, %r13",
                "adoxq %rcx, %r8",
                "mulxq 24({m}), %rax, %rcx",
                "adcxq %rax, %r8",
                "adoxq %rcx, %r9",
                "adcxq %r11, %r9",
                "adoxq %r11, %r10",
                "adcxq %r11, %r10",

                // S2 (3 mulx): add a2^2 + 2*a2*a3*B + a3^2*B^2 at weight B^4 into (r12, r13, r8, r9, r10).
                "movq 16({a}), %rdx",
                "mulxq 24({a}), %rax, %rcx",
                "xorl %r11d, %r11d",
                "addq %rax, %rax",
                "adcq %rcx, %rcx",
                "adcq $0, %r11",
                "addq %rax, %r13",
                "adcq %rcx, %r8",
                "adcq %r11, %r9",
                "adcq $0, %r10",
                "mulxq %rdx, %rax, %rcx",
                "movq 24({a}), %rdx",
                "mulxq %rdx, %r11, %r14",
                "addq %rax, %r12",
                "adcq %rcx, %r13",
                "adcq %r11, %r8",
                "adcq %r14, %r9",
                "adcq $0, %r10",

                // Final branchless subtraction: select T - m iff r10*B^4 + (r12, r13, r8, r9) >= m.
                "movq %r12, %rax",
                "movq %r13, %rcx",
                "movq %r8, %rdx",
                "movq %r9, %r11",
                "subq 0({m}), %rax",
                "sbbq 8({m}), %rcx",
                "sbbq 16({m}), %rdx",
                "sbbq 24({m}), %r11",
                "sbbq $0, %r10",
                "cmovncq %rax, %r12",
                "cmovncq %rcx, %r13",
                "cmovncq %rdx, %r8",
                "cmovncq %r11, %r9",

                a = in(reg) a.as_ptr(),
                m = in(reg) m.as_ptr(),
                m_inv = in(reg) m_inv,
                out("r12") r0,
                out("r13") r1,
                out("r8") r2,
                out("r9") r3,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                out("r10") _,
                out("r11") _,
                out("r14") _,
                options(nostack, readonly, att_syntax)
            );
        }
        [r0, r1, r2, r3]
    }
}

//! ADX/BMI2 x86-64 two-limb Montgomery REDC (`redc_2`) step kernel.
//!
//! Accumulates `dst[0..len + 2] + pending * B^len + m[0..len] * (q0 + q1 * B)`
//! in 4-limb register blocks using two independent dual-carry ADX passes
//! (`mulxq`/`adcxq`/`adoxq`) with `q0` and `q1` held once in `%rdx` per block,
//! avoiding cross-flag carry stalls and halving `dst` memory traffic.

use core::arch::asm;

use core_anafis::Limb;

/// Adds `m[0..len] * (q0 + q1 * B) + pending * B^len` into `dst[0..len + 2]`
/// and returns the resulting carry bit out of `dst[len + 1]`.
///
/// # Safety
///
/// - `len >= 2`, `pending <= 1`.
/// - `dst` must cover `len + 2` aligned, initialized, writable limbs within `isize::MAX` bytes.
/// - `m` must cover `len` aligned, initialized limbs disjoint from `dst`.
/// - The executing CPU must support ADX and BMI2.
#[expect(
    clippy::inline_always,
    clippy::too_many_lines,
    reason = "Four-way blocked ADX dual-carry passes keep zero-overhead carry chains inside the REDC loop"
)]
#[inline(always)]
pub unsafe fn monty_redc_2_step_unchecked(
    mut dst: *mut Limb,
    m: *const Limb,
    len: usize,
    q0: Limb,
    q1: Limb,
    pending: Limb,
) -> Limb {
    debug_assert!(len >= 2, "two-limb REDC requires len >= 2");
    debug_assert!(pending <= 1, "deferred REDC carry is binary");
    let mut w0: Limb = 0;
    let mut w1: Limb = 0;

    // SAFETY:
    // 1. Caller supplies `len >= 2`, `len` aligned initialized limbs at `m`,
    //    `len + 2` aligned initialized writable limbs at `dst` disjoint from `m`,
    //    and CPU support for ADX + BMI2.
    // 2. Main loop visits offsets `0..=24` only while `len >= 4`, advancing both
    //    pointers by 4 limbs; tail visits `0` while `len > 0`, advancing by 1.
    //    Upon exit, `dst` points exactly at `orig_dst + orig_len`, where two
    //    initialized writable limbs (`[0]` and `[1]`) remain.
    // 3. Per 4-limb block with entering carries `w0, w1 <= B - 1`:
    //    `dst[0..4] + w0 + w1*B + m[0..4]*(q0 + q1*B)
    //      <= (B^4 - 1) + (B^2 - 1) + (B^4 - 1)*(B^2 - 1) = B^6 - 1`.
    //    Hence Pass A fits 5 limbs + binary carry (`r13 in {0, 1}`), and Pass B
    //    leaves the exact upper two carries `(r12, r13)` in `[0, B^2 - 1]` with
    //    no overflow out of `r13`.
    // 4. Per tail limb `j`, `dst[j] + w0 + w1*B + m[j]*(q0 + q1*B) <= B^3 - 1`,
    //    keeping `w1_next = hi(m[j]*q1) + CF + OF <= B - 1`.
    unsafe {
        asm!(
            "cmpq $4, {len}",
            "jb 1f",

            // 4-limb register-blocked dual-pass ADX loop (13 GPRs, 0 spills).
            "2:",
            "movq 0({dst}), %r8",
            "movq 8({dst}), %r9",
            "movq 16({dst}), %r10",
            "movq 24({dst}), %r11",
            "addq %r12, %r8",
            "adcq %r13, %r9",
            "adcq $0, %r10",
            "adcq $0, %r11",
            "movl $0, %r12d",
            "adcq $0, %r12",

            // Pass A: (r8..r11, r12, r13) += m[0..4] * q0; r13 serves as hi scratch.
            "movq {q0}, %rdx",
            "xorl %eax, %eax",
            "mulxq 0({m}), %rax, %r13",
            "adcxq %rax, %r8",
            "adoxq %r13, %r9",
            "mulxq 8({m}), %rax, %r13",
            "adcxq %rax, %r9",
            "adoxq %r13, %r10",
            "mulxq 16({m}), %rax, %r13",
            "adcxq %rax, %r10",
            "adoxq %r13, %r11",
            "mulxq 24({m}), %rax, %r13",
            "adcxq %rax, %r11",
            "adoxq %r13, %r12",
            "movl $0, %eax",
            "adcxq %rax, %r12",
            "movl $0, %r13d",
            "adoxq %rax, %r13",
            "adcxq %rax, %r13",

            // r8 is final dst[j]; store now so r8 serves as Pass B's hi scratch.
            "movq %r8, 0({dst})",

            // Pass B: (r9..r11, r12, r13) += m[0..4] * q1 (at weight B).
            "movq {q1}, %rdx",
            "xorl %eax, %eax",
            "mulxq 0({m}), %rax, %r8",
            "adcxq %rax, %r9",
            "adoxq %r8, %r10",
            "mulxq 8({m}), %rax, %r8",
            "adcxq %rax, %r10",
            "adoxq %r8, %r11",
            "mulxq 16({m}), %rax, %r8",
            "adcxq %rax, %r11",
            "adoxq %r8, %r12",
            "mulxq 24({m}), %rax, %r8",
            "adcxq %rax, %r12",
            "adoxq %r8, %r13",
            "movl $0, %eax",
            "adcxq %rax, %r13",

            "movq %r9, 8({dst})",
            "movq %r10, 16({dst})",
            "movq %r11, 24({dst})",
            "leaq 32({m}), {m}",
            "leaq 32({dst}), {dst}",
            "subq $4, {len}",
            "cmpq $4, {len}",
            "jae 2b",

            // Remainder 0..=3 limbs.
            "1:",
            "testq {len}, {len}",
            "jz 3f",

            "4:",
            "xorl %r9d, %r9d",
            "movq ({m}), %rdx",
            "mulxq {q0}, %rax, %r8",
            "adcxq ({dst}), %r12",
            "adoxq %rax, %r12",
            "movq %r12, ({dst})",
            "mulxq {q1}, %r12, %rax",
            "adcxq %r8, %r12",
            "adoxq %r13, %r12",
            "movq %rax, %r13",
            "adcxq %r9, %r13",
            "adoxq %r9, %r13",

            "leaq 8({m}), {m}",
            "leaq 8({dst}), {dst}",
            "decq {len}",
            "jnz 4b",

            "3:",
            dst = inout(reg) dst,
            m = inout(reg) m => _,
            len = inout(reg) len => _,
            q0 = in(reg) q0,
            q1 = in(reg) q1,
            inout("r12") w0,
            inout("r13") w1,
            out("rax") _,
            out("rdx") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            options(nostack, att_syntax)
        );
        let (sum0, mid_carry) = (*dst).carrying_add(w0, pending != 0);
        *dst = sum0;
        let (sum1, next_pending) = (*dst.add(1)).carrying_add(w1, mid_carry);
        *dst.add(1) = sum1;
        Limb::from(next_pending)
    }
}

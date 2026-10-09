//! ARM 32-bit (`ARMv6` / ARMv7-A non-Thumb) CIOS Montgomery reduction step
//! kernel using single-cycle 4-operand `umaal`.
//!
//! `umaal RdLo, RdHi, Rn, Rm` computes `(RdHi : RdLo) = Rn * Rm + RdLo + RdHi`,
//! collapsing both the multiply-add pass and the shifted reduction pass to four
//! instructions per limb with zero flags contention.

use core::arch::asm;

use core_anafis::Limb;

/// Fused CIOS Montgomery reduction step using ARM `umaal`.
///
/// Computes `(out[0..len] + a_i * b[0..len] + q * m[0..len]) / 2^32`, storing
/// the shifted result into `out[0..len]` and returning the top binary carry.
///
/// # Safety
///
/// - For nonzero `len`, all pointers must cover `len` aligned, initialized
///   32-bit limbs within `isize::MAX` bytes; `out` must be writable and disjoint
///   from `b` and `m`.
/// - `m` must be odd and `m_inv = -m[0]^-1 mod 2^32`.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the umaal CIOS step directly inside Montgomery multiplication"
)]
#[inline(always)]
pub unsafe fn monty_redc_step_unchecked(
    out: *mut Limb,
    b: *const Limb,
    m: *const Limb,
    len: usize,
    a_i: Limb,
    m_inv: Limb,
) -> Limb {
    if len == 0 {
        return 0;
    }
    let carry_out: Limb;
    // SAFETY: `len > 0` bounds all `len` aligned 4-byte reads/writes across `b`, `m`,
    // and disjoint writable `out`. Pass 3 loads `out[j]` before storing `out[j - 1]`.
    // Each `umaal` sum is `<= (2^32 - 1)^2 + 2*(2^32 - 1) = 2^64 - 1` (exact).
    // Uses 11 GPRs (`b` reused as `c2`, `a_i` reused as `q`, `m_inv` reused as `carry_out`).
    unsafe {
        asm!(
            // --- Pass 1: out[0..len] += a_i * b[0..len], carry -> c1 ---
            "mov {c1}, #0",
            "mov {op}, {out}",
            "mov {cnt}, {len}",
            "1:",
            "ldr {val}, [{b}], #4",
            "ldr {acc}, [{op}]",
            "umaal {acc}, {c1}, {val}, {a_i}",
            "str {acc}, [{op}], #4",
            "subs {cnt}, {cnt}, #1",
            "bne 1b",

            // --- Pass 2: q (in a_i) = out[0] * m_inv ---
            "ldr {acc}, [{out}]",
            "mul {a_i}, {acc}, {m_inv}",

            // --- Pass 3: out[0..len - 1] = (out + q * m) >> 32, carry -> c2 (in b) ---
            "ldr {val}, [{m}], #4",
            "mov {b}, #0",
            "umaal {acc}, {b}, {val}, {a_i}",            // acc == 0 (discarded), b = carry0
            "subs {cnt}, {len}, #1",
            "beq 3f",
            "add {op}, {out}, #4",                       // read ptr = out + 1
            "2:",
            "ldr {val}, [{m}], #4",
            "ldr {acc}, [{op}], #4",
            "umaal {acc}, {b}, {val}, {a_i}",
            "str {acc}, [{out}], #4",
            "subs {cnt}, {cnt}, #1",
            "bne 2b",

            // --- Final limb: out[len - 1] = c1 + c2, return binary overflow in m_inv ---
            "3:",
            "adds {acc}, {c1}, {b}",
            "str {acc}, [{out}]",
            "mov {m_inv}, #0",
            "adc {m_inv}, {m_inv}, #0",

            out = inout(reg) out => _,
            b = inout(reg) b => _,
            m = inout(reg) m => _,
            len = in(reg) len,
            a_i = inout(reg) a_i => _,
            m_inv = inout(reg) m_inv => carry_out,
            c1 = out(reg) _,
            op = out(reg) _,
            cnt = out(reg) _,
            val = out(reg) _,
            acc = out(reg) _,
            options(nostack)
        );
    }
    carry_out
}

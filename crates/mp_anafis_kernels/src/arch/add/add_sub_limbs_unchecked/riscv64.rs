//! RISC-V 64-bit simultaneous addition and subtraction kernel.
//!
//! Uses flagless `sltu` carry and borrow GPRs (`carry`, `borrow`) with zero
//! flag contention, reading each operand pair once per limb.

use core::arch::asm;

use core_anafis::Limb;

/// Replaces `(sum, difference)` with `(sum + difference, sum - difference)` over
/// `len` limbs and returns `(carry, borrow)`.
///
/// # Safety
///
/// For nonzero `len`, `sum` and `difference` must cover `len` aligned,
/// initialized, writable disjoint limbs within `isize::MAX` bytes.
#[expect(
    clippy::inline_always,
    reason = "Inlining keeps the flagless dual-chain butterfly at Toom and SSA callers"
)]
#[inline(always)]
pub unsafe fn add_sub_limbs_unchecked(
    sum: *mut Limb,
    difference: *mut Limb,
    len: usize,
) -> (Limb, Limb) {
    if len == 0 {
        return (0, 0);
    }
    let mut carry: Limb = 0;
    let mut borrow: Limb = 0;
    let chunks = len >> 1;
    let rem = len & 1;
    // SAFETY: `2 * chunks + rem == len` bounds every load and store inside the
    // disjoint writable spans. Both carry and borrow remain binary (`0` or `1`).
    unsafe {
        asm!(
            "beqz {chunks}, 1f",
            ".p2align 4",
            "2:",
            // Limb 0
            "ld {a}, 0({sum})",
            "ld {b}, 0({diff})",
            "add {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "sd {s}, 0({sum})",
            "sub {d}, {a}, {b}",
            "sltu {b0}, {a}, {b}",
            "sltu {b1}, {d}, {borrow}",
            "sub {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "sd {d}, 0({diff})",
            // Limb 1
            "ld {a}, 8({sum})",
            "ld {b}, 8({diff})",
            "add {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "sd {s}, 8({sum})",
            "sub {d}, {a}, {b}",
            "sltu {b0}, {a}, {b}",
            "sltu {b1}, {d}, {borrow}",
            "sub {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "sd {d}, 8({diff})",
            "addi {sum}, {sum}, 16",
            "addi {diff}, {diff}, 16",
            "addi {chunks}, {chunks}, -1",
            "bnez {chunks}, 2b",

            "1:",
            "beqz {rem}, 3f",
            "ld {a}, 0({sum})",
            "ld {b}, 0({diff})",
            "add {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "sd {s}, 0({sum})",
            "sub {d}, {a}, {b}",
            "sltu {b0}, {a}, {b}",
            "sltu {b1}, {d}, {borrow}",
            "sub {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "sd {d}, 0({diff})",
            "3:",

            sum = inout(reg) sum => _,
            diff = inout(reg) difference => _,
            chunks = inout(reg) chunks => _,
            rem = in(reg) rem,
            carry = inout(reg) carry,
            borrow = inout(reg) borrow,
            a = out(reg) _,
            b = out(reg) _,
            s = out(reg) _,
            d = out(reg) _,
            c0 = out(reg) _,
            c1 = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            options(nostack)
        );
    }
    (carry, borrow)
}

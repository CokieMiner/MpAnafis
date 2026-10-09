//! `LoongArch64` simultaneous addition and reverse-subtraction kernel.
//!
//! Uses flagless `sltu` carry and borrow GPRs with zero flag contention.

use core::arch::asm;

use core_anafis::Limb;

/// Replaces `(sum, difference)` with `(sum + difference, difference - sum)` over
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
pub unsafe fn add_reverse_sub_limbs_unchecked(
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
            "ld.d {a}, {sum}, 0",
            "ld.d {b}, {diff}, 0",
            "add.d {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add.d {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "st.d {s}, {sum}, 0",
            "sub.d {d}, {b}, {a}",
            "sltu {b0}, {b}, {a}",
            "sltu {b1}, {d}, {borrow}",
            "sub.d {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "st.d {d}, {diff}, 0",
            // Limb 1
            "ld.d {a}, {sum}, 8",
            "ld.d {b}, {diff}, 8",
            "add.d {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add.d {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "st.d {s}, {sum}, 8",
            "sub.d {d}, {b}, {a}",
            "sltu {b0}, {b}, {a}",
            "sltu {b1}, {d}, {borrow}",
            "sub.d {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "st.d {d}, {diff}, 8",
            "addi.d {sum}, {sum}, 16",
            "addi.d {diff}, {diff}, 16",
            "addi.d {chunks}, {chunks}, -1",
            "bnez {chunks}, 2b",

            "1:",
            "beqz {rem}, 3f",
            "ld.d {a}, {sum}, 0",
            "ld.d {b}, {diff}, 0",
            "add.d {s}, {a}, {b}",
            "sltu {c0}, {s}, {b}",
            "add.d {s}, {s}, {carry}",
            "sltu {c1}, {s}, {carry}",
            "or {carry}, {c0}, {c1}",
            "st.d {s}, {sum}, 0",
            "sub.d {d}, {b}, {a}",
            "sltu {b0}, {b}, {a}",
            "sltu {b1}, {d}, {borrow}",
            "sub.d {d}, {d}, {borrow}",
            "or {borrow}, {b0}, {b1}",
            "st.d {d}, {diff}, 0",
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

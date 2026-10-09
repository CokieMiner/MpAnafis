//! AVX-512 IFMA (`avx512ifma` + `avx512f`) radix-`2^52` schoolbook kernels.
//!
//! Converts 64-bit limbs into radix-`2^52` digits (`13` limbs `<-> 16` digits)
//! using contiguous 512-bit permutes and variable shifts (zero gather/scatter),
//! evaluates output-stationary 8-lane ZMM convolutions with 4-way unrolled
//! `_mm512_madd52lo_epu64` / `_mm512_madd52hi_epu64` pairs, folds cross-lane
//! high products and 12-bit guard carries inline via `_mm512_alignr_epi64::<7>`,
//! and unpacks directly into 64-bit output limbs within a single 4 KiB stack page.
//!
//! Guard-bit overflow proof: for `IFMA_MAX_LIMBS = 91` (`MAX_DIGITS = 112`),
//! each output column receives at most `112` low (`<= 2^52 - 1`) and `112` high
//! (`<= 2^52 - 2`) terms, totaling `< 224 * 2^52 < 2^60 << 2^64`. After
//! squaring doubles the strict upper triangle (`< 112 * 2^52`) and adds the
//! diagonal term (`< 2^52`), every column stays `< 225 * 2^52 < 2^60 << 2^64`.
//! Shifting the 12-bit upper carry once in vectors leaves each digit
//! `<= 2^52 + 224`, so the final carry propagation carries at most `1` per digit.

#![expect(
    unsafe_code,
    reason = "AVX-512 IFMA intrinsics and caller-validated raw limb spans require unsafe blocks"
)]
#![expect(
    clippy::as_conversions,
    clippy::cast_possible_wrap,
    reason = "On 64-bit x86-64 Limb is u64-sized and SIMD broadcast intrinsics take i64"
)]

#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
use core::arch::x86_64::{_mm512_mask_madd52hi_epu64, _mm512_mask_madd52lo_epu64};
use core::{
    arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_alignr_epi64, _mm512_and_si512, _mm512_cmpgt_epu64_mask,
        _mm512_loadu_si512, _mm512_madd52hi_epu64, _mm512_madd52lo_epu64, _mm512_mask_or_epi64,
        _mm512_or_si512, _mm512_permutex2var_epi64, _mm512_permutexvar_epi64, _mm512_set_epi64,
        _mm512_set1_epi64, _mm512_setzero_si512, _mm512_slli_epi64, _mm512_sllv_epi64,
        _mm512_srli_epi64, _mm512_srlv_epi64, _mm512_storeu_si512,
    },
    mem::MaybeUninit,
    ptr::copy_nonoverlapping,
};

use core_anafis::Limb;

/// Maximum operand width handled in a single stack-resident IFMA block
/// (`91 * 64 = 112 * 52 = 5824` bits, fitting all buffers under one 4 KiB page).
pub const IFMA_MAX_LIMBS: usize = 91;

/// Minimum operand width for dispatching multiplication to AVX-512 IFMA.
pub const IFMA_MUL_MIN_LIMBS: usize = 15;

/// Minimum operand width for dispatching squaring to AVX-512 IFMA.
#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
pub const IFMA_SQR_MIN_LIMBS: usize = 16;

const MAX_DIGITS: usize = 112;
const PAD: usize = 8;
const MASK_52: Limb = (1_usize << 52) - 1;

/// Exact number of 52-bit digits needed for `len` 64-bit limbs (`len <= 2 * IFMA_MAX_LIMBS`).
#[inline]
const fn digits_52(len: usize) -> usize {
    // SAFETY: caller enforces len <= 2 * IFMA_MAX_LIMBS = 182, so len * 16 <= 2912.
    unsafe { len.unchecked_mul(16) }.div_ceil(13)
}

/// Computes `dst[0..len_a + len_b] = a[0..len_a] * b[0..len_b]` using AVX-512 IFMA.
///
/// # Safety
///
/// - The CPU must support `avx512ifma` and `avx512f`.
/// - `1 <= len_a <= IFMA_MAX_LIMBS` and `1 <= len_b <= IFMA_MAX_LIMBS`.
/// - `a` and `b` must cover `len_a` and `len_b` aligned initialized readable limbs.
/// - `dst` must cover `len_a + len_b` aligned writable limbs disjoint from `a` and `b`.
#[target_feature(enable = "avx512ifma,avx512f")]
pub unsafe fn mul_block_ifma(
    dst: *mut Limb,
    a: *const Limb,
    len_a: usize,
    b: *const Limb,
    len_b: usize,
) {
    debug_assert!(
        (1..=IFMA_MAX_LIMBS).contains(&len_a),
        "IFMA block width len_a must lie in 1..=IFMA_MAX_LIMBS"
    );
    debug_assert!(
        (1..=IFMA_MAX_LIMBS).contains(&len_b),
        "IFMA block width len_b must lie in 1..=IFMA_MAX_LIMBS"
    );

    let mut a_buf = MaybeUninit::<[Limb; MAX_DIGITS]>::uninit();
    let mut b_pad = MaybeUninit::<[Limb; PAD + MAX_DIGITS + PAD]>::uninit();
    let mut acc = MaybeUninit::<[Limb; 2 * MAX_DIGITS + 16]>::uninit();

    // SAFETY: caller guarantees AVX-512 IFMA+F, valid disjoint input/output spans,
    // and len_a, len_b in 1..=IFMA_MAX_LIMBS. Stack buffers satisfy:
    // - a_buf holds ceil(len_a / 13) * 16 <= MAX_DIGITS limbs.
    // - b_pad holds 8 left zeros, mb <= MAX_DIGITS digits, and 8 right zeros at PAD + mb..PAD + mb + 8.
    // - For every output block k < out_52 and i in [i_start, i_end), PAD + k - i lies in
    //   [1, PAD + mb - 1], keeping every 8-lane load strictly inside b_pad[1..PAD + mb + 7].
    // - acc holds num_blocks * 8 <= 2 * MAX_DIGITS digits plus 16 trailing zero limbs.
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask52 = _mm512_set1_epi64(MASK_52 as i64);

        let a_ptr = a_buf.as_mut_ptr().cast::<Limb>();
        let b_pad_ptr = b_pad.as_mut_ptr().cast::<Limb>();
        let acc_ptr = acc.as_mut_ptr().cast::<Limb>();

        let ma = pack_radix52(a_ptr, a, len_a, mask52);
        _mm512_storeu_si512(b_pad_ptr.cast(), zero);
        let mb = pack_radix52(b_pad_ptr.add(PAD), b, len_b, mask52);
        _mm512_storeu_si512(b_pad_ptr.add(PAD.unchecked_add(mb)).cast(), zero);

        let out_len = len_a.unchecked_add(len_b);
        let out_52 = digits_52(out_len);
        let num_blocks = out_52.unchecked_add(7) >> 3;

        let mut prev_hi = zero;
        let mut prev_carry = zero;
        let mut k = 0_usize;
        for _ in 0..num_blocks {
            let i_start = k.unchecked_add(1).saturating_sub(mb);
            let i_end = ma.min(k.unchecked_add(8));
            let b_base = b_pad_ptr.add(PAD.unchecked_add(k));

            let mut lo0 = zero;
            let mut hi0 = zero;
            let mut lo1 = zero;
            let mut hi1 = zero;
            let mut lo2 = zero;
            let mut hi2 = zero;
            let mut lo3 = zero;
            let mut hi3 = zero;

            let mut i = i_start;
            let count = i_end.saturating_sub(i_start);
            let chunks = count >> 2;
            let rem = count & 3;
            for _ in 0..chunks {
                let a0 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b0 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo0 = _mm512_madd52lo_epu64(lo0, a0, b0);
                hi0 = _mm512_madd52hi_epu64(hi0, a0, b0);

                let i1 = i.unchecked_add(1);
                let a1 = _mm512_set1_epi64(*a_ptr.add(i1) as i64);
                let b1 = _mm512_loadu_si512(b_base.sub(i1).cast());
                lo1 = _mm512_madd52lo_epu64(lo1, a1, b1);
                hi1 = _mm512_madd52hi_epu64(hi1, a1, b1);

                let i2 = i.unchecked_add(2);
                let a2 = _mm512_set1_epi64(*a_ptr.add(i2) as i64);
                let b2 = _mm512_loadu_si512(b_base.sub(i2).cast());
                lo2 = _mm512_madd52lo_epu64(lo2, a2, b2);
                hi2 = _mm512_madd52hi_epu64(hi2, a2, b2);

                let i3 = i.unchecked_add(3);
                let a3 = _mm512_set1_epi64(*a_ptr.add(i3) as i64);
                let b3 = _mm512_loadu_si512(b_base.sub(i3).cast());
                lo3 = _mm512_madd52lo_epu64(lo3, a3, b3);
                hi3 = _mm512_madd52hi_epu64(hi3, a3, b3);

                i = i.unchecked_add(4);
            }
            if rem >= 2 {
                let a0 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b0 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo0 = _mm512_madd52lo_epu64(lo0, a0, b0);
                hi0 = _mm512_madd52hi_epu64(hi0, a0, b0);

                let i1 = i.unchecked_add(1);
                let a1 = _mm512_set1_epi64(*a_ptr.add(i1) as i64);
                let b1 = _mm512_loadu_si512(b_base.sub(i1).cast());
                lo1 = _mm512_madd52lo_epu64(lo1, a1, b1);
                hi1 = _mm512_madd52hi_epu64(hi1, a1, b1);

                i = i.unchecked_add(2);
            }
            if (rem & 1) != 0 {
                let a2 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b2 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo2 = _mm512_madd52lo_epu64(lo2, a2, b2);
                hi2 = _mm512_madd52hi_epu64(hi2, a2, b2);
            }

            let sum_lo = _mm512_add_epi64(_mm512_add_epi64(lo0, lo1), _mm512_add_epi64(lo2, lo3));
            let sum_hi = _mm512_add_epi64(_mm512_add_epi64(hi0, hi1), _mm512_add_epi64(hi2, hi3));
            let col = _mm512_add_epi64(sum_lo, _mm512_alignr_epi64::<7>(sum_hi, prev_hi));
            prev_hi = sum_hi;

            let lo_part = _mm512_and_si512(col, mask52);
            let hi_part = _mm512_srli_epi64::<52>(col);
            let reduced = _mm512_add_epi64(lo_part, _mm512_alignr_epi64::<7>(hi_part, prev_carry));
            prev_carry = hi_part;

            _mm512_storeu_si512(acc_ptr.add(k).cast(), reduced);
            k = k.unchecked_add(8);
        }

        _mm512_storeu_si512(acc_ptr.add(k).cast(), zero);
        _mm512_storeu_si512(acc_ptr.add(k.unchecked_add(8)).cast(), zero);
        unpack_radix52(dst, acc_ptr, out_len, mask52);
    }
}

/// Computes `dst[0..2 * len] = a[0..len]^2` using AVX-512 IFMA.
///
/// Evaluates the strict upper triangle with unmasked 4-way unrolled pairs for
/// `2 * i < k`, four branch-free masked pairs across the diagonal `2 * i in [k, k + 7]`,
/// doubles the triangle in one shift, and folds the four diagonal squares into
/// even (`0x55`) and odd (`0xAA`) lanes before inline guard-carry reduction.
///
/// # Safety
///
/// - The CPU must support `avx512ifma` and `avx512f`.
/// - `1 <= len <= IFMA_MAX_LIMBS`.
/// - `a` must cover `len` aligned initialized readable limbs.
/// - `dst` must cover `2 * len` aligned writable limbs disjoint from `a`.
#[cfg(any(
    all(
        target_feature = "adx",
        target_feature = "bmi2",
        target_feature = "avx512ifma",
        target_feature = "avx512f"
    ),
    all(feature = "std", not(target_feature = "bmi2"))
))]
#[expect(
    clippy::too_many_lines,
    reason = "Output-stationary squaring keeps upper-triangle accumulators, diagonal masks, and carry folding in one register scope"
)]
#[target_feature(enable = "avx512ifma,avx512f")]
pub unsafe fn sqr_block_ifma(dst: *mut Limb, a: *const Limb, len: usize) {
    debug_assert!(
        (1..=IFMA_MAX_LIMBS).contains(&len),
        "IFMA square block width must lie in 1..=IFMA_MAX_LIMBS"
    );

    let mut a_pad = MaybeUninit::<[Limb; PAD + MAX_DIGITS + PAD]>::uninit();
    let mut acc = MaybeUninit::<[Limb; 2 * MAX_DIGITS + 16]>::uninit();

    // SAFETY: caller guarantees AVX-512 IFMA+F, valid disjoint input/output spans,
    // and len in 1..=IFMA_MAX_LIMBS. a_pad has 8 left zeros, m <= MAX_DIGITS digits,
    // and 8 right zeros at PAD + m..PAD + m + 8. For every block k < out_52 <= 2*m,
    // half_k = k >> 1 < m, so unmasked, diagonal-crossing, and diagonal loads all
    // stay strictly inside a_pad[5..PAD + m + 7].
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask52 = _mm512_set1_epi64(MASK_52 as i64);
        let dup_idx = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);

        let a_pad_ptr = a_pad.as_mut_ptr().cast::<Limb>();
        let a_ptr = a_pad_ptr.add(PAD);
        let acc_ptr = acc.as_mut_ptr().cast::<Limb>();

        _mm512_storeu_si512(a_pad_ptr.cast(), zero);
        let m = pack_radix52(a_ptr, a, len, mask52);
        _mm512_storeu_si512(a_ptr.add(m).cast(), zero);

        let out_len = len.unchecked_mul(2);
        let out_52 = digits_52(out_len);
        let num_blocks = out_52.unchecked_add(7) >> 3;

        let mut prev_hi = zero;
        let mut prev_carry = zero;
        let mut k = 0_usize;
        for _ in 0..num_blocks {
            let half_k = k >> 1;
            let i_start = k.unchecked_add(1).saturating_sub(m);
            let i_mid = m.min(half_k);
            let b_base = a_ptr.add(k);

            let mut lo0 = zero;
            let mut hi0 = zero;
            let mut lo1 = zero;
            let mut hi1 = zero;
            let mut lo2 = zero;
            let mut hi2 = zero;
            let mut lo3 = zero;
            let mut hi3 = zero;

            let mut i = i_start;
            let count = i_mid.saturating_sub(i_start);
            let chunks = count >> 2;
            let rem = count & 3;
            for _ in 0..chunks {
                let a0 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b0 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo0 = _mm512_madd52lo_epu64(lo0, a0, b0);
                hi0 = _mm512_madd52hi_epu64(hi0, a0, b0);

                let i1 = i.unchecked_add(1);
                let a1 = _mm512_set1_epi64(*a_ptr.add(i1) as i64);
                let b1 = _mm512_loadu_si512(b_base.sub(i1).cast());
                lo1 = _mm512_madd52lo_epu64(lo1, a1, b1);
                hi1 = _mm512_madd52hi_epu64(hi1, a1, b1);

                let i2 = i.unchecked_add(2);
                let a2 = _mm512_set1_epi64(*a_ptr.add(i2) as i64);
                let b2 = _mm512_loadu_si512(b_base.sub(i2).cast());
                lo2 = _mm512_madd52lo_epu64(lo2, a2, b2);
                hi2 = _mm512_madd52hi_epu64(hi2, a2, b2);

                let i3 = i.unchecked_add(3);
                let a3 = _mm512_set1_epi64(*a_ptr.add(i3) as i64);
                let b3 = _mm512_loadu_si512(b_base.sub(i3).cast());
                lo3 = _mm512_madd52lo_epu64(lo3, a3, b3);
                hi3 = _mm512_madd52hi_epu64(hi3, a3, b3);

                i = i.unchecked_add(4);
            }
            if rem >= 2 {
                let a0 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b0 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo0 = _mm512_madd52lo_epu64(lo0, a0, b0);
                hi0 = _mm512_madd52hi_epu64(hi0, a0, b0);

                let i1 = i.unchecked_add(1);
                let a1 = _mm512_set1_epi64(*a_ptr.add(i1) as i64);
                let b1 = _mm512_loadu_si512(b_base.sub(i1).cast());
                lo1 = _mm512_madd52lo_epu64(lo1, a1, b1);
                hi1 = _mm512_madd52hi_epu64(hi1, a1, b1);

                i = i.unchecked_add(2);
            }
            if (rem & 1) != 0 {
                let a2 = _mm512_set1_epi64(*a_ptr.add(i) as i64);
                let b2 = _mm512_loadu_si512(b_base.sub(i).cast());
                lo2 = _mm512_madd52lo_epu64(lo2, a2, b2);
                hi2 = _mm512_madd52hi_epu64(hi2, a2, b2);
            }

            let c0 = _mm512_set1_epi64(*a_ptr.add(half_k) as i64);
            let d0 = _mm512_loadu_si512(b_base.sub(half_k).cast());
            lo0 = _mm512_mask_madd52lo_epu64(lo0, 0xFE, c0, d0);
            hi0 = _mm512_mask_madd52hi_epu64(hi0, 0xFE, c0, d0);

            let h1 = half_k.unchecked_add(1);
            let c1 = _mm512_set1_epi64(*a_ptr.add(h1) as i64);
            let d1 = _mm512_loadu_si512(b_base.sub(h1).cast());
            lo1 = _mm512_mask_madd52lo_epu64(lo1, 0xF8, c1, d1);
            hi1 = _mm512_mask_madd52hi_epu64(hi1, 0xF8, c1, d1);

            let h2 = half_k.unchecked_add(2);
            let c2 = _mm512_set1_epi64(*a_ptr.add(h2) as i64);
            let d2 = _mm512_loadu_si512(b_base.sub(h2).cast());
            lo2 = _mm512_mask_madd52lo_epu64(lo2, 0xE0, c2, d2);
            hi2 = _mm512_mask_madd52hi_epu64(hi2, 0xE0, c2, d2);

            let h3 = half_k.unchecked_add(3);
            let c3 = _mm512_set1_epi64(*a_ptr.add(h3) as i64);
            let d3 = _mm512_loadu_si512(b_base.sub(h3).cast());
            lo3 = _mm512_mask_madd52lo_epu64(lo3, 0x80, c3, d3);
            hi3 = _mm512_mask_madd52hi_epu64(hi3, 0x80, c3, d3);

            let sum_lo = _mm512_add_epi64(_mm512_add_epi64(lo0, lo1), _mm512_add_epi64(lo2, lo3));
            let sum_hi = _mm512_add_epi64(_mm512_add_epi64(hi0, hi1), _mm512_add_epi64(hi2, hi3));
            let tri = _mm512_add_epi64(sum_lo, _mm512_alignr_epi64::<7>(sum_hi, prev_hi));
            prev_hi = sum_hi;

            let diag_raw = _mm512_loadu_si512(a_ptr.add(half_k).cast());
            let diag = _mm512_permutexvar_epi64(dup_idx, diag_raw);
            let doubled = _mm512_slli_epi64::<1>(tri);
            let with_lo = _mm512_mask_madd52lo_epu64(doubled, 0x55, diag, diag);
            let col = _mm512_mask_madd52hi_epu64(with_lo, 0xAA, diag, diag);

            let lo_part = _mm512_and_si512(col, mask52);
            let hi_part = _mm512_srli_epi64::<52>(col);
            let reduced = _mm512_add_epi64(lo_part, _mm512_alignr_epi64::<7>(hi_part, prev_carry));
            prev_carry = hi_part;

            _mm512_storeu_si512(acc_ptr.add(k).cast(), reduced);
            k = k.unchecked_add(8);
        }

        _mm512_storeu_si512(acc_ptr.add(k).cast(), zero);
        _mm512_storeu_si512(acc_ptr.add(k.unchecked_add(8)).cast(), zero);
        unpack_radix52(dst, acc_ptr, out_len, mask52);
    }
}

/// Packs `len` 64-bit limbs into radix-`2^52` digits (`13` limbs -> `16` digits)
/// using contiguous 512-bit permutes and variable shifts.
#[expect(
    clippy::inline_always,
    reason = "Inlining shares mask52 and AVX-512F target feature with the IFMA block caller"
)]
#[inline(always)]
unsafe fn pack_radix52(
    mut dst: *mut Limb,
    mut src: *const Limb,
    len: usize,
    mask52: __m512i,
) -> usize {
    let mut rem = len;
    // SAFETY: caller provides AVX-512F, `len` readable limbs in `src`, and
    // `ceil(len / 13) * 16` writable limbs in `dst`.
    unsafe {
        let low_perm_right = _mm512_set_epi64(5, 4, 4, 3, 2, 1, 0, 0);
        let low_perm_left = _mm512_set_epi64(6, 5, 4, 4, 3, 2, 1, 0);
        let low_right_shift = _mm512_set_epi64(44, 56, 4, 16, 28, 40, 52, 0);
        let low_left_shift = _mm512_set_epi64(20, 8, 64, 48, 36, 24, 12, 64);

        let high_perm_right = _mm512_set_epi64(7, 6, 5, 4, 3, 3, 2, 1);
        let high_perm_left = _mm512_set_epi64(7, 7, 6, 5, 4, 3, 3, 2);
        let high_right_shift = _mm512_set_epi64(12, 24, 36, 48, 60, 8, 20, 32);
        let high_left_shift = _mm512_set_epi64(64, 40, 28, 16, 4, 64, 44, 32);

        while rem >= 13 {
            let v_lo = _mm512_loadu_si512(src.cast());
            let v_hi = _mm512_loadu_si512(src.add(5).cast());
            let out0 = _mm512_and_si512(
                _mm512_or_si512(
                    _mm512_srlv_epi64(
                        _mm512_permutexvar_epi64(low_perm_right, v_lo),
                        low_right_shift,
                    ),
                    _mm512_sllv_epi64(
                        _mm512_permutexvar_epi64(low_perm_left, v_lo),
                        low_left_shift,
                    ),
                ),
                mask52,
            );
            let out1 = _mm512_and_si512(
                _mm512_or_si512(
                    _mm512_srlv_epi64(
                        _mm512_permutexvar_epi64(high_perm_right, v_hi),
                        high_right_shift,
                    ),
                    _mm512_sllv_epi64(
                        _mm512_permutexvar_epi64(high_perm_left, v_hi),
                        high_left_shift,
                    ),
                ),
                mask52,
            );
            _mm512_storeu_si512(dst.cast(), out0);
            _mm512_storeu_si512(dst.add(8).cast(), out1);
            src = src.add(13);
            dst = dst.add(16);
            rem = rem.unchecked_sub(13);
        }
        if rem != 0 {
            let mut tail = [0_usize; 13];
            copy_nonoverlapping(src, tail.as_mut_ptr(), rem);
            let v_lo = _mm512_loadu_si512(tail.as_ptr().cast());
            let v_hi = _mm512_loadu_si512(tail.as_ptr().add(5).cast());
            let out0 = _mm512_and_si512(
                _mm512_or_si512(
                    _mm512_srlv_epi64(
                        _mm512_permutexvar_epi64(low_perm_right, v_lo),
                        low_right_shift,
                    ),
                    _mm512_sllv_epi64(
                        _mm512_permutexvar_epi64(low_perm_left, v_lo),
                        low_left_shift,
                    ),
                ),
                mask52,
            );
            let out1 = _mm512_and_si512(
                _mm512_or_si512(
                    _mm512_srlv_epi64(
                        _mm512_permutexvar_epi64(high_perm_right, v_hi),
                        high_right_shift,
                    ),
                    _mm512_sllv_epi64(
                        _mm512_permutexvar_epi64(high_perm_left, v_hi),
                        high_left_shift,
                    ),
                ),
                mask52,
            );
            _mm512_storeu_si512(dst.cast(), out0);
            _mm512_storeu_si512(dst.add(8).cast(), out1);
        }
    }
    digits_52(len)
}

/// Propagates residual single-bit carries across pre-reduced radix-`2^52` digits
/// and unpacks `16` digits -> `13` 64-bit limbs directly into `dst[0..out_len]`.
#[expect(
    clippy::inline_always,
    reason = "Inlining shares mask52 and AVX-512F target feature with the IFMA block caller"
)]
#[inline(always)]
unsafe fn unpack_radix52(
    mut dst: *mut Limb,
    mut acc: *const Limb,
    out_len: usize,
    mask52: __m512i,
) {
    let mut carry: Limb = 0;
    let mut rem = out_len;
    // SAFETY: caller provides AVX-512F, `dst` covering `out_len` writable limbs,
    // and `acc` covering `ceil(out_len / 13) * 16` initialized pre-reduced digits
    // (each `<= 2^52 + 224`, trailing digits beyond `digits_52(out_len)` zero).
    unsafe {
        let low_right_idx = _mm512_set_epi64(8, 7, 6, 4, 3, 2, 1, 0);
        let low_left_idx = _mm512_set_epi64(9, 8, 7, 5, 4, 3, 2, 1);
        let low_right_shift = _mm512_set_epi64(32, 20, 8, 48, 36, 24, 12, 0);
        let low_left_shift = _mm512_set_epi64(20, 32, 44, 4, 16, 28, 40, 52);

        let high_right_idx = _mm512_set_epi64(14, 13, 12, 11, 9, 8, 7, 6);
        let high_left_idx = _mm512_set_epi64(15, 14, 13, 12, 10, 9, 8, 7);
        let high_right_shift = _mm512_set_epi64(40, 28, 16, 4, 44, 32, 20, 8);
        let high_left_shift = _mm512_set_epi64(12, 24, 36, 48, 8, 20, 32, 44);

        while rem >= 13 {
            let (v0, v1) = normalize_16_vecs(acc, &mut carry, mask52);
            let w0_base = _mm512_or_si512(
                _mm512_srlv_epi64(
                    _mm512_permutex2var_epi64(v0, low_right_idx, v1),
                    low_right_shift,
                ),
                _mm512_sllv_epi64(
                    _mm512_permutex2var_epi64(v0, low_left_idx, v1),
                    low_left_shift,
                ),
            );
            let w0 = _mm512_mask_or_epi64(
                w0_base,
                0x10,
                w0_base,
                _mm512_slli_epi64::<56>(_mm512_alignr_epi64::<2>(v0, v0)),
            );
            let w1_base = _mm512_or_si512(
                _mm512_srlv_epi64(
                    _mm512_permutex2var_epi64(v0, high_right_idx, v1),
                    high_right_shift,
                ),
                _mm512_sllv_epi64(
                    _mm512_permutex2var_epi64(v0, high_left_idx, v1),
                    high_left_shift,
                ),
            );
            let w1 = _mm512_mask_or_epi64(w1_base, 0x08, w1_base, _mm512_slli_epi64::<60>(v1));
            _mm512_storeu_si512(dst.cast(), w0);
            _mm512_storeu_si512(dst.add(5).cast(), w1);
            acc = acc.add(16);
            dst = dst.add(13);
            rem = rem.unchecked_sub(13);
        }
        if rem != 0 {
            let (v0, v1) = normalize_16_vecs(acc, &mut carry, mask52);
            let w0_base = _mm512_or_si512(
                _mm512_srlv_epi64(
                    _mm512_permutex2var_epi64(v0, low_right_idx, v1),
                    low_right_shift,
                ),
                _mm512_sllv_epi64(
                    _mm512_permutex2var_epi64(v0, low_left_idx, v1),
                    low_left_shift,
                ),
            );
            let w0 = _mm512_mask_or_epi64(
                w0_base,
                0x10,
                w0_base,
                _mm512_slli_epi64::<56>(_mm512_alignr_epi64::<2>(v0, v0)),
            );
            let w1_base = _mm512_or_si512(
                _mm512_srlv_epi64(
                    _mm512_permutex2var_epi64(v0, high_right_idx, v1),
                    high_right_shift,
                ),
                _mm512_sllv_epi64(
                    _mm512_permutex2var_epi64(v0, high_left_idx, v1),
                    high_left_shift,
                ),
            );
            let w1 = _mm512_mask_or_epi64(w1_base, 0x08, w1_base, _mm512_slli_epi64::<60>(v1));
            let mut tail = MaybeUninit::<[Limb; 13]>::uninit();
            let tail_ptr = tail.as_mut_ptr().cast::<Limb>();
            _mm512_storeu_si512(tail_ptr.cast(), w0);
            _mm512_storeu_si512(tail_ptr.add(5).cast(), w1);
            copy_nonoverlapping(tail_ptr, dst, rem);
        }
    }
    debug_assert_eq!(carry, 0, "normalized product must fit out_len limbs");
}

#[expect(
    clippy::inline_always,
    reason = "Vector overflow check skips serial carry propagation on >99.9999999% of blocks without GPR crossings"
)]
#[inline(always)]
unsafe fn normalize_16_vecs(
    acc: *const Limb,
    carry: &mut Limb,
    mask52: __m512i,
) -> (__m512i, __m512i) {
    // SAFETY: caller provides AVX-512F, 16 initialized pre-reduced digits at `acc`
    // (each `<= 2^52 + 224`), and `*carry <= 1`, so `slot + c < 2^53 << 2^64`.
    unsafe {
        let mut v0 = _mm512_loadu_si512(acc.cast());
        let mut v1 = _mm512_loadu_si512(acc.add(8).cast());
        let overflow_mask = _mm512_cmpgt_epu64_mask(_mm512_or_si512(v0, v1), mask52);
        if *carry != 0 || overflow_mask != 0 {
            let mut d = MaybeUninit::<[Limb; 16]>::uninit();
            let d_ptr = d.as_mut_ptr().cast::<Limb>();
            _mm512_storeu_si512(d_ptr.cast(), v0);
            _mm512_storeu_si512(d_ptr.add(8).cast(), v1);
            let mut c = *carry;
            for index in 0..16 {
                let sum = (*d_ptr.add(index)).unchecked_add(c);
                *d_ptr.add(index) = sum & MASK_52;
                c = sum >> 52;
            }
            *carry = c;
            v0 = _mm512_loadu_si512(d_ptr.cast());
            v1 = _mm512_loadu_si512(d_ptr.add(8).cast());
        }
        (v0, v1)
    }
}

//! ASCII digit validation, recursive split boundaries, and chunk reconstruction tests.

use core::iter::repeat_n;

use alloc::{string::String, vec, vec::Vec};

use core_anafis::LIMB_BITS;
use proptest::{
    collection,
    prelude::{ProptestConfig, any},
    test_runner::TestRunner,
};

use crate::{
    convert::{Convert, RadixParameters, RadixParseStatus},
    scratch::{LimbSink, ScratchBuffer},
    tests::TestMulDispatch,
};

use super::dispatch::{add_vecs, max_for_bits, mul_vecs, pow_limb, sub_vecs};

fn assert_digit_accumulation(radix: u32, raw: &[u8]) {
    let mut expected = vec![];
    let base = vec![usize::try_from(radix).expect("small radix")];
    let mut bytes = Vec::new();
    for (index, byte) in raw.iter().enumerate() {
        let digit = byte.rem_euclid(u8::try_from(radix).expect("small radix"));
        let encoded = Convert::byte_from_digit(digit);
        bytes.push(if index.is_multiple_of(2) {
            encoded.to_ascii_uppercase()
        } else {
            encoded
        });
        let digit_vec = if digit == 0 {
            vec![]
        } else {
            vec![usize::from(digit)]
        };
        expected = add_vecs(&mul_vecs(&expected, &base), &digit_vec);
    }
    let trimmed = {
        let first_nz = bytes.iter().position(|&b| b != b'0').unwrap_or(bytes.len());
        bytes.get(first_nz..).unwrap_or(&[])
    };
    let mut out = ScratchBuffer::new();
    assert_eq!(
        Convert::parse_radix_into::<TestMulDispatch>(trimmed, radix, &mut out),
        RadixParseStatus::Parsed
    );
    assert_eq!(out.as_slice(), expected.as_slice());

    if !radix.is_power_of_two() && !bytes.is_empty() {
        for leaf in [1, 2, 3, 4, 8, 16, 32, 64] {
            for recursive in [false, true] {
                assert!(Convert::parse_non_power_of_two_into::<TestMulDispatch>(
                    &bytes, radix, recursive, leaf, &mut out
                ));
                assert_eq!(out.as_slice(), expected.as_slice());
            }
        }
    }
    for position in [
        0,
        bytes.len().div_euclid(2),
        bytes.len().checked_sub(1).expect("nonempty digits"),
    ] {
        let mut invalid = bytes.clone();
        *invalid.get_mut(position).expect("candidate position") = b'!';
        let invalid_trimmed = {
            let first_nz = invalid
                .iter()
                .position(|&b| b != b'0')
                .unwrap_or(invalid.len());
            invalid.get(first_nz..).unwrap_or(&[])
        };
        assert_eq!(
            Convert::parse_radix_into::<TestMulDispatch>(invalid_trimmed, radix, &mut out),
            RadixParseStatus::InvalidDigit
        );
        if !radix.is_power_of_two() {
            for recursive in [false, true] {
                assert!(
                    !Convert::parse_non_power_of_two_into::<TestMulDispatch>(
                        &invalid, radix, recursive, 4, &mut out
                    ),
                    "both parsing tiers reject every invalid digit"
                );
            }
        }
    }
}

#[test]
fn parsing_matches_digit_accumulation_and_rejects_invalid_input() {
    let mut out = ScratchBuffer::new();
    for radix in 2_u32..=36 {
        assert_digit_accumulation(radix, b"019azAZ");
        out.copy_from_limbs(&[1, 2, 3]);
        assert_eq!(
            Convert::parse_radix_into::<TestMulDispatch>(b"", radix, &mut out),
            RadixParseStatus::Parsed
        );
        assert!(out.is_empty());
        for input in ["+1", " 1", "1 ", "1_0", "\u{e9}", "1\u{0}"] {
            assert_eq!(
                Convert::parse_radix_into::<TestMulDispatch>(input.as_bytes(), radix, &mut out),
                RadixParseStatus::InvalidDigit
            );
        }
    }
    let strategy = (
        2_u32..=36,
        collection::vec(any::<u8>(), 1..=if cfg!(miri) { 8 } else { 256 }),
    );
    TestRunner::new(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 32 }))
        .run(&strategy, |(radix, bytes)| {
            assert_digit_accumulation(radix, &bytes);
            Ok(())
        })
        .expect("parsing accumulation property");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Configured parsing crossovers process hundreds of chunks in every radix; bounded validation runs under Miri"
)]
fn parsing_covers_inline_and_dispatch_crossovers() {
    let mut out = ScratchBuffer::new();
    for radix in 2_u32..=36 {
        for bits in [
            1,
            LIMB_BITS,
            LIMB_BITS.checked_mul(4).expect("inline width"),
        ] {
            let expected = max_for_bits(bits);
            let encoded = Convert::format_radix_string::<TestMulDispatch>(&expected, radix)
                .expect("valid radix");
            assert_eq!(
                Convert::parse_radix_into::<TestMulDispatch>(encoded.as_bytes(), radix, &mut out),
                RadixParseStatus::Parsed
            );
            assert_eq!(out.as_slice(), expected.as_slice());
        }
        let parameters = RadixParameters::for_limb(radix);
        let (entry, leaf) = if radix.is_power_of_two() {
            (3_usize, 1_usize)
        } else {
            Convert::parsing_thresholds::<TestMulDispatch>(radix)
        };
        let crossover = parameters
            .max_digits
            .checked_mul(entry.checked_sub(1).expect("positive threshold"))
            .expect("bounded threshold");
        let leaf_digits = parameters
            .max_digits
            .checked_mul(leaf)
            .expect("bounded leaf");
        let lengths = [
            1,
            LIMB_BITS,
            leaf_digits.checked_sub(1).expect("positive width"),
            leaf_digits,
            leaf_digits.checked_add(1).expect("bounded width"),
            crossover.checked_sub(1).expect("positive threshold"),
            crossover,
            crossover.checked_add(1).expect("bounded threshold"),
            crossover
                .checked_mul(2)
                .and_then(|width| width.checked_add(1))
                .expect("bounded threshold"),
        ];
        let maximum = char::from(Convert::byte_from_digit(
            u8::try_from(radix.checked_sub(1).expect("positive radix")).expect("digit"),
        ));
        for length in lengths {
            let digits: String = repeat_n(maximum, length).collect();
            let expected = sub_vecs(
                &pow_limb(
                    usize::try_from(radix).expect("radix fits Limb"),
                    u32::try_from(length).expect("test exponent"),
                ),
                &[1],
            );
            assert_eq!(
                Convert::parse_radix_into::<TestMulDispatch>(digits.as_bytes(), radix, &mut out),
                RadixParseStatus::Parsed
            );
            assert_eq!(out.as_slice(), expected.as_slice());

            let mut invalid = digits.into_bytes();
            invalid.extend_from_slice("\u{e9}".as_bytes());
            assert_eq!(
                Convert::parse_radix_into::<TestMulDispatch>(&invalid, radix, &mut out),
                RadixParseStatus::InvalidDigit,
                "complete input must be validated"
            );
        }
    }
}

#[test]
fn recursive_products_initialize_compressed_powers_and_sparse_prefixes() {
    let chunks: &[usize] = if cfg!(miri) {
        &[7, 8, 9]
    } else {
        &[
            7, 11, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
        ]
    };
    let mut out = ScratchBuffer::new();
    for radix in 3_u32..=36 {
        if radix.is_power_of_two() {
            continue;
        }
        let parameters = RadixParameters::for_limb(radix);
        let base_limb = usize::try_from(radix).expect("small radix");
        let maximum = Convert::byte_from_digit(
            u8::try_from(radix.checked_sub(1).expect("positive radix")).expect("one digit"),
        );
        for &count in chunks {
            let width = count
                .checked_mul(parameters.max_digits)
                .expect("bounded input");
            let exponent = u32::try_from(width).expect("bounded exponent");
            let mut bytes = vec![maximum; width];
            let dense = sub_vecs(&pow_limb(base_limb, exponent), &[1]);
            let sparse = add_vecs(
                &pow_limb(base_limb, exponent.checked_sub(1).expect("nonempty input")),
                &[1],
            );
            for expected in [dense, sparse] {
                for leaf in [1, 4, 16, 32, 64] {
                    assert!(
                        Convert::parse_non_power_of_two_into::<TestMulDispatch>(
                            &bytes, radix, true, leaf, &mut out
                        ),
                        "radix={radix}, chunks={count}, leaf={leaf}"
                    );
                    assert_eq!(out.as_slice(), expected.as_slice());
                }
                assert_eq!(
                    Convert::parse_radix_into::<TestMulDispatch>(&bytes, radix, &mut out),
                    RadixParseStatus::Parsed
                );
                assert_eq!(out.as_slice(), expected.as_slice());
                bytes.fill(b'0');
                *bytes.first_mut().expect("nonempty input") = b'1';
                *bytes.last_mut().expect("nonempty input") = b'1';
            }
        }
    }
}

#[test]
fn hex_swar_validates_every_byte_at_every_lane_and_roundtrips_mixed_case() {
    let mut out = ScratchBuffer::new();
    // Mixed digit/letter neighbors across every 8-byte boundary (catches any cross-lane borrow/carry).
    let mixed = b"a0f9A0F90a9f0A9F1b2C3d4E5f60789aBcDeF0123456789abCdEf";
    assert_eq!(
        Convert::parse_radix_into::<TestMulDispatch>(mixed, 16, &mut out),
        RadixParseStatus::Parsed
    );
    let formatted =
        Convert::format_radix_string::<TestMulDispatch>(out.as_slice(), 16).expect("valid radix");
    assert_eq!(
        formatted,
        "a0f9a0f90a9f0a9f1b2c3d4e5f60789abcdef0123456789abcdef"
    );

    // Exhaustively test every byte 0..=255 at every lane position in a 17-byte hex string
    // (1 head byte + 16 SWAR body bytes) against both `'a'` and `'0'` neighbors.
    for fill in *b"a09F" {
        let mut buf = [fill; 17];
        buf[0] = b'1';
        for pos in 1..buf.len() {
            for byte in 0_u8..=u8::MAX {
                *buf.get_mut(pos).expect("bounded lane") = byte;
                let expected_valid = byte.is_ascii_hexdigit();
                let status = Convert::parse_radix_into::<TestMulDispatch>(&buf, 16, &mut out);
                assert_eq!(
                    status == RadixParseStatus::Parsed,
                    expected_valid,
                    "fill={fill:#x}, pos={pos}, byte={byte:#x}"
                );
            }
            *buf.get_mut(pos).expect("bounded lane") = fill;
        }
    }
}

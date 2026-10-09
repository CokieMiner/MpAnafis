//! Radix formatting domains, finite digit windows, and reusable writer state.

use core::fmt::{Error, Write};

use alloc::{
    format,
    string::{String, ToString},
    vec,
};

use core_anafis::LIMB_BITS;
use proptest::{
    collection,
    prelude::{ProptestConfig, any},
    test_runner::TestRunner,
};

use crate::{
    convert::{Convert, FormatCache, RadixParameters, RadixParseStatus},
    scratch::ScratchBuffer,
    tests::TestMulDispatch,
};

use super::dispatch::{
    add_vecs, from_le_bytes, max_for_bits, mul_vecs, pow_limb, power_of_two, sub_vecs, to_u128,
};

struct RejectingWriter {
    remaining: usize,
    accepted: String,
}

impl Write for RejectingWriter {
    fn write_str(&mut self, text: &str) -> Result<(), Error> {
        if self.remaining == 0 {
            return Err(Error);
        }
        self.remaining = self.remaining.checked_sub(1).expect("available write");
        self.accepted.push_str(text);
        Ok(())
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Combines exhaustive power-of-two boundary sweeps and randomized all-radix round-trip property checks"
)]
fn formatted_digits_cover_native_values_and_partial_binary_windows() {
    let mut parsed = ScratchBuffer::new();
    for bits in 1_usize
        ..=LIMB_BITS
            .checked_mul(5)
            .and_then(|width| width.checked_add(1))
            .expect("bounded width")
    {
        for (radix, digit_bits) in [(2_u32, 1_usize), (4, 2), (8, 3), (16, 4), (32, 5)] {
            let width = bits.div_ceil(digit_bits);
            let top_bits = bits
                .checked_sub(1)
                .expect("positive width")
                .rem_euclid(digit_bits)
                .checked_add(1)
                .expect("one digit");
            let maximum_digit = char::from(Convert::byte_from_digit(
                u8::try_from((1_usize << top_bits).checked_sub(1).expect("positive mask"))
                    .expect("one digit"),
            ));
            let sparse_digit = char::from(Convert::byte_from_digit(
                u8::try_from(1_usize << top_bits.checked_sub(1).expect("positive top width"))
                    .expect("one digit"),
            ));
            let lower = char::from(Convert::byte_from_digit(
                u8::try_from(radix.checked_sub(1).expect("positive radix")).expect("one digit"),
            ));
            let suffix = width.checked_sub(1).expect("positive digit count");
            for (value, expected) in [
                (
                    max_for_bits(bits),
                    format!("{maximum_digit}{}", lower.to_string().repeat(suffix)),
                ),
                (
                    power_of_two(bits.checked_sub(1).expect("positive width")),
                    format!("{sparse_digit}{}", "0".repeat(suffix)),
                ),
            ] {
                assert_eq!(
                    Convert::format_radix_string::<TestMulDispatch>(&value, radix)
                        .expect("valid radix"),
                    expected
                );
                let mut written = String::new();
                Convert::format_radix_writer::<TestMulDispatch, String>(
                    &value,
                    radix,
                    &mut written,
                )
                .expect("String writer is infallible");
                assert_eq!(written, expected);
                assert_eq!(
                    Convert::parse_radix_into::<TestMulDispatch>(
                        expected.as_bytes(),
                        radix,
                        &mut parsed
                    ),
                    RadixParseStatus::Parsed
                );
                assert_eq!(parsed.as_slice(), value.as_slice());
            }
        }
    }

    let strategy = (
        collection::vec(any::<u8>(), 0..=if cfg!(miri) { 24 } else { 2048 }),
        2_u32..=36,
    );
    TestRunner::new(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 32 }))
        .run(&strategy, |(bytes, radix)| {
            let value = from_le_bytes(&bytes);
            let digits = Convert::format_radix_string::<TestMulDispatch>(&value, radix)
                .expect("valid radix");
            assert!(
                !digits.is_empty(),
                "formatting always emits at least one digit"
            );
            assert!(
                digits == "0" || !digits.starts_with('0'),
                "only canonical zero starts with zero"
            );
            let significant = digits.trim_start_matches('0').as_bytes();
            let mut roundtrip = ScratchBuffer::new();
            assert_eq!(
                Convert::parse_radix_into::<TestMulDispatch>(significant, radix, &mut roundtrip),
                RadixParseStatus::Parsed
            );
            assert_eq!(roundtrip.as_slice(), value.as_slice());
            if !radix.is_power_of_two() && !value.is_empty() {
                assert_eq!(
                    Convert::format_schoolbook_string(&value, radix),
                    digits,
                    "schoolbook and dispatched formatting must agree"
                );
                let mut cache = FormatCache::new();
                assert_eq!(
                    Convert::format_recursive_string_with_cache::<TestMulDispatch>(
                        &value, radix, &mut cache
                    )
                    .expect("valid non-power-of-two radix"),
                    digits,
                    "recursive and dispatched formatting must agree"
                );
            }
            if let Some(mut native) = to_u128(&value) {
                let mut reference = vec![];
                loop {
                    reference.push(Convert::byte_from_digit(
                        u8::try_from(
                            native
                                .checked_rem(u128::from(radix))
                                .expect("positive radix"),
                        )
                        .expect("one digit"),
                    ));
                    native = native
                        .checked_div(u128::from(radix))
                        .expect("positive radix");
                    if native == 0 {
                        break;
                    }
                }
                reference.reverse();
                assert_eq!(digits.as_bytes(), reference);
            }
            Ok(())
        })
        .expect("radix formatting property");
}

#[test]
fn recursive_cache_preserves_padding_across_growth_shrinkage_and_writer_errors() {
    let mut cache = FormatCache::new();
    let one = vec![1_usize];
    for radix in 3_u32..=36 {
        if radix.is_power_of_two() {
            continue;
        }
        let parameters = RadixParameters::for_limb(radix);
        let maximum = char::from(Convert::byte_from_digit(
            u8::try_from(radix.checked_sub(1).expect("positive radix")).expect("one digit"),
        ));
        let mut cases = vec![
            (vec![], String::from("0")),
            (one.clone(), String::from("1")),
        ];
        for blocks in [1_u32, 2, 4, 8, 16] {
            let width = parameters
                .max_digits
                .checked_mul(usize::try_from(blocks).expect("small exponent"))
                .expect("bounded output");
            let power = pow_limb(parameters.max_power, blocks);
            cases.extend([
                (sub_vecs(&power, &one), maximum.to_string().repeat(width)),
                (power.clone(), format!("1{}", "0".repeat(width))),
                (
                    add_vecs(&power, &one),
                    format!(
                        "1{}1",
                        "0".repeat(width.checked_sub(1).expect("positive width"))
                    ),
                ),
            ]);
        }
        for (value, expected) in cases.iter().chain(cases.iter().rev()).chain(cases.iter()) {
            let mut output = String::new();
            Convert::format_recursive_writer_with_cache::<TestMulDispatch, String>(
                value,
                radix,
                &mut output,
                &mut cache,
            )
            .expect("String writes are infallible");
            assert_eq!(&output, expected, "radix={radix}");
        }
        let value = sub_vecs(
            &mul_vecs(&[parameters.max_power], &[parameters.max_power]),
            &one,
        );
        let mut writer = RejectingWriter {
            remaining: 1,
            accepted: String::new(),
        };
        assert!(
            Convert::format_recursive_writer_with_cache::<TestMulDispatch, RejectingWriter>(
                &value,
                radix,
                &mut writer,
                &mut cache
            )
            .is_err(),
            "writer errors propagate"
        );
        assert_eq!(
            writer.accepted,
            maximum.to_string().repeat(parameters.max_digits)
        );
        let mut output = String::new();
        Convert::format_recursive_writer_with_cache::<TestMulDispatch, String>(
            &value,
            radix,
            &mut output,
            &mut cache,
        )
        .expect("the cache remains reusable after failure");
        assert_eq!(
            output,
            maximum.to_string().repeat(
                parameters
                    .max_digits
                    .checked_mul(2)
                    .expect("bounded output")
            )
        );
    }
    let mut dummy = String::new();
    for bad_radix in [0, 1, 37, u32::MAX] {
        assert!(
            Convert::format_radix_writer::<TestMulDispatch, String>(&[1], bad_radix, &mut dummy)
                .is_err()
        );
        assert!(Convert::format_radix_string::<TestMulDispatch>(&[1], bad_radix).is_none());
    }
}

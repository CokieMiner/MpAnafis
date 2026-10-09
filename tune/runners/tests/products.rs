//! Direct cyclic product runners compared with independent public residues.

use mp_anafis::MpUint;

use crate::{CyclicProductAlgorithm, CyclicProductRunner};

use super::strategies::integer;

#[test]
fn cyclic_strategies_compute_the_same_modulus_for_balanced_and_uneven_inputs() {
    for width in [
        1_usize, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 512, 513, 3_072,
        3_073, 3_074,
    ] {
        if cfg!(miri) && width > 2 {
            continue;
        }
        for right_width in [width, width.div_ceil(2)] {
            let left = vec![usize::MAX; width];
            let right = vec![usize::MAX - 2; right_width];
            let product = integer(&left) * integer(&right);
            let mut runner = CyclicProductRunner::new(&left, &right, width);
            for _ in 0..2 {
                for algorithm in [
                    CyclicProductAlgorithm::Full,
                    CyclicProductAlgorithm::Cyclic,
                    CyclicProductAlgorithm::Production,
                ] {
                    let result = runner.run(algorithm);
                    let modulus = integer(&vec![usize::MAX; result.len()]);
                    assert_eq!(integer(result) % &modulus, &product % &modulus);
                    assert!(modulus > MpUint::from(0_u8));
                }
            }
        }
    }
}

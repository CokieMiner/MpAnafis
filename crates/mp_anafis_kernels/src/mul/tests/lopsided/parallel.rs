//! Native worker budgets and sequential scratch fallback.

use core::num::NonZeroUsize;

use alloc::{vec, vec::Vec};

use core_anafis::{Budgeted, Limb};
use rayon::ThreadPoolBuilder;

use crate::mul::{Lopsided, Schoolbook, tests::TestMulDispatch};

#[test]
#[cfg_attr(miri, ignore = "Rayon worker pools require native thread execution")]
fn worker_budgets_preserve_products_with_full_or_sequential_workspace() {
    let smaller_len = 32_usize;
    let larger_len = 333_usize;
    let block = NonZeroUsize::new(smaller_len).expect("nonempty block");
    let left: Vec<Limb> = (0..larger_len)
        .map(|index| index.wrapping_mul(37).wrapping_add(1))
        .collect();
    let right = vec![Limb::MAX; smaller_len];
    let width = larger_len
        .checked_add(smaller_len)
        .expect("test product fits");
    let mut expected = vec![0; width];
    Schoolbook::mul(&mut expected, &left, &right);
    for workers in [1, 2, 3, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("test pool");
        pool.install(|| {
            Budgeted::resolve(|executor| {
                for regions in [1, workers] {
                    let scratch_len = Lopsided::mul_scratch_len::<TestMulDispatch>(
                        larger_len,
                        smaller_len,
                        block,
                        regions,
                    )
                    .expect("parallel test workspace fits");
                    let mut scratch = vec![Limb::MAX; scratch_len];
                    let mut output = vec![Limb::MAX; width.checked_add(3).expect("guards fit")];
                    for _ in 0..2 {
                        scratch.fill(Limb::MAX);
                        Lopsided::mul::<TestMulDispatch, _>(
                            &mut output,
                            &left,
                            &right,
                            &mut scratch,
                            block,
                            executor,
                        );
                        let (product, guards) = output.split_at(width);
                        assert_eq!(product, expected, "workers {workers}, regions {regions}");
                        assert_eq!(guards, &[Limb::MAX; 3]);
                    }
                }
            });
        });
    }
}

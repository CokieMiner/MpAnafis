//! Budgeted executor selection for prepared tuning runners.

use core::num::NonZeroUsize;

#[cfg(not(feature = "rayon"))]
use core_anafis::Sequential;
#[cfg(feature = "rayon")]
use core_anafis::{Budgeted, Rayon};

/// Executes `action` with the active Rayon pool bounded to `budget`.
///
/// Prepared transform plans use the supplied budget for scratch partitioning.
/// Resolving this adapter does not initialize a worker pool.
#[cfg(feature = "rayon")]
pub fn with_budgeted_executor<R>(
    budget: NonZeroUsize,
    action: impl FnOnce(&Budgeted<'static, Rayon>) -> R,
) -> R {
    static RAYON: Rayon = Rayon::new();
    let resolved = Budgeted::new(&RAYON, budget);
    action(&resolved)
}

/// Executes `action` sequentially when Rayon is not compiled in.
///
/// The sequential backend reports one worker regardless of the requested
/// budget. Prepared plans validate that reported width during construction.
#[cfg(not(feature = "rayon"))]
pub fn with_budgeted_executor<R>(
    _budget: NonZeroUsize,
    action: impl FnOnce(&Sequential) -> R,
) -> R {
    action(&Sequential::new())
}

//! Blocked lopsided multiplication unit and property tests.

mod batches;
#[cfg(all(feature = "rayon", not(target_pointer_width = "16")))]
mod parallel;
mod products;
mod sizing;

//! Reusable scratch limb buffers and bucketed thread-local pools.

mod arena;
#[cfg(feature = "std")]
mod bucket;
mod sink;

#[cfg(feature = "std")]
use bucket::{BucketSlot, MAX_PER_BUCKET};

pub use arena::ScratchBuffer;
pub use sink::LimbSink;

#[cfg(test)]
mod tests;

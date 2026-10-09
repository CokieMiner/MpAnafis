//! Shared limb-arithmetic test oracles and edge-case patterns.

mod cases;
mod dispatch;
mod oracle;

pub use cases::row_patterns;
pub use dispatch::TestMulDispatch;
pub use oracle::Oracle;

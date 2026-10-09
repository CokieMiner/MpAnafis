//! Pure slice-based radix formatting and parsing kernels (radices `2..=36`).

mod decimal;
mod digits;
mod dispatch;
mod format;
mod parse;
mod radix;
mod reconstruct;
mod recursive;

pub use dispatch::{Convert, ConvertDispatch, RadixParseStatus};
pub use radix::RadixParameters;
pub use recursive::FormatCache;

#[cfg(test)]
mod tests;

//! Arbitrary-precision signed and unsigned integer arithmetic.
//!
//! [`MpInt`] represents integers over $\mathbb{Z}$; [`MpUint`] represents
//! non-negative integers. Both use native pointer-width limbs, store up to four
//! limbs inline, and use heap storage for larger magnitudes. Values carry bounded
//! or unlimited precision in both `std` and `no_std` environments.
#![doc = include_str!("../../../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod error;
mod int;

pub use error::{
    MpError, ParseMpIntError, ParseMpIntErrorKind, ParseMpUintError, ParseMpUintErrorKind,
};
pub use int::{
    AmbientPrecision, BoundedPrecision, DebugVerbose, MpInt, MpUint, Precision, PrecisionContext,
};

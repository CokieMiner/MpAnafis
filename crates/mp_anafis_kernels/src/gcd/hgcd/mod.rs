//! Subquadratic Möller-Schönhage half-GCD frames, 2x2 transition matrices,
//! and pooled recursive workspace.

use super::{Gcd, GcdDispatch};

mod driver;
mod frame;
mod linear;
mod matrix;
mod product;
mod seed;
mod update;
mod workspace;

pub use frame::HgcdFrame;
pub use matrix::HgcdMatrix;
pub use workspace::{HgcdFramePool, HgcdLocals, HgcdWorkspace};

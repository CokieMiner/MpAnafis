//! Register-only and multi-precision Jacobi symbol evaluation through
//! Möller's two-bit quotient state machine.

use super::{Gcd, GcdDispatch, HgcdFramePool, HgcdWorkspace};

mod registers;
mod symbol;
mod table;

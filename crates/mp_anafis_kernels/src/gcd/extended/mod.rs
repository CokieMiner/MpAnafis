//! Extended Euclidean reduction, Bézout reconstruction, and modular inversion
//! over unsigned limb slices.

use super::{Gcd, GcdDispatch, HgcdMatrix, HgcdWorkspace};

mod bezout;
mod euclid;
mod reconstruct;

//! Divide-and-conquer and reciprocal division tiers.

use super::{
    CompleteDivisionMode, DivDispatch, DivScratch, Division, NEWTON_REFINEMENT_QUOTIENT_RATIO,
    NEWTON_SMALL_QUOTIENT_BLOCK_RATIO, PreparedDivisor, QuotientAccuracy, QuotientOnly,
    RemainderCertificate, RemainderOnly, TruncatedPrefix,
};

mod approximate;
mod burnikel;
mod guarded;
mod newton;

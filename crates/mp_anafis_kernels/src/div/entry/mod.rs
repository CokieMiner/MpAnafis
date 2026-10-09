//! Division entry dispatch, exact division, and divisibility predicates.

use super::{
    CompleteDivisionMode, DIVISION_BASECASE_QUOTIENT_MAX_LIMBS, DIVISION_STACK_LIMBS,
    DIVISION_TRUNCATION_RATIO, DivDispatch, DivScratch, Division, DivisionAttempt,
    QuotientAndRemainder, QuotientOnly, RemainderCertificate, RemainderOnly, TruncatedPrefix,
};

mod dispatch;
mod divisibility;
mod exact;
mod normalized;
mod quotient;

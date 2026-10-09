//! Primality classification, prime searches, screening certificates, and witnesses.

use super::{
    InternalMpUint, MpDispatch, ODD_COMPOSITE, Primality, TRIAL_PRIME_LIMIT, TRIAL_SCREEN,
    baillie_psw::strong_lucas_selfridge, search::SIEVE_PRIMES,
};

mod native;
mod search;
mod tables;
mod witnesses;

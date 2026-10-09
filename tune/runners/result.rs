//! Owned canonical limb output returned by tuning runners.

use core_anafis::Limb;
use mp_anafis_kernels::ScratchBuffer;

/// Canonical limb sequence returned by a tuning runner.
#[derive(Debug)]
#[non_exhaustive]
pub struct TuningResult(ScratchBuffer);

impl TuningResult {
    /// Wraps a runner's canonical scratch output.
    #[must_use]
    pub const fn new(value: ScratchBuffer) -> Self {
        Self(value)
    }

    /// Copies a limb slice with trailing zero limbs removed.
    #[must_use]
    pub fn trim_limbs(limbs: &[Limb]) -> Vec<Limb> {
        let end = limbs
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |index| index.saturating_add(1));
        limbs.get(..end).unwrap_or(&[]).to_vec()
    }
}

impl PartialEq for TuningResult {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_slice() == other.0.as_slice()
    }
}

impl Eq for TuningResult {}

impl AsRef<[Limb]> for TuningResult {
    fn as_ref(&self) -> &[Limb] {
        &self.0
    }
}

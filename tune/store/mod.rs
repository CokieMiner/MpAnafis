//! Workspace context identity, run reports, and atomic profile publication.

use super::{Platform, TuningProfile};

mod context;
mod profile;
mod report;

pub use context::MeasurementContext;
pub use profile::ProfileWriter;
pub use report::ReportStore;

#[cfg(test)]
mod tests;

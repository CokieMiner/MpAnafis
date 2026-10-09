//! Tuning runner contracts through the exported facade and public integer API.

mod division;
mod formatting;
mod gcd;
mod low_product;
mod modular;
mod multiplication;
mod parsing;
#[cfg(not(target_pointer_width = "16"))]
mod products;
mod squaring;
mod strategies;
mod tier;

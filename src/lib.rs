#![forbid(unsafe_code)]
#![deny(clippy::all)]

pub mod compare;
pub mod config;
pub mod detector;
pub mod error;
pub mod json_emit;
pub mod json_parse;
pub mod rope;
pub mod sink;
pub mod spectral;
pub mod sweep;
pub mod table_emit;

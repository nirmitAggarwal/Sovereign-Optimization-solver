//! # Sovereign I/O
//!
//! File I/O for standard optimization formats:
//! - **MPS** (Mathematical Programming System): the industry standard
//! - **LP** format: Gurobi/CPLEX style

pub mod mps;
pub mod lp;

pub use mps::{parse_mps, parse_mps_buffer};
pub use lp::{parse_lp, parse_lp_reader};

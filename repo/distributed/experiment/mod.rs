//! Experiment module for running distributed proving experiments
//! 
//! This module provides reusable experiment infrastructure that can be used
//! both in tests (cargo test) and in deployment mode (cargo run --bin zkml-master).

pub mod config;
pub mod result;
pub mod suite_config;
pub mod utils;
pub mod run;
pub mod worker_detection;
pub mod input_utils;

pub use config::ExperimentConfig;
pub use result::ExperimentOutput;
pub use suite_config::{SuiteConfig, SuiteMeta, ExperimentItem, ModelSpec, DistSpec, ResolvedRun, ClusterSpec, WorkerEndpointSpec};
pub use utils::wait_for_workers_registered;
pub use run::{run_performance_experiment, run_equivalence_experiment, run_malicious_experiment};
pub use worker_detection::detect_worker_config;
pub use input_utils::{shape_product, external_input_len, padded_input_len, validate_input_length, generate_dummy_input_f32};
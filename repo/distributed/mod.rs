pub mod config;
pub mod connection;
pub mod experiment;  // Experiment module for reusable test infrastructure
pub mod logging;
pub mod master;
pub mod message;  // Merged prove_data into message
pub mod proving;
pub mod task;
pub mod worker;
// Merged into layer_proving.rs
pub mod layer_proving;
pub mod debug;
pub mod types;  // Type system enforces separation of worker_id / node_id
pub mod metrics;  // Metrics collection module (data structures defined, instrumentation to be added)
pub mod memory;  // Memory measurement utilities

// prove_distributed.rs removed, functionality merged into master.rs prove_distributed method

pub use config::DistributedConfig;
pub use master::Master;
pub use worker::Worker;

#[cfg(all(test, feature = "extended_tests"))]
mod test_distributed_proving;  // Unified distributed proving test file, merges all tests (including serialization, parameter tests, etc.)

// Commented out: test_dense_activation_distributed_v2.rs file does not exist
// #[cfg(test)]
// mod test_dense_activation_distributed_v2;  // Kept, contains v2 test with special verification logic

#[cfg(all(test, feature = "extended_tests"))]
mod test_validation;  // Validation helper module (not a test, helper functions)

// Deleted: test_simple_cnn.rs
// #[cfg(test)]
// mod test_simple_cnn;  // Simple CNN models (1.7MB - 26.6MB)

// Deleted: test_vgg_like.rs
// #[cfg(test)]
// mod test_vgg_like;  // VGG-like models (0.97MB - 4.81MB)

// Skipped: VGG Rust implementation has shape calculation issues
// #[cfg(test)]
// mod test_vgg_rust;  // VGG-like models built in Rust (bypassing ONNX bug)

// Deleted: test_valid_vgg.rs - LeNet tests moved to test_distributed_proving.rs
// #[cfg(test)]
// mod test_valid_vgg;  // Valid-VGG model (all conv padding=0) with local + distributed prove + verify

#[cfg(all(test, feature = "extended_tests"))]
mod test_comparison;  // Local vs distributed comparison test

#[cfg(all(test, feature = "extended_tests"))]
mod test_security;  // Security behavioral tests for malicious worker scenarios

#[cfg(all(test, feature = "extended_tests"))]
mod test_local_vs_distributed_equivalence;  // Test: Same model same input - local vs distributed proof verification

#[cfg(all(test, feature = "extended_tests"))]
mod test_worker_compute;  // Test: Worker real computation with heartbeat verification

#[cfg(test)]
mod test_utils;  // Test utilities for distributed system tests (used by smoke tests, keep always available)

#[cfg(test)]
mod test_smoke;  // 🔥 Core smoke tests: quick validation after changes

#[cfg(test)]
mod test_smoke_worker_detection;  // Worker auto-detection tests

#[cfg(test)]
mod test_smoke_input_length;  // Input length validation smoke tests (防止 shape [784] vs data.len() 1024 panic)

#[cfg(test)]
mod test_model_pipeline;  // Model pipeline tests: load → inference → quantize → local prove+verify → distributed prove+verify → equivalence

// Deleted: test_vgg_models.rs
// #[cfg(test)]
// mod test_vgg_models;


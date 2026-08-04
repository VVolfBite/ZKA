//! Utility functions for distributed experiments (non-test)
//! 
//! These utilities are used by both test code and production binaries.

use crate::distributed::master::Master;
use anyhow::Result;
use tokio::time::Duration;

/// Wait for Workers to register with Master
/// 
/// This is a production utility (not test-only) used by zkml-master
/// to wait for workers to connect before starting experiments.
pub async fn wait_for_workers_registered(
    master: &Master,
    expected_count: usize,
    max_retries: usize,
) -> Result<()> {
    use tracing::{info, warn};
    
    let mut retries = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        
        if registered_count >= expected_count {
            info!("[MASTER] All {} workers registered", registered_count);
            return Ok(());
        }
        
        retries += 1;
        if retries >= max_retries {
            return Err(anyhow::anyhow!(
                "Timeout waiting for workers: expected {}, got {}",
                expected_count,
                registered_count
            ));
        }
        
        if retries % 4 == 0 {
            info!("[MASTER] Waiting for workers... (retry {}/{}, registered: {}/{})", 
                retries, max_retries, registered_count, expected_count);
        }
    }
}

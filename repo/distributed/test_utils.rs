/// Test utilities for distributed system tests
/// 
/// This module provides reusable helper functions for setting up and managing
/// master/worker test environments.

use crate::distributed::{
    config::{MasterConfig, WorkerConfig},
    master::Master,
    worker::Worker,
};
use crate::{Context, Element, quantization::TensorFielder};
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::net::SocketAddr;
use std::time::Duration;
use tokio::time::sleep;

type F = GoldilocksExt2;

/// Start Master for testing
pub async fn start_master(
    master_config: MasterConfig,
) -> Result<(Master, tokio::task::JoinHandle<()>)> {
    let master = Master::new(master_config.clone());
    let master_for_start = master.clone_for_connection();
    let master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        let _ = m.start().await;
    });
    
    tokio::time::sleep(Duration::from_millis(2000)).await;
    
    Ok((master, master_handle))
}

/// Start Workers for testing
pub async fn start_workers(
    workers_config: &[WorkerConfig],
) -> Result<Vec<tokio::task::JoinHandle<()>>> {
    let mut worker_handles = vec![];
    
    for worker_config in workers_config {
        let worker_config = worker_config.clone();
        let handle = tokio::spawn(async move {
            let mut worker = Worker::new(worker_config.clone());
            let _ = worker.start().await;
        });
        worker_handles.push(handle);
    }
    
    tokio::time::sleep(Duration::from_millis(1000)).await;
    Ok(worker_handles)
}

/// Wait for Workers to register with Master
pub async fn wait_for_workers_registered(
    master: &Master,
    expected_count: usize,
    max_retries: usize,
) -> Result<()> {
    let mut retries = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        
        if registered_count >= expected_count {
            println!("[TEST-UTILS] [OK] All {} workers registered", registered_count);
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
    }
}

/// Verify proof
pub fn verify_proof(
    ctx: Context<F>,
    proof: crate::Proof<F>,
    input_tensor: &crate::tensor::Tensor<Element>,
    final_output: &crate::tensor::Tensor<Element>,
) -> Result<()> {
    use crate::IO;
    
    let input_fields = TensorFielder::to_fields(input_tensor.clone());
    let output_fields = TensorFielder::to_fields(final_output.clone());
    let io = IO::new(input_fields, output_fields);
    let mut verify_transcript = crate::default_transcript::<F>();
    
    crate::verify(ctx, proof, io, &mut verify_transcript)?;
    
    println!("[TEST-UTILS] [OK] Proof verification successful!");
    Ok(())
}

/// Cleanup test resources (abort master and worker tasks)
pub async fn cleanup_test_resources(
    master_handle: tokio::task::JoinHandle<()>,
    worker_handles: Vec<tokio::task::JoinHandle<()>>,
) {
    println!("[TEST-UTILS] Cleaning up test resources...");
    master_handle.abort();
    for handle in worker_handles {
        handle.abort();
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
}

/// Port allocation pool constants
const PORT_POOL_START: u16 = 43111;
const PORT_POOL_END: u16 = 43250;

/// Try to bind to a specific port (returns true if successful)
fn try_bind(port: u16) -> bool {
    use std::net::TcpListener;
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Allocate ports with preference for pool ports
/// 
/// Strategy:
/// 1. First, try to allocate from PORT_POOL_START to PORT_POOL_END
/// 2. If not enough ports in pool, use random ports (bind to 127.0.0.1:0)
/// 3. Returns a vector of n ports (no duplicates)
pub fn allocate_ports_prefer_pool(n: usize) -> Vec<u16> {
    let mut ports = Vec::new();
    
    // Step 1: Try to allocate from pool
    for port in PORT_POOL_START..=PORT_POOL_END {
        if ports.len() >= n {
            break;
        }
        if try_bind(port) {
            ports.push(port);
        }
    }
    
    // Step 2: If not enough, use random ports
    while ports.len() < n {
        if let Ok(port) = get_available_port() {
            // Avoid duplicates
            if !ports.contains(&port) {
                ports.push(port);
            }
        }
    }
    
    ports
}

/// Get an available port by binding to 127.0.0.1:0
pub fn get_available_port() -> Result<u16> {
    use std::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    Ok(addr.port())
}

/// Create master config with available port or from environment variable
/// 
/// Uses allocate_ports_prefer_pool if base_port is 0 (auto-allocate)
pub fn create_master_config(base_port: u16) -> Result<MasterConfig> {
    let port = if let Ok(port_str) = std::env::var("MASTER_PORT") {
        port_str.parse().unwrap_or_else(|_| {
            if base_port == 0 {
                allocate_ports_prefer_pool(1)[0]
            } else {
                base_port
            }
        })
    } else if base_port == 0 {
        allocate_ports_prefer_pool(1)[0]
    } else {
        base_port
    };
    
    Ok(MasterConfig {
        bind_address: format!("127.0.0.1:{}", port).parse()?,
    })
}

/// Create worker configs with available ports or from environment variable
/// 
/// Uses allocate_ports_prefer_pool if base_port is 0 (auto-allocate)
pub fn create_worker_configs(
    num_workers: usize,
    master_address: SocketAddr,
    base_port: u16,
) -> Result<Vec<WorkerConfig>> {
    use crate::distributed::config::WorkerRole;
    
    // If base_port is 0, auto-allocate all ports
    let ports = if base_port == 0 {
        allocate_ports_prefer_pool(num_workers)
    } else {
        // Try to use sequential ports from base_port, fallback to pool if needed
        let mut ports = Vec::new();
        for i in 0..num_workers {
            let preferred_port = base_port + 1 + i as u16;
            if try_bind(preferred_port) {
                ports.push(preferred_port);
            } else {
                // Fallback to pool allocation
                let pool_ports = allocate_ports_prefer_pool(num_workers - ports.len());
                ports.extend(pool_ports);
                break;
            }
        }
        ports
    };
    
    let mut configs = Vec::new();
    for (i, port) in ports.iter().enumerate().take(num_workers) {
        let port = if let Ok(port_str) = std::env::var(&format!("WORKER_{}_PORT", i)) {
            port_str.parse().unwrap_or(*port)
        } else {
            *port
        };
        
        configs.push(WorkerConfig {
            worker_id: None,
            bind_address: format!("127.0.0.1:{}", port).parse()?,
            master_address,
            node_ids: vec![],
            role: WorkerRole::Normal,
        });
    }
    
    Ok(configs)
}

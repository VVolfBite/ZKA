//! Worker auto-detection logic for zkml-worker
//! 
//! This module provides functions to automatically identify which worker
//! configuration in suite.yaml matches the current machine.

use crate::distributed::experiment::{SuiteConfig, WorkerEndpointSpec};
use anyhow::{Result, Context};
use std::net::{IpAddr, SocketAddr};
use std::collections::HashSet;

/// Detect which worker configuration matches this machine
/// 
/// Priority:
/// 1. ZKML_WORKER_ID environment variable
/// 2. ZKML_BIND_ADDR or ZKML_WORKER_BIND environment variable
/// 3. Auto-detect by matching local IP addresses or hostname
pub fn detect_worker_config(suite: &SuiteConfig) -> Result<&WorkerEndpointSpec> {
    let cluster = suite.cluster.as_ref()
        .ok_or_else(|| anyhow::anyhow!("cluster config is required for worker auto-detection"))?;
    
    if cluster.workers.is_empty() {
        return Err(anyhow::anyhow!("cluster.workers is empty"));
    }
    
    // Priority 1: ZKML_WORKER_ID
    if let Ok(worker_id_str) = std::env::var("ZKML_WORKER_ID") {
        let worker_id = worker_id_str.parse::<u64>()
            .map_err(|e| anyhow::anyhow!("Invalid ZKML_WORKER_ID '{}': {}", worker_id_str, e))?;
        
        let worker = cluster.workers.iter()
            .find(|w| w.worker_id == worker_id)
            .ok_or_else(|| {
                let available_ids: Vec<u64> = cluster.workers.iter().map(|w| w.worker_id).collect();
                anyhow::anyhow!(
                    "Worker ID {} (from ZKML_WORKER_ID) not found in cluster.workers. Available IDs: {:?}",
                    worker_id, available_ids
                )
            })?;
        
        return Ok(worker);
    }
    
    // Priority 2: ZKML_BIND_ADDR or ZKML_WORKER_BIND
    if let Ok(bind_addr_str) = std::env::var("ZKML_BIND_ADDR")
        .or_else(|_| std::env::var("ZKML_WORKER_BIND")) {
        
        let bind_addr: SocketAddr = bind_addr_str.parse()
            .map_err(|e| anyhow::anyhow!("Invalid ZKML_BIND_ADDR '{}': {}", bind_addr_str, e))?;
        
        let matching_workers: Vec<&WorkerEndpointSpec> = cluster.workers.iter()
            .filter(|w| {
                if let Ok(worker_bind) = w.bind.parse::<SocketAddr>() {
                    worker_bind.ip() == bind_addr.ip() && worker_bind.port() == bind_addr.port()
                } else {
                    false
                }
            })
            .collect();
        
        if matching_workers.is_empty() {
            let available_binds: Vec<&String> = cluster.workers.iter().map(|w| &w.bind).collect();
            return Err(anyhow::anyhow!(
                "No worker found with bind address '{}' (from ZKML_BIND_ADDR). Available bind addresses: {:?}",
                bind_addr_str, available_binds
            ));
        }
        
        if matching_workers.len() > 1 {
            let worker_ids: Vec<u64> = matching_workers.iter().map(|w| w.worker_id).collect();
            return Err(anyhow::anyhow!(
                "Multiple workers match bind address '{}': worker_ids {:?}. Please set ZKML_WORKER_ID to disambiguate.",
                bind_addr_str, worker_ids
            ));
        }
        
        return Ok(matching_workers[0]);
    }
    
    // Priority 3: Auto-detect by IP addresses or hostname
    let local_ips = get_local_ip_addresses()?;
    let hostname = get_hostname()?;
    
    let mut matching_workers = Vec::new();
    
    for worker in &cluster.workers {
        let mut matches = false;
        
        // Check bind IP matches local IPs
        if let Ok(worker_bind) = worker.bind.parse::<SocketAddr>() {
            if local_ips.contains(&worker_bind.ip()) {
                matches = true;
            }
        }
        
        // Check host field matches hostname
        if let Some(ref worker_host) = worker.host {
            if worker_host == &hostname || local_ips.iter().any(|ip| ip.to_string() == *worker_host) {
                matches = true;
            }
        }
        
        if matches {
            matching_workers.push(worker);
        }
    }
    
    if matching_workers.is_empty() {
        let available_binds: Vec<&String> = cluster.workers.iter().map(|w| &w.bind).collect();
        let available_hosts: Vec<Option<&String>> = cluster.workers.iter().map(|w| w.host.as_ref()).collect();
        return Err(anyhow::anyhow!(
            "No worker configuration matches this machine.\n\
            Local IP addresses: {:?}\n\
            Hostname: {}\n\
            Available workers:\n  bind addresses: {:?}\n  hosts: {:?}\n\
            Please set ZKML_WORKER_ID or ZKML_BIND_ADDR environment variable.",
            local_ips, hostname, available_binds, available_hosts
        ));
    }
    
    if matching_workers.len() > 1 {
        let worker_ids: Vec<u64> = matching_workers.iter().map(|w| w.worker_id).collect();
        let worker_binds: Vec<&String> = matching_workers.iter().map(|w| &w.bind).collect();
        return Err(anyhow::anyhow!(
            "Multiple workers match this machine: worker_ids {:?}, bind addresses {:?}.\n\
            Please set ZKML_WORKER_ID environment variable to disambiguate.",
            worker_ids, worker_binds
        ));
    }
    
    Ok(matching_workers[0])
}

/// Get local IPv4 addresses
fn get_local_ip_addresses() -> Result<HashSet<IpAddr>> {
    use std::net::UdpSocket;
    
    let mut ips = HashSet::new();
    
    // Add loopback first
    ips.insert(IpAddr::from([127, 0, 0, 1]));
    
    // Try to bind to 0.0.0.0 to get local IPs
    // This is a fallback method
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
        if let Ok(addr) = socket.local_addr() {
            if addr.ip().is_ipv4() {
                ips.insert(addr.ip());
            }
        }
    }
    
    // Get all network interfaces (platform-specific)
    #[cfg(unix)]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("hostname").arg("-I").output() {
            if let Ok(output_str) = String::from_utf8(output.stdout) {
                for ip_str in output_str.split_whitespace() {
                    if let Ok(ip) = ip_str.parse::<IpAddr>() {
                        if ip.is_ipv4() {
                            ips.insert(ip);
                        }
                    }
                }
            }
        }
    }
    
    #[cfg(windows)]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("ipconfig").output() {
            if let Ok(output_str) = String::from_utf8(output.stdout) {
                for line in output_str.lines() {
                    if line.contains("IPv4") || line.contains("IP Address") {
                        let parts: Vec<&str> = line.split(':').collect();
                        if parts.len() >= 2 {
                            let ip_str = parts[1].trim();
                            if let Ok(ip) = ip_str.parse::<IpAddr>() {
                                if ip.is_ipv4() && !ip.is_loopback() {
                                    ips.insert(ip);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    // Add loopback
    ips.insert(IpAddr::from([127, 0, 0, 1]));
    
    if ips.is_empty() {
        return Err(anyhow::anyhow!("Failed to detect local IP addresses"));
    }
    
    Ok(ips)
}

/// Get hostname
fn get_hostname() -> Result<String> {
    use std::process::Command;
    
    #[cfg(unix)]
    {
        if let Ok(output) = Command::new("hostname").output() {
            if let Ok(hostname) = String::from_utf8(output.stdout) {
                return Ok(hostname.trim().to_string());
            }
        }
    }
    
    #[cfg(windows)]
    {
        if let Ok(output) = Command::new("hostname").output() {
            if let Ok(hostname) = String::from_utf8(output.stdout) {
                return Ok(hostname.trim().to_string());
            }
        }
    }
    
    // Fallback to environment variable
    if let Ok(hostname) = std::env::var("COMPUTERNAME") {
        return Ok(hostname);
    }
    
    if let Ok(hostname) = std::env::var("HOSTNAME") {
        return Ok(hostname);
    }
    
    Err(anyhow::anyhow!("Failed to get hostname"))
}

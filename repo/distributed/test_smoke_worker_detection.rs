//! Smoke test for worker auto-detection logic
//! 
//! This test verifies that worker auto-detection works correctly
//! without requiring actual network connections.

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use crate::distributed::experiment::SuiteConfig;
    use std::fs;
    use std::path::PathBuf;
    
    fn create_temp_suite_file(content: &str) -> Result<PathBuf> {
        let temp_dir = std::env::temp_dir();
        let suite_path = temp_dir.join(format!("zkml_test_suite_{}.yaml", std::process::id()));
        fs::write(&suite_path, content)?;
        Ok(suite_path)
    }
    
    #[test]
    fn test_worker_auto_detect_by_bind_addr() -> Result<()> {
        // Clean up any existing environment variables first (test isolation)
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_BIND");
        
        // Create a temporary suite.yaml file
        let suite_path = create_temp_suite_file(r#"
version: 1
suite:
  name: "test"
  output_dir: "outputs"
  run_tag: "test"
  repeat: 1
  seed: 42
cluster:
  master_bind: "0.0.0.0:6000"
  workers:
    - worker_id: 1
      role: "Normal"
      bind: "127.0.0.1:6001"
      master: "127.0.0.1:6000"
experiments: []
"#)?;
        
        // Load suite config
        let suite = SuiteConfig::from_file(&suite_path)?;
        
        // Set environment variable to match worker
        std::env::set_var("ZKML_BIND_ADDR", "127.0.0.1:6001");
        
        // Test auto-detection
        let detected_worker = crate::distributed::experiment::detect_worker_config(&suite)?;
        
        // Verify correct worker was detected
        assert_eq!(detected_worker.worker_id, 1);
        assert_eq!(detected_worker.role, "Normal");
        assert_eq!(detected_worker.bind, "127.0.0.1:6001");
        
        // Cleanup
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_WORKER_BIND");
        let _ = fs::remove_file(&suite_path);
        
        Ok(())
    }
    
    #[test]
    fn test_worker_auto_detect_by_worker_id() -> Result<()> {
        // Clean up any existing environment variables first (test isolation)
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_BIND");
        
        // Create a temporary suite.yaml file with multiple workers
        let suite_path = create_temp_suite_file(r#"
version: 1
suite:
  name: "test"
  output_dir: "outputs"
  run_tag: "test"
  repeat: 1
  seed: 42
cluster:
  master_bind: "0.0.0.0:6000"
  workers:
    - worker_id: 1
      role: "Normal"
      bind: "127.0.0.1:6001"
      master: "127.0.0.1:6000"
    - worker_id: 2
      role: "Abnormal"
      bind: "127.0.0.1:6002"
      master: "127.0.0.1:6000"
experiments: []
"#)?;
        
        // Load suite config
        let suite = SuiteConfig::from_file(&suite_path)?;
        
        // Set environment variable to match worker by ID
        std::env::set_var("ZKML_WORKER_ID", "2");
        
        // Test auto-detection
        let detected_worker = crate::distributed::experiment::detect_worker_config(&suite)?;
        
        // Verify correct worker was detected
        assert_eq!(detected_worker.worker_id, 2);
        assert_eq!(detected_worker.role, "Abnormal");
        
        // Cleanup
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_BIND");
        let _ = fs::remove_file(&suite_path);
        
        Ok(())
    }
    
    #[test]
    fn test_worker_auto_detect_no_match() -> Result<()> {
        // Clean up any existing environment variables first (test isolation)
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_BIND");
        
        // Create a temporary suite.yaml file
        // Use a non-localhost IP to prevent auto-detection fallback (Priority 3) from matching
        let suite_path = create_temp_suite_file(r#"
version: 1
suite:
  name: "test"
  output_dir: "outputs"
  run_tag: "test"
  repeat: 1
  seed: 42
cluster:
  master_bind: "0.0.0.0:6000"
  workers:
    - worker_id: 1
      role: "Normal"
      bind: "10.0.0.100:6001"
      master: "10.0.0.100:6000"
experiments: []
"#)?;
        
        // Load suite config
        let suite = SuiteConfig::from_file(&suite_path)?;
        
        // Set environment variable that doesn't match any worker
        // Use a different IP (not 10.0.0.100) to ensure no match
        std::env::set_var("ZKML_BIND_ADDR", "10.0.0.200:9999");
        
        // Test auto-detection (should fail)
        // Priority 1: ZKML_WORKER_ID - not set
        // Priority 2: ZKML_BIND_ADDR - set but doesn't match (10.0.0.200:9999 vs 10.0.0.100:6001)
        // Priority 3: Auto-detect - should also fail because 10.0.0.100 is not a local IP
        let result = crate::distributed::experiment::detect_worker_config(&suite);
        assert!(result.is_err(), "Should fail when no worker matches. Error: {:?}", result);
        
        // Cleanup
        std::env::remove_var("ZKML_BIND_ADDR");
        std::env::remove_var("ZKML_WORKER_ID");
        std::env::remove_var("ZKML_WORKER_BIND");
        let _ = fs::remove_file(&suite_path);
        
        Ok(())
    }
}

use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::io::Write;
use tracing_subscriber::{
    fmt,
    layer::SubscriberExt,
    util::SubscriberInitExt,
    EnvFilter,
};

/// Global log initialization lock, ensures tracing subscriber is only initialized once
static LOG_INIT: OnceLock<()> = OnceLock::new();

/// Initialize logging system, write logs to file
/// This function is idempotent: multiple calls will only initialize tracing subscriber once
pub fn init_logging(node_type: &str, node_id: Option<u64>) -> Result<PathBuf> {
    eprintln!("[DEBUG] init_logging: Starting for node_type={}, node_id={:?}", node_type, node_id);
    
    // Ensure logs directory exists
    eprintln!("[DEBUG] init_logging: Getting logs directory...");
    let logs_dir = match get_logs_dir() {
        Ok(dir) => {
            eprintln!("[DEBUG] init_logging: Logs dir = {}", dir.display());
            dir
        }
        Err(e) => {
            eprintln!("[ERROR] init_logging: Failed to get logs dir: {}", e);
            return Err(e);
        }
    };
    
    eprintln!("[DEBUG] init_logging: Creating logs directory if not exists...");
    match std::fs::create_dir_all(&logs_dir) {
        Ok(_) => eprintln!("[DEBUG] init_logging: Logs directory ready"),
        Err(e) => {
            eprintln!("[ERROR] init_logging: Failed to create logs dir: {}", e);
            return Err(e.into());
        }
    }

    // Generate log file name
    eprintln!("[DEBUG] init_logging: Generating log file name...");
    let log_file = match node_type {
        "master" => {
            let file = logs_dir.join("master.log");
            eprintln!("[DEBUG] init_logging: Master log file = {}", file.display());
            file
        }
        "worker" => {
            let id = node_id.ok_or_else(|| {
                let err = anyhow::anyhow!("Worker node_id is required");
                eprintln!("[ERROR] init_logging: {}", err);
                err
            })?;
            let file = logs_dir.join(format!("worker-{}.log", id));
            eprintln!("[DEBUG] init_logging: Worker log file = {}", file.display());
            file
        }
        _ => {
            let err = anyhow::anyhow!("Unknown node type: {}", node_type);
            eprintln!("[ERROR] init_logging: {}", err);
            return Err(err);
        }
    };

    // Create file appender
    eprintln!("[DEBUG] init_logging: Opening log file...");
    let file = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file)
    {
        Ok(f) => {
            eprintln!("[DEBUG] init_logging: Log file opened successfully");
            f
        }
        Err(e) => {
            eprintln!("[ERROR] init_logging: Failed to open log file: {}", e);
            eprintln!("[ERROR] init_logging: Log file path: {}", log_file.display());
            return Err(e.into());
        }
    };

    // Configure log format
    eprintln!("[DEBUG] init_logging: Configuring log layers...");
    let file_layer = fmt::layer()
        .with_writer(file)
        .with_ansi(false)
        .with_target(false)
        .with_thread_ids(false)
        .with_thread_names(false);

    let stdout_layer = fmt::layer()
        .with_writer(std::io::stdout)
        .with_ansi(true)
        .with_target(false);

    // Set log level
    eprintln!("[DEBUG] init_logging: Setting up log filter...");
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info"));
    eprintln!("[DEBUG] init_logging: Log filter configured");

    // Use OnceLock to ensure tracing subscriber is only initialized once
    LOG_INIT.get_or_init(|| {
        // Initialize subscriber (use try_init instead of init to avoid duplicate initialization panic)
        eprintln!("[DEBUG] init_logging: Initializing tracing subscriber...");
        let result = tracing_subscriber::registry()
            .with(filter)
            .with(file_layer)
            .with(stdout_layer)
            .try_init();
        
        match result {
            Ok(_) => {
                eprintln!("[DEBUG] init_logging: Tracing subscriber initialized successfully");
            }
            Err(e) => {
                // If already initialized, this is normal, only print warning
                eprintln!("[WARN] init_logging: Tracing subscriber already initialized: {}", e);
            }
        }
    });

    eprintln!("[DEBUG] init_logging: Completed successfully, log file = {}", log_file.display());
    Ok(log_file)
}

/// Worker log writer
/// Used to write Worker logs to separate files in test environment
pub struct WorkerLogWriter {
    file: Arc<Mutex<std::fs::File>>,
    node_id: u64,
}

impl WorkerLogWriter {
    pub fn new(node_id: u64) -> Result<Self> {
        let logs_dir = get_logs_dir()?;
        let log_file = logs_dir.join(format!("worker-{}.log", node_id));
        
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file)?;
        
        Ok(Self {
            file: Arc::new(Mutex::new(file)),
            node_id,
        })
    }
    
    pub fn write(&self, message: &str) -> Result<()> {
        let mut file = self.file.lock().unwrap();
        writeln!(file, "{}", message)?;
        file.flush()?;
        Ok(())
    }
    
    pub fn node_id(&self) -> u64 {
        self.node_id
    }
}

impl Write for WorkerLogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut file = self.file.lock().unwrap();
        file.write(buf)
    }
    
    fn flush(&mut self) -> std::io::Result<()> {
        let mut file = self.file.lock().unwrap();
        file.flush()
    }
}

/// Get logs directory path
pub fn get_logs_dir() -> Result<PathBuf> {
    // Priority 1: Check ZKML_LOG_DIR environment variable (highest priority override)
    if let Ok(log_dir) = std::env::var("ZKML_LOG_DIR") {
        if !log_dir.is_empty() {
            eprintln!("[DEBUG] Using ZKML_LOG_DIR: {}", log_dir);
            let path = PathBuf::from(log_dir);
            // Create directory if it doesn't exist
            if let Err(e) = std::fs::create_dir_all(&path) {
                eprintln!("[WARN] Failed to create ZKML_LOG_DIR: {}", e);
            }
            return Ok(path);
        }
    }
    
    // Priority 2: Get project root directory (zkml directory)
    let project_root = match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(dir) => {
            eprintln!("[DEBUG] Using CARGO_MANIFEST_DIR: {}", dir);
            PathBuf::from(dir)
        }
        Err(_) => {
            // If CARGO_MANIFEST_DIR is not set (e.g., when running compiled executable),
            // try to infer project root from executable location
            eprintln!("[DEBUG] CARGO_MANIFEST_DIR not set, inferring from executable location");
            let current_exe = std::env::current_exe()
                .map_err(|e| anyhow::anyhow!("Failed to get current executable path: {}", e))?;
            eprintln!("[DEBUG] Current exe: {:?}", current_exe);
            
            // Try to find project root by looking for Cargo.toml
            let mut path = current_exe.parent()
                .ok_or_else(|| anyhow::anyhow!("Cannot get executable directory"))?
                .to_path_buf();
            
            // Walk up the directory tree to find Cargo.toml
            loop {
                if path.join("Cargo.toml").exists() {
                    eprintln!("[DEBUG] Found project root: {}", path.display());
                    break;
                }
                if let Some(parent) = path.parent() {
                    path = parent.to_path_buf();
                } else {
                    // If we can't find Cargo.toml, use executable directory
                    eprintln!("[WARN] Could not find Cargo.toml, using executable directory: {}", path.display());
                    break;
                }
            }
            path
        }
    };
    let logs_dir = project_root.join("logs");
    eprintln!("[DEBUG] Logs directory: {}", logs_dir.display());
    Ok(logs_dir)
}

/// Cleanup logs directory
/// On Windows, if files are in use (e.g., master.log is still open), deletion will fail
/// In this case, only print warning, don't return error, to avoid test failure
pub fn cleanup_logs() -> Result<()> {
    eprintln!("[DEBUG] cleanup_logs: Starting...");
    let logs_dir = get_logs_dir()?;
    eprintln!("[DEBUG] cleanup_logs: Logs dir = {}", logs_dir.display());
    
    if logs_dir.exists() {
        eprintln!("[DEBUG] cleanup_logs: Logs dir exists, attempting to clean old log files...");
        
        // Try to delete old log files instead of entire directory
        // This avoids issues from deleting files that are in use
        if let Ok(entries) = std::fs::read_dir(&logs_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("log") {
                    match std::fs::remove_file(&path) {
                        Ok(_) => {
                            eprintln!("[DEBUG] cleanup_logs: Removed {}", path.display());
                        }
                        Err(e) => {
                            // On Windows, file may be locked, only warn don't fail
                            eprintln!("[WARN] cleanup_logs: Failed to remove {}: {} (file may be in use)", path.display(), e);
                        }
                    }
                }
            }
        }
    } else {
        eprintln!("[DEBUG] cleanup_logs: Logs dir does not exist");
    }
    
    eprintln!("[DEBUG] cleanup_logs: Ensuring logs dir exists...");
    match std::fs::create_dir_all(&logs_dir) {
        Ok(_) => {
            eprintln!("[DEBUG] cleanup_logs: Logs directory ready");
            Ok(())
        }
        Err(e) => {
            eprintln!("[WARN] cleanup_logs: Failed to create logs dir: {} (continuing anyway)", e);
            // Even if creation fails, return Ok to avoid test failure
            Ok(())
        }
    }
}

/// Close previous node processes (excluding current process)
pub fn kill_previous_nodes() -> Result<()> {
    eprintln!("[DEBUG] kill_previous_nodes: Starting...");
    
    // Use catch_unwind to catch panic
    let result = std::panic::catch_unwind(|| {
        // Get current process ID to avoid killing self
        let current_pid = std::process::id();
        eprintln!("[DEBUG] kill_previous_nodes: Current PID = {}", current_pid);
        
        #[cfg(windows)]
        {
            eprintln!("[DEBUG] kill_previous_nodes: Windows platform detected");
            
            // Windows: Use tasklist and taskkill, exclude current process
            // First find all zkml-master.exe processes (excluding current process)
            eprintln!("[DEBUG] kill_previous_nodes: Finding other zkml-master.exe processes...");
            match std::process::Command::new("tasklist")
                .args(&["/FI", "IMAGENAME eq zkml-master.exe", "/FO", "CSV", "/NH"])
                .output()
            {
                Ok(output) => {
                    let output_str = String::from_utf8_lossy(&output.stdout);
                    eprintln!("[DEBUG] kill_previous_nodes: tasklist output: {}", output_str);
                    
                    // Parse output, find PIDs that are not current process
                    for line in output_str.lines() {
                        let fields: Vec<&str> = line.split(',').collect();
                        if fields.len() >= 2 {
                            // CSV format: "ProcessName","PID",...
                            let pid_str = fields[1].trim_matches('"');
                            if let Ok(pid) = pid_str.parse::<u32>() {
                                if pid != current_pid {
                                    eprintln!("[DEBUG] kill_previous_nodes: Killing master process PID {}", pid);
                                    match std::process::Command::new("taskkill")
                                        .args(&["/F", "/PID", &pid.to_string()])
                                        .output()
                                    {
                                        Ok(kill_output) => {
                                            eprintln!("[DEBUG] kill_previous_nodes: taskkill result: {:?}", kill_output.status.code());
                                        }
                                        Err(e) => {
                                            eprintln!("[WARNING] kill_previous_nodes: Failed to kill PID {}: {}", pid, e);
                                        }
                                    }
                                } else {
                                    eprintln!("[DEBUG] kill_previous_nodes: Skipping current process PID {}", pid);
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[WARNING] kill_previous_nodes: Failed to list master processes: {}", e);
                    eprintln!("[WARNING] kill_previous_nodes: Error details: {:?}", e);
                }
            }
            
            // Find all zkml-worker.exe processes
            eprintln!("[DEBUG] kill_previous_nodes: Finding zkml-worker.exe processes...");
            match std::process::Command::new("tasklist")
                .args(&["/FI", "IMAGENAME eq zkml-worker.exe", "/FO", "CSV", "/NH"])
                .output()
            {
                Ok(output) => {
                    let output_str = String::from_utf8_lossy(&output.stdout);
                    eprintln!("[DEBUG] kill_previous_nodes: tasklist worker output: {}", output_str);
                    
                    for line in output_str.lines() {
                        let fields: Vec<&str> = line.split(',').collect();
                        if fields.len() >= 2 {
                            let pid_str = fields[1].trim_matches('"');
                            if let Ok(pid) = pid_str.parse::<u32>() {
                                eprintln!("[DEBUG] kill_previous_nodes: Killing worker process PID {}", pid);
                                match std::process::Command::new("taskkill")
                                    .args(&["/F", "/PID", &pid.to_string()])
                                    .output()
                                {
                                    Ok(kill_output) => {
                                        eprintln!("[DEBUG] kill_previous_nodes: taskkill worker result: {:?}", kill_output.status.code());
                                    }
                                    Err(e) => {
                                        eprintln!("[WARNING] kill_previous_nodes: Failed to kill worker PID {}: {}", pid, e);
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[WARNING] kill_previous_nodes: Failed to list worker processes: {}", e);
                    eprintln!("[WARNING] kill_previous_nodes: Error details: {:?}", e);
                }
            }
        }

        #[cfg(not(windows))]
        {
            eprintln!("[DEBUG] kill_previous_nodes: Linux/Unix platform detected");
            
            // Linux: Use pgrep to find processes, then kill them (excluding current process)
            // First find all zkml-master processes (excluding current process)
            eprintln!("[DEBUG] kill_previous_nodes: Finding other zkml-master processes...");
            match std::process::Command::new("pgrep")
                .args(&["-f", "zkml-master"])
                .output()
            {
                Ok(output) => {
                    let output_str = String::from_utf8_lossy(&output.stdout);
                    eprintln!("[DEBUG] kill_previous_nodes: pgrep master output: {}", output_str);
                    
                    // Parse output, find PIDs that are not current process
                    for line in output_str.lines() {
                        if let Ok(pid) = line.trim().parse::<u32>() {
                            if pid != current_pid {
                                eprintln!("[DEBUG] kill_previous_nodes: Killing master process PID {}", pid);
                                match std::process::Command::new("kill")
                                    .args(&["-9", &pid.to_string()])
                                    .output()
                                {
                                    Ok(kill_output) => {
                                        eprintln!("[DEBUG] kill_previous_nodes: kill result: {:?}", kill_output.status.code());
                                    }
                                    Err(e) => {
                                        eprintln!("[WARNING] kill_previous_nodes: Failed to kill PID {}: {}", pid, e);
                                    }
                                }
                            } else {
                                eprintln!("[DEBUG] kill_previous_nodes: Skipping current process PID {}", pid);
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[WARNING] kill_previous_nodes: Failed to list master processes: {}", e);
                }
            }
            
            // Find all zkml-worker processes
            eprintln!("[DEBUG] kill_previous_nodes: Finding zkml-worker processes...");
            match std::process::Command::new("pgrep")
                .args(&["-f", "zkml-worker"])
                .output()
            {
                Ok(output) => {
                    let output_str = String::from_utf8_lossy(&output.stdout);
                    eprintln!("[DEBUG] kill_previous_nodes: pgrep worker output: {}", output_str);
                    
                    for line in output_str.lines() {
                        if let Ok(pid) = line.trim().parse::<u32>() {
                            eprintln!("[DEBUG] kill_previous_nodes: Killing worker process PID {}", pid);
                            match std::process::Command::new("kill")
                                .args(&["-9", &pid.to_string()])
                                .output()
                            {
                                Ok(kill_output) => {
                                    eprintln!("[DEBUG] kill_previous_nodes: kill worker result: {:?}", kill_output.status.code());
                                }
                                Err(e) => {
                                    eprintln!("[WARNING] kill_previous_nodes: Failed to kill worker PID {}: {}", pid, e);
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[WARNING] kill_previous_nodes: Failed to list worker processes: {}", e);
                }
            }
        }

        eprintln!("[DEBUG] kill_previous_nodes: Completed");
        Ok::<(), anyhow::Error>(())
    });

    match result {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => {
            eprintln!("[ERROR] kill_previous_nodes: Error occurred: {}", e);
            Err(e)
        }
        Err(panic) => {
            eprintln!("[PANIC] kill_previous_nodes: Panic occurred!");
            if let Some(s) = panic.downcast_ref::<&str>() {
                eprintln!("[PANIC] kill_previous_nodes: {}", s);
            } else if let Some(s) = panic.downcast_ref::<String>() {
                eprintln!("[PANIC] kill_previous_nodes: {}", s);
            }
            Err(anyhow::anyhow!("Panic in kill_previous_nodes"))
        }
    }
}

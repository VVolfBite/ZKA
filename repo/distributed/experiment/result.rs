//! Experiment result structure
//! 
//! Simplified result structure that only contains file paths (log and CSV).

use anyhow::Result;
use std::path::{Path, PathBuf};

/// Experiment output (simplified: only contains file paths)
#[derive(Debug, Clone)]
pub struct ExperimentOutput {
    /// 实验是否成功
    pub success: bool,
    
    /// 错误信息（如果有）
    pub error: Option<String>,
    
    /// 日志文件路径
    pub log_file: PathBuf,
    
    /// CSV 指标文件路径
    pub csv_file: Option<PathBuf>,
    
    /// 输出目录
    pub output_dir: PathBuf,
}

impl ExperimentOutput {
    /// 创建成功的结果
    pub fn success(
        log_file: impl AsRef<Path>,
        csv_file: Option<impl AsRef<Path>>,
        output_dir: impl AsRef<Path>,
    ) -> Self {
        Self {
            success: true,
            error: None,
            log_file: log_file.as_ref().to_path_buf(),
            csv_file: csv_file.map(|p| p.as_ref().to_path_buf()),
            output_dir: output_dir.as_ref().to_path_buf(),
        }
    }
    
    /// 创建失败的结果
    pub fn failure(
        error: String,
        log_file: impl AsRef<Path>,
        output_dir: impl AsRef<Path>,
    ) -> Self {
        Self {
            success: false,
            error: Some(error),
            log_file: log_file.as_ref().to_path_buf(),
            csv_file: None,
            output_dir: output_dir.as_ref().to_path_buf(),
        }
    }
    
    /// 保存结果到输出目录
    pub fn save(&self) -> Result<()> {
        // 确保输出目录存在
        std::fs::create_dir_all(&self.output_dir)?;
        
        // 日志文件已由 logging 系统创建
        // CSV 文件由 metrics 收集器创建
        
        Ok(())
    }
    
    /// 打印结果摘要
    pub fn print_summary(&self) {
        println!("\n{}", "=".repeat(80));
        println!("实验完成");
        println!("{}", "=".repeat(80));
        println!("状态: {}", if self.success { "✓ 成功" } else { "✗ 失败" });
        if let Some(ref err) = self.error {
            println!("错误: {}", err);
        }
        println!("输出目录: {}", self.output_dir.display());
        println!("日志文件: {}", self.log_file.display());
        if let Some(ref csv) = self.csv_file {
            println!("CSV 文件: {}", csv.display());
        }
        println!("{}", "=".repeat(80));
    }
}

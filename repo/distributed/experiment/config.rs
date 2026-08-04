//! Experiment configuration
//! 
//! Supports loading configuration from YAML/JSON files or generating from experiment name.

use crate::distributed::config::{MasterConfig, WorkerConfig};
use crate::onnx_parse::ModelType;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Experiment configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentConfig {
    // 实验标识
    pub experiment_name: String,       // 实验名称（对应测试函数名）
    
    // 模型配置
    pub model_path: String,
    #[serde(with = "model_type_serde")]
    pub model_type: ModelType,         // "MLP" | "CNN"
    pub input_data: Option<Vec<f32>>,   // None = 使用默认输入
    pub input_json_path: Option<String>, // 从 JSON 读取输入
    
    // 分布式配置
    pub num_workers: usize,
    pub master_config: MasterConfig,
    pub worker_configs: Vec<WorkerConfig>,
    
    // 实验参数
    pub collect_network_bytes: Option<bool>,  // 是否统计网络字节数（可选，默认 false）
    
    // 验证配置
    pub verify_proofs: Option<bool>,          // 是否验证证明（可选，默认 true）
    
    // 注意：以下选项由具体测试决定，不在配置中：
    // - enable_malicious: 只在恶意节点测试中启用（如 test_security_malicious_node）
    //   - 默认：false（无恶意节点）
    // - malicious_node_id: 由具体测试决定
    //   - 默认：None
    // - compare_with_python: 只在需要 Python 对比的测试中启用（如 test_equivalence_with_model）
    //   - 默认：false（不与 Python 对比）
}

impl ExperimentConfig {
    /// 从 YAML/JSON 文件加载配置
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("Failed to read config file {}: {}", path.display(), e))?;
        
        // 尝试解析为 YAML 或 JSON
        let is_yaml = path.extension()
            .and_then(|s| s.to_str())
            .map(|ext| ext == "yaml" || ext == "yml")
            .unwrap_or(false);
        
        if is_yaml {
            // YAML - try to parse, but fall back to error message if serde_yaml is not available
            #[cfg(feature = "distributed")]
            {
                // Check if serde_yaml is available at runtime
                // For now, we'll just try to use it and let it fail if not available
                // In the future, we could make this a compile-time feature flag
                #[cfg(not(no_serde_yaml))]
                {
                    serde_yaml::from_str(&content)
                        .map_err(|e| anyhow::anyhow!("Failed to parse YAML config: {}", e))
                }
                #[cfg(no_serde_yaml)]
                {
                    Err(anyhow::anyhow!("YAML support not compiled in. Please use JSON format or install serde_yaml dependency."))
                }
            }
            #[cfg(not(feature = "distributed"))]
            {
                Err(anyhow::anyhow!("YAML support requires 'distributed' feature"))
            }
        } else {
            // JSON
            serde_json::from_str(&content)
                .map_err(|e| anyhow::anyhow!("Failed to parse JSON config: {}", e))
        }
    }
    
    /// 从实验名称生成默认配置
    /// 
    /// 根据实验名称（如 "test_cnn_cifar_4x_247k_params_local_vs_distributed"）
    /// 生成对应的默认配置
    pub fn from_experiment_name(name: &str) -> Result<Self> {
        // 解析实验名称，提取模型信息
        let (model_path, model_type, input_size) = if name.contains("mlp_base") || name.contains("mlp_equivalence") {
            (
                "assets/scripts/MLP/mlp_base_4layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4, // MLP default
            )
        } else if name.contains("mlp_4x") {
            (
                "assets/scripts/MLP/mlp_4x_16layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("mlp_16x") {
            (
                "assets/scripts/MLP/mlp_16x_64layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("cnn_cifar_base") {
            (
                "assets/scripts/CNN/cnn-cifar-base/model.onnx".to_string(),
                ModelType::CNN,
                3072,
            )
        } else if name.contains("cnn_cifar_4x") {
            (
                "assets/scripts/CNN/cnn-cifar-4x/model.onnx".to_string(),
                ModelType::CNN,
                3072, // CIFAR: 32*32*3
            )
        } else if name.contains("cnn_cifar_16x") {
            (
                "assets/scripts/CNN/cnn-cifar-16x/model.onnx".to_string(),
                ModelType::CNN,
                3072,
            )
        } else if name.contains("cnn_covid_base") {
            (
                "assets/scripts/covid/cnn-covid-base/model.onnx".to_string(),
                ModelType::CNN,
                150528, // COVID: 224*224*3
            )
        } else if name.contains("cnn_covid_4x") {
            (
                "assets/scripts/covid/cnn-covid-4x/model.onnx".to_string(),
                ModelType::CNN,
                150528,
            )
        } else if name.contains("cnn_covid_16x") {
            (
                "assets/scripts/covid/cnn-covid-16x/model.onnx".to_string(),
                ModelType::CNN,
                150528,
            )
        } else if name.contains("mlp_4x") && !name.contains("mlp_16x") {
            (
                "assets/scripts/MLP/mlp_4x_16layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("mlp_16x") {
            (
                "assets/scripts/MLP/mlp_16x_64layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("mlp") {
            // Default MLP (base)
            (
                "assets/scripts/MLP/mlp_base_4layers_200width/model.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("malicious") || name.contains("security") {
            // Malicious validation test - use small MLP model
            (
                "assets/scripts/MLP/mlp-iris-01.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else if name.contains("python_rust_accuracy") || name.contains("accuracy_comparison") {
            // Python-Rust accuracy comparison test - default to MLP, but can be overridden with --input-json
            (
                "assets/scripts/MLP/mlp-iris-01.onnx".to_string(),
                ModelType::MLP,
                4,
            )
        } else {
            return Err(anyhow::anyhow!("Unknown experiment name: {}", name));
        };
        
        // 生成默认输入数据
        let input_data = vec![0.5f32; input_size];
        
        // 生成默认分布式配置
        let num_workers = 3;
        let master_config = MasterConfig {
            bind_address: "127.0.0.1:6000".parse()
                .map_err(|e| anyhow::anyhow!("Failed to parse master address: {}", e))?,
        };
        
        let mut worker_configs = Vec::new();
        for i in 0..num_workers {
            let port = 7001 + i as u16;
            worker_configs.push(WorkerConfig {
                node_ids: vec![i as u64 + 1],
                worker_id: None, // Master will assign
                bind_address: format!("127.0.0.1:{}", port).parse()
                    .map_err(|e| anyhow::anyhow!("Failed to parse worker address: {}", e))?,
                master_address: master_config.bind_address,
                role: crate::distributed::config::WorkerRole::Normal,
            });
        }
        
        Ok(ExperimentConfig {
            experiment_name: name.to_string(),
            model_path,
            model_type,
            input_data: Some(input_data),
            input_json_path: None,
            num_workers,
            master_config,
            worker_configs,
            collect_network_bytes: Some(false),
            verify_proofs: Some(true),
        })
    }
    
    /// 获取输入 JSON 路径（如果配置了）
    pub fn get_input_json_path(&self) -> Option<String> {
        self.input_json_path.clone().or_else(|| {
            // 尝试从模型路径推断
            let model_dir = Path::new(&self.model_path).parent()?;
            let input_json = model_dir.join("input.json");
            if input_json.exists() {
                input_json.to_str().map(|s| s.to_string())
            } else {
                None
            }
        })
    }
    
    /// 获取输入数据
    pub fn get_input_data(&self) -> Vec<f32> {
        // 优先使用配置的输入数据
        if let Some(ref data) = self.input_data {
            return data.clone();
        }
        
        // 尝试从 JSON 文件读取
        if let Some(json_path) = self.get_input_json_path() {
            if let Ok(data) = Self::read_input_from_json(&json_path) {
                return data;
            }
        }
        
        // 使用默认输入（根据模型类型）
        let default_size = match self.model_type {
            ModelType::CNN => 3072, // CIFAR default
            ModelType::MLP => 4,    // MLP default
        };
        vec![0.5f32; default_size]
    }
    
    /// 从 JSON 文件读取输入数据
    fn read_input_from_json(path: &str) -> Result<Vec<f32>> {
        use serde_json::Value;
        
        let content = std::fs::read_to_string(path)?;
        let json: Value = serde_json::from_str(&content)?;
        
        // 尝试从 input_data 字段读取
        if let Some(input_data) = json.get("input_data") {
            if let Some(arr) = input_data.as_array() {
                if let Some(first) = arr.get(0) {
                    if let Some(sample) = first.as_array() {
                        return Ok(sample.iter()
                            .filter_map(|v| v.as_f64().map(|x| x as f32))
                            .collect());
                    }
                }
            }
        }
        
        // 尝试从 input 字段读取
        if let Some(input) = json.get("input") {
            if let Some(arr) = input.as_array() {
                return Ok(arr.iter()
                    .filter_map(|v| v.as_f64().map(|x| x as f32))
                    .collect());
            }
        }
        
        Err(anyhow::anyhow!("No input data found in JSON file"))
    }
}

// ModelType 序列化支持
mod model_type_serde {
    use crate::onnx_parse::ModelType;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(model_type: &ModelType, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let s = match model_type {
            ModelType::MLP => "MLP",
            ModelType::CNN => "CNN",
        };
        serializer.serialize_str(s)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<ModelType, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        match s.as_str() {
            "MLP" => Ok(ModelType::MLP),
            "CNN" => Ok(ModelType::CNN),
            _ => Err(serde::de::Error::custom(format!("Unknown model type: {}", s))),
        }
    }
}

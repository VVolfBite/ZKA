use std::fmt;

/// Node ID type (consistent with StepIdx in model.rs)
pub type NodeId = usize;

/// Distributed proving task
/// Represents a node proving task that needs to be handled by a Worker
/// Note: Currently does not include serialized data, only used for building and printing task summaries
pub struct ProveTask {
    /// Node ID
    pub node_id: NodeId,
    /// Description of node operation (for logging)
    pub operation_description: String,
    /// Number of Claims this node needs to prove (dependencies from subsequent layers)
    pub num_claims: usize,
    /// Layer Context type description
    pub layer_type: String,
}

impl ProveTask {
    /// Create a new proving task
    pub fn new(
        node_id: NodeId,
        operation_description: String,
        num_claims: usize,
        layer_type: String,
    ) -> Self {
        Self {
            node_id,
            operation_description,
            num_claims,
            layer_type,
        }
    }

    /// Get basic task information (for printing)
    pub fn summary(&self) -> TaskSummary {
        TaskSummary {
            node_id: self.node_id,
            operation: self.operation_description.clone(),
            num_claims: self.num_claims,
            layer_type: self.layer_type.clone(),
        }
    }
}

/// Task summary information (for printing, does not include serialized data)
#[derive(Debug, Clone)]
pub struct TaskSummary {
    pub node_id: NodeId,
    pub operation: String,
    pub num_claims: usize,
    pub layer_type: String,
}

impl fmt::Display for TaskSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Task(node_id={}, operation={}, claims={}, layer_type={})",
            self.node_id, self.operation, self.num_claims, self.layer_type
        )
    }
}

/// Task assignment information
/// Records which tasks are assigned to which Worker
#[derive(Debug, Clone)]
pub struct TaskAssignment {
    /// Worker's first node_id (as identifier)
    pub worker_id: u64,
    /// All node_ids assigned to this Worker
    pub assigned_node_ids: Vec<NodeId>,
    /// All tasks assigned to this Worker
    pub tasks: Vec<TaskSummary>,
}

impl fmt::Display for TaskAssignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Worker {} (node_ids: {:?}) assigned {} tasks:",
            self.worker_id,
            self.assigned_node_ids,
            self.tasks.len()
        )?;
        for task in &self.tasks {
            write!(f, "\n  - {}", task)?;
        }
        Ok(())
    }
}


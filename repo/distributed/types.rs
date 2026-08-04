/// Type system enforces separation: worker_id and node_id semantic isolation
/// 
/// This is an "edge sealing" modification that uses the type system to prevent future misuse.
/// Even in the first step, we must ensure that code-level does not allow deriving worker_id from node-related fields.

use serde::{Deserialize, Serialize};

/// Worker ID type (Worker node identifier)
/// 
/// Invariant: worker_id can only be assigned by Master (or fixed during testing),
/// deriving from any node-related fields is forbidden.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct WorkerId(pub u64);

impl From<u64> for WorkerId {
    fn from(id: u64) -> Self {
        WorkerId(id)
    }
}

impl From<WorkerId> for u64 {
    fn from(id: WorkerId) -> Self {
        id.0
    }
}

/// Node ID type (Model node identifier)
/// 
/// Invariant: node_id comes from model trace / ctx.steps_info,
/// assigned to Worker by Master in Phase 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u64);

impl From<u64> for NodeId {
    fn from(id: u64) -> Self {
        NodeId(id)
    }
}

impl From<NodeId> for u64 {
    fn from(id: NodeId) -> Self {
        id.0
    }
}


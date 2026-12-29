//! Process-local registry for mid-stream pipelined tool pre-executions (`ToolRegistration::stream_execute`).
//!
//! When `HarnessSettings::streaming_tool_execution` is enabled, `pi.generation` may begin executing opted-in leaf
//! tools immediately upon `ToolcallEnd` while the provider stream is still running. Results stay strictly in memory
//! until `start_tool_round` commits the assistant entry and the owning `pi.tool` task claims and settles them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pi_ai::JsonObject;
use pi_chord::AbortController;
use tokio::task::JoinHandle;

use super::api::CallState;
use super::settle::Ending;
use crate::errors::DurableError;
use crate::harness::types::ToolExecutionResult;
use crate::harness::util::lock;
use crate::ids::TaskId;

/// Settled in-memory outcome of a pipelined pre-execution, claimed once by its `pi.tool` task.
pub(crate) enum PipelinedCallOutcome {
    Rejected {
        result: ToolExecutionResult,
    },
    Executed {
        args: JsonObject,
        result: ToolExecutionResult,
        ending: Ending,
        state: Arc<CallState>,
        duration_ms: Option<u64>,
    },
    Aborted(DurableError),
}

/// One in-flight or finished pipelined call waiting to be claimed by its `pi.tool` task.
pub(crate) struct PipelinedCall {
    pub original_args: JsonObject,
    pub controller: AbortController,
    pub handle: JoinHandle<PipelinedCallOutcome>,
}

#[derive(Default)]
struct StoreState {
    calls: HashMap<(TaskId, String), PipelinedCall>,
    generations: HashMap<TaskId, AbortController>,
    reaping: Vec<JoinHandle<PipelinedCallOutcome>>,
}

/// Process-local store owned by `HarnessCore`. Never persisted; crash recovery runs normal `pi.tool` execution.
#[derive(Default)]
pub(crate) struct PipelinedToolStore {
    state: Mutex<StoreState>,
}

impl PipelinedToolStore {
    /// Register a generation's batch abort controller (replaces and aborts any previous one for the same task).
    pub fn register_generation(&self, generation: TaskId, controller: AbortController) {
        let previous = lock(&self.state).generations.insert(generation, controller);
        if let Some(previous) = previous {
            previous.abort(None);
        }
    }

    /// Insert one pre-executing tool call for `(generation, call_id)`.
    pub fn insert(&self, generation: TaskId, call_id: String, call: PipelinedCall) {
        let previous = lock(&self.state).calls.insert((generation, call_id), call);
        if let Some(previous) = previous {
            previous.controller.abort(None);
            lock(&self.state).reaping.push(previous.handle);
        }
    }

    /// Claim ownership of one pipelined tool call so its `pi.tool` task can await and settle it.
    pub fn take(&self, generation: TaskId, call_id: &str) -> Option<PipelinedCall> {
        lock(&self.state).calls.remove(&(generation, call_id.to_owned()))
    }

    /// Clear bookkeeping for a finished generation and join any unclaimed orphaned calls.
    pub async fn clear_generation(&self, generation: TaskId) {
        let orphaned: Vec<PipelinedCall> = {
            let mut state = lock(&self.state);
            state.generations.remove(&generation);
            let keys: Vec<(TaskId, String)> =
                state.calls.keys().filter(|(owner, _)| *owner == generation).cloned().collect();
            keys.into_iter().filter_map(|key| state.calls.remove(&key)).collect()
        };
        for call in &orphaned {
            call.controller.abort(None);
        }
        for call in orphaned {
            let _ = call.handle.await;
        }
    }

    /// Non-blocking abort helper used strictly by `StreamPipeliner::drop`; retains handles in `reaping` so
    /// `abort_generation`/`abort_all` always join them cleanly without orphaning tasks.
    pub fn abort_generation_now(&self, generation: TaskId) {
        let (controller, calls) = {
            let mut state = lock(&self.state);
            let controller = state.generations.remove(&generation);
            let keys: Vec<(TaskId, String)> =
                state.calls.keys().filter(|(owner, _)| *owner == generation).cloned().collect();
            let calls: Vec<PipelinedCall> = keys.into_iter().filter_map(|key| state.calls.remove(&key)).collect();
            (controller, calls)
        };
        if let Some(controller) = controller {
            controller.abort(None);
        }
        if !calls.is_empty() {
            let mut handles = Vec::with_capacity(calls.len());
            for call in calls {
                call.controller.abort(None);
                handles.push(call.handle);
            }
            lock(&self.state).reaping.extend(handles);
        }
    }

    /// Abort and join all pipelined calls belonging to `generation` (used on stream failure, fault, or generation abort).
    pub async fn abort_generation(&self, generation: TaskId) {
        let (controller, calls, finished_reap) = {
            let mut state = lock(&self.state);
            let controller = state.generations.remove(&generation);
            let keys: Vec<(TaskId, String)> =
                state.calls.keys().filter(|(owner, _)| *owner == generation).cloned().collect();
            let calls: Vec<PipelinedCall> = keys.into_iter().filter_map(|key| state.calls.remove(&key)).collect();
            let finished: Vec<JoinHandle<PipelinedCallOutcome>> = std::mem::take(&mut state.reaping);
            (controller, calls, finished)
        };
        if let Some(controller) = controller {
            controller.abort(None);
        }
        for call in &calls {
            call.controller.abort(None);
        }
        for call in calls {
            let _ = call.handle.await;
        }
        for handle in finished_reap {
            let _ = handle.await;
        }
    }

    /// Abort and join every active and reaping pipelined call (used on Harness close).
    pub async fn abort_all(&self) {
        let (controllers, calls, reaping) = {
            let mut state = lock(&self.state);
            let controllers: Vec<AbortController> = state.generations.drain().map(|(_, c)| c).collect();
            let calls: Vec<PipelinedCall> = state.calls.drain().map(|(_, c)| c).collect();
            let reaping: Vec<JoinHandle<PipelinedCallOutcome>> = std::mem::take(&mut state.reaping);
            (controllers, calls, reaping)
        };
        for controller in controllers {
            controller.abort(None);
        }
        for call in &calls {
            call.controller.abort(None);
        }
        for call in calls {
            let _ = call.handle.await;
        }
        for handle in reaping {
            let _ = handle.await;
        }
    }
}

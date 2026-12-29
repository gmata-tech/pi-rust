//! Integration tests for Larimar fork enhancements to `pi-durable`:
//! - `Conversation::compact_and_reset` (bounded handoff reset + idempotency + history preservation)
//! - `TruncatedEmptyPolicy::FailUnlessContinued` (blocks silent `StopReason::Length` empty commits)
//! - `GenerationHooks::on_stream_event` (live streaming observer)
//! - Opt-in mid-stream tool pipelining (`streaming_tool_execution` + `ToolRegistration::with_stream_execute`)

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use pi_ai::{
    AssistantMessage, AssistantMessageEvent, ContentBlock, Message, Partial, StopReason, ToolCall, UserContent,
    event_channel,
};
use pi_durable::harness::generation::{GenerationHooks, generation_task};
use pi_durable::harness::tool::{BeforeToolDecision, ToolHooks, tool_task};
use pi_durable::harness::*;
use pi_durable::storage::MemoryStorage;
use pi_durable::testing::faux::{FauxMessageOptions, RegisterFauxProviderOptions, faux_assistant_message};
use pi_durable::{SubmissionStatus, TaskOutcome};
use serde_json::json;
use tokio::sync::Notify;

use crate::support::harness_support::*;
use crate::support::models_support::WrappedModels;

#[tokio::test]
async fn compact_and_reset_bounds_active_context_and_is_idempotent() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.faux.set_responses([
        faux_assistant_message("Opened Minesweeper on the right monitor.", FauxMessageOptions::default()),
        faux_assistant_message("Clicked cell (4,4) and revealed a safe opening.", FauxMessageOptions::default()),
    ]);
    let (harness, root) = open_chat(Arc::new(MemoryStorage::new()), &setup).await;
    harness.resume().unwrap();

    // Turn 1 with a large fake image payload.
    let img_turn = SubmissionDraft::Input {
        request_id: None,
        content: UserContent::Blocks(vec![
            ContentBlock::text("Open Minesweeper on the right monitor"),
            ContentBlock::Image { data: "A".repeat(40_000), mime_type: "image/jpeg".into() },
        ]),
        when_busy: None,
        when_idle: None,
        entry: None,
    };
    let s1 = root.submit(img_turn, &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(s1.status, SubmissionStatus::Done);
    let s2 =
        root.submit(SubmissionDraft::input("Click center tile"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(s2.status, SubmissionStatus::Done);

    let before_entries = all_entries(&root).await.len();
    let handoff = root
        .compact_and_reset(CompactResetOptions::default(), &ctx())
        .await
        .unwrap()
        .expect("expected handoff summary");
    assert!(handoff.contains("Open Minesweeper"));
    assert!(handoff.contains("Click center tile"));

    // Active context is now strictly a single bounded handoff user message with zero images.
    let view = root.context(&ctx(), None).await.unwrap();
    assert_eq!(view.messages.len(), 1);
    assert!(matches!(&view.messages[0], Message::User(_)));
    let serialized = serde_json::to_string(&view.messages).unwrap();
    assert!(serialized.len() < 4_000, "active context should be tiny after reset, got {} bytes", serialized.len());
    assert!(!serialized.contains("AAAA"), "image payload must not survive reset");

    // Full history remains intact in storage (old entries + new pi.reset entry).
    let after_entries = all_entries(&root).await;
    assert_eq!(after_entries.len(), before_entries + 1);
    assert_eq!(after_entries.last().unwrap().kind, "pi.reset");

    // Calling compact_and_reset again with no new turns is a clean no-op.
    let second = root.compact_and_reset(CompactResetOptions::default(), &ctx()).await.unwrap();
    assert!(second.is_none());
    assert_eq!(all_entries(&root).await.len(), before_entries + 1);

    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn compact_and_reset_uses_model_summary_when_requested() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.faux.set_responses([
        faux_assistant_message("Done opening editor.", FauxMessageOptions::default()),
        faux_assistant_message("User opened the editor and is ready for edits.", FauxMessageOptions::default()),
    ]);
    let (harness, root) = open_chat(Arc::new(MemoryStorage::new()), &setup).await;
    harness.resume().unwrap();

    root.submit(SubmissionDraft::input("Open the editor"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    let handoff = root
        .compact_and_reset(CompactResetOptions { summarize_with_model: true, ..Default::default() }, &ctx())
        .await
        .unwrap()
        .expect("expected model summary handoff");
    assert!(handoff.contains("User opened the editor and is ready for edits."));
    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn truncated_empty_policy_fails_without_continuation_and_recovers_with_on_yield() {
    // 1. Without recovery continuation: thinking-only StopReason::Length MUST fail, never settle Done.
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.settings.lock().unwrap().truncated_empty = Some(TruncatedEmptyPolicy::FailUnlessContinued);
    let thinking_only = faux_assistant_message(
        vec![ContentBlock::Thinking {
            thinking: "Let me analyze every possible cell forever...".into(),
            thinking_signature: None,
            redacted: false,
        }],
        FauxMessageOptions { stop_reason: Some(StopReason::Length), ..Default::default() },
    );
    setup.faux.set_responses([thinking_only.clone()]);
    let (harness, root) = open_chat(Arc::new(MemoryStorage::new()), &setup).await;
    harness.resume().unwrap();
    let settled = root.submit(SubmissionDraft::input("play"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled.status, SubmissionStatus::Unanswered);
    let tasks = conversation_tasks(&harness, &root).await;
    let failed_reason = match tasks[0].state.outcome() {
        Some(TaskOutcome::Failed { error, .. }) => {
            error.detail.as_ref().and_then(|d| d.get("reason")).and_then(|r| r.as_str()).map(str::to_owned)
        }
        other => panic!("expected Failed outcome, got {other:?}"),
    };
    assert_eq!(failed_reason.as_deref(), Some("truncated_empty"));
    // Failed truncated_empty must NOT pollute conversation context with the broken empty assistant entry.
    let view = root.context(&ctx(), None).await.unwrap();
    assert!(
        !view.messages.iter().any(|m| matches!(m, Message::Assistant(_))),
        "uncontinued truncated_empty must not commit an empty assistant entry into context"
    );
    harness.close(&ctx()).await.unwrap();

    // 2. With on_yield recovery continuation: auto-recovers once and settles Done!
    let setup2 = chat_setup(RegisterFauxProviderOptions::default());
    setup2.settings.lock().unwrap().truncated_empty = Some(TruncatedEmptyPolicy::FailUnlessContinued);
    let retried = Arc::new(AtomicBool::new(false));
    let retried_hook = retried.clone();
    let hooks = GenerationHooks {
        on_yield: Some(Arc::new(move |msg, _, _| {
            let retried_hook = retried_hook.clone();
            Box::pin(async move {
                if msg.stop_reason == StopReason::Length && !retried_hook.swap(true, Ordering::SeqCst) {
                    return Ok(Some(UserContent::Text("Act now concisely.".into())));
                }
                Ok(None)
            })
        })),
        ..Default::default()
    };
    setup2.registry.install(Extension::new("recover").hook(hook(&generation_task(), hooks))).unwrap();
    setup2
        .faux
        .set_responses([thinking_only, faux_assistant_message("Recovered and acted!", FauxMessageOptions::default())]);
    let (harness2, root2) = open_chat(Arc::new(MemoryStorage::new()), &setup2).await;
    harness2.resume().unwrap();
    let settled2 = root2.submit(SubmissionDraft::input("play"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled2.status, SubmissionStatus::Done);
    assert!(retried.load(Ordering::SeqCst));
    harness2.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn on_stream_event_observes_live_deltas() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    let seen_thinking = Arc::new(AtomicUsize::new(0));
    let seen_text = Arc::new(AtomicUsize::new(0));
    let st = seen_thinking.clone();
    let sx = seen_text.clone();
    let hooks = GenerationHooks {
        on_stream_event: Some(Arc::new(move |evt| match evt {
            AssistantMessageEvent::ThinkingDelta { .. } => {
                st.fetch_add(1, Ordering::SeqCst);
            }
            AssistantMessageEvent::TextDelta { .. } => {
                sx.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        })),
        ..Default::default()
    };
    setup.registry.install(Extension::new("stream-obs").hook(hook(&generation_task(), hooks))).unwrap();
    setup.faux.set_responses([faux_assistant_message(
        vec![
            ContentBlock::Thinking {
                thinking: "Checking window focus".into(),
                thinking_signature: None,
                redacted: false,
            },
            ContentBlock::text("All set"),
        ],
        FauxMessageOptions::default(),
    )]);
    let (harness, root) = open_chat(Arc::new(MemoryStorage::new()), &setup).await;
    harness.resume().unwrap();
    let settled = root.submit(SubmissionDraft::input("check"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled.status, SubmissionStatus::Done);
    assert!(seen_thinking.load(Ordering::SeqCst) > 0, "expected live ThinkingDelta events");
    assert!(seen_text.load(Ordering::SeqCst) > 0, "expected live TextDelta events");
    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn streaming_tool_execution_runs_before_stream_done_without_duplicate() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.settings.lock().unwrap().streaming_tool_execution = Some(true);
    setup.settings.lock().unwrap().tool_execution = Some(ToolExecutionMode::Sequential);

    let tool_started = Arc::new(Notify::new());
    let exec_count = Arc::new(AtomicUsize::new(0));
    let started_ref = tool_started.clone();
    let count_ref = exec_count.clone();
    let ping_tool = define_tool(
        "fast_click",
        "Click immediately",
        json!({ "type": "object", "properties": { "x": { "type": "integer" } }, "required": ["x"] }),
        move |args, _api, _ctx| {
            let started_ref = started_ref.clone();
            let count_ref = count_ref.clone();
            async move {
                count_ref.fetch_add(1, Ordering::SeqCst);
                started_ref.notify_one();
                Ok(ToolExecutionResult::text(format!("clicked {}", args["x"])))
            }
        },
    )
    .with_replay(ToolReplay::Safe)
    .with_stream_execute(true);
    setup.registry.install(Extension::new("fast-tools").tool(ping_tool)).unwrap();

    let call_num = Arc::new(AtomicUsize::new(0));
    let barrier = tool_started.clone();
    let wrapped = WrappedModels::stream(
        setup.models.clone(),
        Arc::new(move |model| {
            let n = call_num.fetch_add(1, Ordering::SeqCst);
            let barrier = barrier.clone();
            let model = model.clone();
            let (sender, stream) = event_channel();
            tokio::spawn(async move {
                if n == 0 {
                    let call = ToolCall {
                        id: "c1".into(),
                        name: "fast_click".into(),
                        arguments: json!({ "x": 42 }).as_object().unwrap().clone(),
                        ..ToolCall::default()
                    };
                    let mut msg = AssistantMessage::empty(&model);
                    msg.content = vec![ContentBlock::ToolCall(call.clone())];
                    msg.stop_reason = StopReason::ToolUse;
                    sender.push(AssistantMessageEvent::ToolcallEnd {
                        content_index: 0,
                        tool_call: call,
                        partial: Partial::new(msg.clone()),
                    });
                    // Prove execution actually started BEFORE `Done`: block the stream until the tool runs!
                    tokio::time::timeout(Duration::from_secs(3), barrier.notified())
                        .await
                        .expect("tool should have started mid-stream upon ToolcallEnd");
                    sender.push(AssistantMessageEvent::Done { reason: StopReason::ToolUse, message: msg });
                } else {
                    let mut msg = AssistantMessage::empty(&model);
                    msg.content = vec![ContentBlock::text("Clicked 42.")];
                    msg.stop_reason = StopReason::Stop;
                    sender.push(AssistantMessageEvent::Done { reason: StopReason::Stop, message: msg });
                }
            });
            stream
        }),
    );

    let mut options = HarnessOptions::new(wrapped, setup.registry.clone());
    let settings = setup.settings.clone();
    options.settings = Some(Arc::new(move || Ok(settings.lock().unwrap().clone())));
    let harness = Harness::open(Arc::new(MemoryStorage::new()), options, &ctx()).await.unwrap();
    let root =
        harness.root(&ctx(), CreateOptions::default().with_agent(AgentChange::model(faux_model()))).await.unwrap();
    harness.resume().unwrap();

    let settled = root.submit(SubmissionDraft::input("click 42"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled.status, SubmissionStatus::Done);
    assert_eq!(exec_count.load(Ordering::SeqCst), 1, "pipelined tool must execute exactly once");
    let entries = all_entries(&root).await;
    let has_result = entries.iter().any(|e| {
        e.model.as_ref().is_some_and(|ms| {
            ms.iter().any(|m| matches!(m, Message::ToolResult(tr) if tr.tool_call_id == "c1" && !tr.is_error))
        })
    });
    assert!(has_result, "expected settled ToolResult entry for c1");
    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn streaming_tool_execution_aborts_in_flight_tool_on_stream_error() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.settings.lock().unwrap().streaming_tool_execution = Some(true);
    setup.settings.lock().unwrap().retry = Some(RetryOverrides { enabled: Some(false), ..Default::default() });

    let tool_started = Arc::new(Notify::new());
    let tool_cancelled = Arc::new(AtomicBool::new(false));
    let started_ref = tool_started.clone();
    let cancelled_ref = tool_cancelled.clone();
    let slow_tool = define_tool(
        "slow_probe",
        "Waits until cancelled",
        json!({ "type": "object", "properties": {} }),
        move |_args, _api, ctx| {
            let started_ref = started_ref.clone();
            let cancelled_ref = cancelled_ref.clone();
            async move {
                started_ref.notify_one();
                if let Some(sig) = ctx.abort_signal() {
                    sig.cancelled().await;
                    cancelled_ref.store(true, Ordering::SeqCst);
                    return Err(pi_durable::DurableError::error("aborted"));
                }
                Ok(ToolExecutionResult::text("unexpected"))
            }
        },
    )
    .with_replay(ToolReplay::Safe)
    .with_stream_execute(true);
    setup.registry.install(Extension::new("slow-tools").tool(slow_tool)).unwrap();

    let barrier = tool_started.clone();
    let wrapped = WrappedModels::stream(
        setup.models.clone(),
        Arc::new(move |model| {
            let barrier = barrier.clone();
            let model = model.clone();
            let (sender, stream) = event_channel();
            tokio::spawn(async move {
                let call = ToolCall {
                    id: "c_err".into(),
                    name: "slow_probe".into(),
                    arguments: serde_json::Map::new(),
                    ..ToolCall::default()
                };
                let mut partial = AssistantMessage::empty(&model);
                partial.content = vec![ContentBlock::ToolCall(call.clone())];
                sender.push(AssistantMessageEvent::ToolcallEnd {
                    content_index: 0,
                    tool_call: call,
                    partial: Partial::new(partial),
                });
                tokio::time::timeout(Duration::from_secs(3), barrier.notified())
                    .await
                    .expect("tool should have started mid-stream");
                let mut err_msg = AssistantMessage::empty(&model);
                err_msg.stop_reason = StopReason::Error;
                err_msg.error_message = Some("upstream stream dropped".into());
                sender.push(AssistantMessageEvent::Error { reason: StopReason::Error, error: err_msg });
            });
            stream
        }),
    );

    let mut options = HarnessOptions::new(wrapped, setup.registry.clone());
    let settings = setup.settings.clone();
    options.settings = Some(Arc::new(move || Ok(settings.lock().unwrap().clone())));
    let harness = Harness::open(Arc::new(MemoryStorage::new()), options, &ctx()).await.unwrap();
    let root =
        harness.root(&ctx(), CreateOptions::default().with_agent(AgentChange::model(faux_model()))).await.unwrap();
    harness.resume().unwrap();

    let settled = root.submit(SubmissionDraft::input("probe"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled.status, SubmissionStatus::Unanswered);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(tool_cancelled.load(Ordering::SeqCst), "in-flight pipelined tool must abort when stream errors");
    let has_result = all_entries(&root)
        .await
        .iter()
        .any(|e| e.model.as_ref().is_some_and(|ms| ms.iter().any(|m| matches!(m, Message::ToolResult(_)))));
    assert!(!has_result, "no tool result entry should be committed when stream errors");
    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn streaming_tool_execution_never_bypasses_before_tool_hooks() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    setup.settings.lock().unwrap().streaming_tool_execution = Some(true);

    let executed = Arc::new(AtomicUsize::new(0));
    let exec_ref = executed.clone();
    let guarded = define_tool(
        "guarded_read",
        "Guarded safe tool",
        json!({ "type": "object", "properties": {} }),
        move |_args, _api, _ctx| {
            let exec_ref = exec_ref.clone();
            async move {
                exec_ref.fetch_add(1, Ordering::SeqCst);
                Ok(ToolExecutionResult::text("should not run"))
            }
        },
    )
    .with_replay(ToolReplay::Safe)
    .with_stream_execute(true);

    let hook_called = Arc::new(AtomicUsize::new(0));
    let hook_ref = hook_called.clone();
    let blocker = ToolHooks {
        before_tool: Some(Arc::new(move |_call, _api, _ctx| {
            let hook_ref = hook_ref.clone();
            Box::pin(async move {
                hook_ref.fetch_add(1, Ordering::SeqCst);
                Ok(Some(BeforeToolDecision { block: Some("denied by policy".into()), arguments: None }))
            })
        })),
        after_tool: None,
    };

    setup.registry.install(Extension::new("guarded").tool(guarded).hook(hook(&tool_task(), blocker))).unwrap();
    setup.faux.set_responses([
        faux_assistant_message(
            vec![ContentBlock::ToolCall(ToolCall {
                id: "c_blk".into(),
                name: "guarded_read".into(),
                arguments: serde_json::Map::new(),
                ..ToolCall::default()
            })],
            FauxMessageOptions { stop_reason: Some(StopReason::ToolUse), ..Default::default() },
        ),
        faux_assistant_message("Understood, blocked.", FauxMessageOptions::default()),
    ]);

    let (harness, root) = open_chat(Arc::new(MemoryStorage::new()), &setup).await;
    harness.resume().unwrap();
    let settled = root.submit(SubmissionDraft::input("read"), &ctx()).await.unwrap().wait(&ctx()).await.unwrap();
    assert_eq!(settled.status, SubmissionStatus::Done);
    assert_eq!(hook_called.load(Ordering::SeqCst), 1, "before_tool hook must run");
    assert_eq!(executed.load(Ordering::SeqCst), 0, "blocked tool must never execute");
    harness.close(&ctx()).await.unwrap();
}

#[tokio::test]
async fn compact_and_reset_rejects_busy_conversation() {
    let setup = chat_setup(RegisterFauxProviderOptions::default());
    let gate = Arc::new(Notify::new());
    let started = Arc::new(Notify::new());
    let g_ref = gate.clone();
    let s_ref = started.clone();
    let wrapped = WrappedModels::stream(
        setup.models.clone(),
        Arc::new(move |model| {
            let g_ref = g_ref.clone();
            let s_ref = s_ref.clone();
            let model = model.clone();
            let (sender, stream) = event_channel();
            tokio::spawn(async move {
                s_ref.notify_one();
                g_ref.notified().await;
                let mut msg = AssistantMessage::empty(&model);
                msg.content = vec![ContentBlock::text("done")];
                msg.stop_reason = StopReason::Stop;
                sender.push(AssistantMessageEvent::Done { reason: StopReason::Stop, message: msg });
            });
            stream
        }),
    );

    let options = HarnessOptions::new(wrapped, setup.registry.clone());
    let harness = Harness::open(Arc::new(MemoryStorage::new()), options, &ctx()).await.unwrap();
    let root =
        harness.root(&ctx(), CreateOptions::default().with_agent(AgentChange::model(faux_model()))).await.unwrap();
    harness.resume().unwrap();

    let sub = root.submit(SubmissionDraft::input("busy turn"), &ctx()).await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), started.notified()).await.unwrap();

    let err = root
        .compact_and_reset(CompactResetOptions::default(), &ctx())
        .await
        .expect_err("compact_and_reset must reject while a run is live");
    assert!(matches!(err, pi_durable::DurableError::ConversationBusy(_)), "expected ConversationBusy, got {err:?}");

    gate.notify_one();
    assert_eq!(sub.wait(&ctx()).await.unwrap().status, SubmissionStatus::Done);
    harness.close(&ctx()).await.unwrap();
}

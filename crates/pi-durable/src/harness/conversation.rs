//! Host handles for one conversation (upstream `ConversationImpl`).

use std::future::Future;

use pi_ai::{Message, UserContent, UserMessage};
use pi_chord::Context;

use super::agent::configure;
use super::compaction::{
    CompactionInput, build_handoff_digest, create_compaction, reset_summary_messages, summary_text,
};
use super::context::read_context;
use super::host::{ConversationInit, Harness};
use super::inbox::INBOX_DOC;
use super::live::LIVE_DOC;
use super::submissions::Submission;
use super::types::{Agent, AgentChange, CompactionReason, ContextView, SubmissionDraft};
use super::view::ConversationWatch;
use crate::entries::RESET_ENTRY;
use crate::errors::{DurableError, DurableResult};
use crate::ids::{ConversationId, EntryId, TaskId};
use crate::models::SimpleStreamOptions;
use crate::session::{DocumentState, TransactionScope, Tx};
use crate::types::{
    CommitOptions, ConversationOwnership, Cursor, DraftHead, EntryDraft, EntryQuery, EntryRecord, Page, ScanOrder,
};

/// What a create or fork makes.
pub(crate) enum CreateTarget {
    Root,
    Independent,
    Fork { parent: ConversationId, at: EntryId },
}

/// Options of conversation creation and forks. The conveniences apply in the creating commit, after the creation
/// hook; a root ignores `ownership`.
pub struct CreateOptions {
    pub ownership: ConversationOwnership,
    pub agent: Option<AgentChange>,
    pub init: Option<ConversationInit>,
}

impl CreateOptions {
    pub fn owned(ownership: ConversationOwnership) -> Self {
        Self { ownership, ..Self::default() }
    }

    pub fn with_agent(mut self, agent: AgentChange) -> Self {
        self.agent = Some(agent);
        self
    }

    pub fn with_init(
        mut self,
        init: impl FnOnce(Tx, ConversationId) -> futures::future::BoxFuture<'static, DurableResult<()>> + Send + 'static,
    ) -> Self {
        self.init = Some(Box::new(init));
        self
    }
}

/// Options of [`Conversation::compact_and_reset`].
#[derive(Clone, Debug, Default)]
pub struct CompactResetOptions {
    /// Optional steering instructions when summarizing with the conversation's model.
    pub instructions: Option<String>,
    /// When `true`, summarize via the conversation's configured model first and fall back to the bounded
    /// deterministic digest if no model is configured or summarization fails; when `false`, use the fast
    /// zero-cost deterministic digest directly.
    pub summarize_with_model: bool,
    /// Optional prefix prepended to the handoff user message placed in the `RESET_ENTRY`.
    pub handoff_prefix: Option<String>,
    /// Maximum characters in the deterministic fallback digest (default 2,400 chars).
    pub max_fallback_chars: Option<usize>,
}

/// Entry scan bounds of [`Conversation::entries`].
#[derive(Clone, Debug, Default)]
pub struct EntryRange {
    pub min_entry_id: Option<EntryId>,
    pub max_entry_id: Option<EntryId>,
    pub order: Option<ScanOrder>,
}

/// Host handle for one conversation; cheap to clone.
#[derive(Clone)]
pub struct Conversation {
    pub id: ConversationId,
    harness: Harness,
}

impl Conversation {
    pub(crate) fn new(id: ConversationId, harness: Harness) -> Self {
        Self { id, harness }
    }

    /// The committed `pi.agent` resolved against the current registry and settings.
    pub async fn agent(&self, context: &Context) -> DurableResult<Agent> {
        self.harness.0.core.resolve_agent(self.id, None, context).await
    }

    pub async fn configure(&self, change: AgentChange, context: &Context) -> DurableResult<()> {
        let id = self.id;
        let change = move |tx: Tx| async move { configure(&tx, id, &change).await };
        self.harness.0.session.commit_with(change, context, TransactionScope::default()).await
    }

    pub async fn submit(&self, draft: SubmissionDraft, context: &Context) -> DurableResult<Submission> {
        self.harness.0.submissions.submit(self.id, draft, context).await
    }

    /// Start a manual compaction; `instructions` steer the summary.
    pub async fn compact(&self, instructions: Option<String>, context: &Context) -> DurableResult<TaskId> {
        self.harness.0.scheduler.resume()?;
        let (id, input) = (self.id, CompactionInput { reason: CompactionReason::Manual, instructions });
        let change = move |tx: Tx| async move { create_compaction(&tx, id, input, None).await };
        self.harness.0.session.commit_with(change, context, TransactionScope::default()).await
    }

    /// Start a fresh context with a reset entry; `handoff` becomes its user message.
    pub async fn reset(&self, handoff: Option<String>, context: &Context) -> DurableResult<()> {
        let model = handoff.map(|text| {
            let timestamp = self.harness.0.core.now() as i64;
            vec![Message::User(UserMessage { content: UserContent::Text(text), timestamp })]
        });
        let entry = EntryDraft { model, head: Some(DraftHead::SelfEntry), ..EntryDraft::new(RESET_ENTRY.kind()) };
        self.submit(SubmissionDraft::write(entry), context).await?;
        Ok(())
    }

    /// Compact the active context into a bounded handoff summary and start a fresh context via `RESET_ENTRY`,
    /// preserving full history in storage. Idempotent when the conversation is already empty or freshly reset
    /// with no subsequent non-system turns (returns `Ok(None)`). Fails with `ConversationBusy` if a run is live,
    /// queued items exist, or new entries landed while summarizing.
    pub async fn compact_and_reset(
        &self,
        options: CompactResetOptions,
        context: &Context,
    ) -> DurableResult<Option<String>> {
        // Reject immediately if a run is active or inbox items are pending.
        let live_state = self.harness.0.session.snapshot(&LIVE_DOC, self.id, context).await?;
        if let Some(raw) = live_state {
            let live = LIVE_DOC.decode(&raw)?;
            if live.run.is_some() {
                return Err(DurableError::ConversationBusy(self.id));
            }
        }
        let inbox_state = self.harness.0.session.snapshot(&INBOX_DOC, self.id, context).await?;
        if let Some(raw) = inbox_state {
            let inbox = INBOX_DOC.decode(&raw)?;
            if !inbox.items.is_empty() {
                return Err(DurableError::ConversationBusy(self.id));
            }
        }

        let view = self.context(context, None).await?;
        let head_is_reset = view.head.as_ref().is_some_and(|head| head.kind == RESET_ENTRY.kind());
        let has_turns_after_head = if head_is_reset {
            view.contributions.iter().skip(1).flatten().any(|message| !matches!(message, Message::System(_)))
        } else {
            view.messages.iter().any(|message| !matches!(message, Message::System(_)))
        };
        if !has_turns_after_head {
            return Ok(None);
        }
        let snapshot_tail = view.entries.last().map(|entry| entry.id);
        let non_system: Vec<Message> =
            view.messages.iter().filter(|message| !matches!(message, Message::System(_))).cloned().collect();
        let mut summary: Option<String> = None;
        if options.summarize_with_model
            && let Ok(agent) = self.agent(context).await
            && let Some(model_ref) = agent.model
            && let Some(model) = self.harness.0.core.models.get_model(&model_ref.provider, &model_ref.model_id)
        {
            let settings = self.harness.0.core.settings();
            let now = self.harness.0.core.now() as i64;
            let messages = reset_summary_messages(&non_system, options.instructions.as_deref(), now);
            let req = pi_ai::Context { system_prompt: None, messages, tools: Vec::new() };
            let stream = &settings.stream;
            let stream_opts = SimpleStreamOptions {
                signal: context.abort_signal(),
                telemetry: Some(context.telemetry()),
                headers: stream.headers.clone().unwrap_or_default(),
                timeout_ms: stream.timeout_ms,
                max_retries: Some(0),
                transport: stream.transport,
                cache_retention: Some(pi_ai::CacheRetention::None),
                reasoning: Some(pi_ai::simple_options::effort_thinking_level(&model, agent.thinking_level))
                    .filter(|level| *level != pi_ai::ThinkingLevel::Off),
                ..SimpleStreamOptions::default()
            };
            let reply = self.harness.0.core.models.complete_simple(&model, &req, stream_opts).await;
            summary = summary_text(&reply);
        }
        let body =
            summary.unwrap_or_else(|| build_handoff_digest(&non_system, options.max_fallback_chars.unwrap_or(2_400)));
        let prefix = options
            .handoff_prefix
            .unwrap_or_else(|| "Previous session summary (context reset for a fresh session):\n\n".to_owned());
        let handoff = format!("{prefix}{body}");

        // Atomically verify the conversation is still idle, inbox is empty, and tail is unchanged before resetting.
        let conversation_id = self.id;
        let timestamp = self.harness.0.core.now() as i64;
        let handoff_for_commit = handoff.clone();
        self.commit(
            move |tx| async move {
                let live = tx.doc(&LIVE_DOC, conversation_id).await?.get()?;
                if live.run.is_some() {
                    return Err(DurableError::ConversationBusy(conversation_id));
                }
                let inbox = tx.doc(&INBOX_DOC, conversation_id).await?.get()?;
                if !inbox.items.is_empty() {
                    return Err(DurableError::ConversationBusy(conversation_id));
                }
                let page = tx.scan_entries(EntryQuery::new(conversation_id), 1, None).await?;
                let current_tail = page.items.first().map(|entry| entry.id);
                if current_tail != snapshot_tail {
                    return Err(DurableError::ConversationBusy(conversation_id));
                }
                let model = Some(vec![Message::User(UserMessage {
                    content: UserContent::Text(handoff_for_commit),
                    timestamp,
                })]);
                let entry =
                    EntryDraft { model, head: Some(DraftHead::SelfEntry), ..EntryDraft::new(RESET_ENTRY.kind()) };
                tx.append_entry(conversation_id, entry).await?;
                Ok(())
            },
            context,
        )
        .await?;
        Ok(Some(handoff))
    }

    /// One commit scoped to this conversation.
    pub async fn commit<T, F, Fut>(&self, change: F, context: &Context) -> DurableResult<T>
    where
        T: Send + 'static,
        F: FnOnce(Tx) -> Fut + Send + 'static,
        Fut: Future<Output = DurableResult<T>> + Send + 'static,
    {
        self.commit_with_options(change, context, CommitOptions::default()).await
    }

    /// Session commit whose `tx.create_task()` defaults to this conversation; `options` as for
    /// `Session::commit_with_options()`.
    pub async fn commit_with_options<T, F, Fut>(
        &self,
        change: F,
        context: &Context,
        options: CommitOptions,
    ) -> DurableResult<T>
    where
        T: Send + 'static,
        F: FnOnce(Tx) -> Fut + Send + 'static,
        Fut: Future<Output = DurableResult<T>> + Send + 'static,
    {
        let scope = TransactionScope { conversation_id: Some(self.id), task_id: None };
        self.harness.0.session.commit_scoped(change, context, scope, options).await
    }

    /// Committed model context, at `at` when given.
    pub async fn context(&self, context: &Context, at: Option<EntryId>) -> DurableResult<ContextView> {
        read_context(&self.harness.0.session, self.id, context, at).await
    }

    pub async fn entries(
        &self,
        range: EntryRange,
        limit: usize,
        cursor: Option<Cursor>,
        context: &Context,
    ) -> DurableResult<Page<EntryRecord>> {
        let query = EntryQuery {
            conversation_id: self.id,
            min_entry_id: range.min_entry_id,
            max_entry_id: range.max_entry_id,
            order: range.order,
        };
        let (storage, read_context) = (self.harness.0.session.storage(), context.clone());
        let scan = async move { storage.scan_entries(&query, limit, cursor.as_ref(), &read_context).await };
        self.harness.0.session.read_on_line(scan).await
    }

    pub async fn fork(&self, at: EntryId, options: CreateOptions, context: &Context) -> DurableResult<Conversation> {
        self.harness.create(super::conversation::CreateTarget::Fork { parent: self.id, at }, options, context).await
    }

    /// Abort the conversation's live work; `background` includes background tasks.
    pub async fn abort(&self, context: &Context, background: bool) -> DurableResult<()> {
        self.harness.0.scheduler.resume()?;
        self.harness.0.scheduler.abort_conversation(self.id, background, context).await
    }

    pub async fn wait_for_idle(&self, context: &Context) -> DurableResult<()> {
        self.harness.0.scheduler.resume()?;
        self.harness.0.scheduler.wait_for_idle(Some(self.id), context).await
    }

    /// A read-only Chord state of the [`super::ConversationView`].
    pub async fn view_state(&self, context: &Context) -> DurableResult<DocumentState> {
        self.harness.0.views.state(self.id, context).await
    }

    /// A serialized exact-frame watch of the [`super::ConversationView`]. Its `entries` are a window over the
    /// transcript as `window` says: the newest 50 by default, then appends, dropping the oldest past 100.
    pub async fn watch(
        &self,
        context: &Context,
        window: Option<super::ConversationWindow>,
    ) -> DurableResult<ConversationWatch> {
        self.harness.0.views.watch(self.id, context, window).await
    }
}

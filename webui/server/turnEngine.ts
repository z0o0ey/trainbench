// Copyright (c) ModelScope Contributors. All rights reserved.

/** Server-side turn engine (single-writer): the sole writer of the convs.json turns buckets - reading buckets, compressing history, assembling context, running the agent loop and persisting all live here. Two entry points: page turns (submitTurn) and wakeup turns (runWakeupTurn). Vite hot restarts create a new instance; the old instance's in-flight turn notices its stale epoch at the next await boundary and terminates. */
import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { AgentTool, ToolContext } from '../src/agent/tools';
import type { ChatMessage, ChatUsage, ToolCall } from '../src/api/models';
import { runAgentLoop } from '../src/agent/runAgentLoop';
import { compressHistory, estimateTokens, setSummaryStorage, contextReserveTokens, type SummaryStorage } from '../src/agent/history';
import {
  WORKBENCH_GUIDE,
  envInfoTool,
  listCatalogTool,
  readSkillDocTool,
  readSwiftSourceTool,
  searchModelsTool,
  workspaceTools,
} from '../src/agent/builtin';
import { webSearchTool } from '../src/agent/builtin';
import { RESEARCH_GUIDE, researchTools } from '../src/agent/researchTools';
import { archiveResearchReceipts } from '../src/agent/wakeup';
import { HOME_SYSTEM, homeTools, moduleTaskTools, type CreatedLink } from '../src/agent/taskTools';
import { listSkills, buildSkillsSystem } from '../src/api/skills';
import { replyLanguageSystem, setCurrentLocale } from '../src/i18n/static';
import { withVisitorKey } from './visitorContext';

/** Execution-plane dependencies injected by vite.config.ts (avoids importing the config file here) */
export interface TurnEngineDeps {
  /** Reads the turns bucket from convs.json (empty array if absent). Returns null on a corrupt file: the caller must give up explicitly - treating it as empty would replace the whole store with a single-turn bucket. */
  readTurns(conv: string, model: string): ChatMessage[] | null;
  /** Appends one turn to the turns bucket and persists (full read-modify-write; this engine is the only caller) */
  appendTurn(conv: string, model: string, msg: ChatMessage): void;
  /** Creates or bumps conversation metadata (convs.json chats; called when a new turn carries a title) */
  upsertChat(conv: string, title?: string): void;
  /** Custom remote models in models.json (headless runs require both baseUrl and apiKey) */
  loadModel(modelId: string): { baseUrl?: string; apiKey?: string } | undefined;
  /** Chat sampling defaults from machine-level preferences (trainbench-settings.json chatDefaults) */
  chatDefaults(): { temperature?: number; topP?: number };
  /* Exhibition mode: the runtime machine is shared by visitors and the machine-side write tools stay out of the turn */
  isExpo(): boolean;
  /** Context window assumed for a conversation when the page passes none (wakeup turns): the context-length setting */
  contextTokens(): number;
  /** UI locale from machine-level preferences (trainbench-settings.json locale): reply-language instructions for wakeup turns are generated from it */
  uiLocale(): 'zh' | 'en';
  /** Header of workspace/EXPERIMENTS.md (lessons injected permanently; empty string if the file is missing) */
  readExperimentsHead(): string;
  /** Path of the summary storage file (used by the node-side SummaryStorage backend) */
  summariesFile(): string;
  /** Approval storage directory (~/.swift/TrainBench) */
  dataDir(): string;
  /* Called when a turn dies abnormally (epoch bump, upstream stream break, etc.): the wakeup event has already been consumed, so the caller pushes a compensating event back into the conversation's event queue and the next tick (5s) re-wakes the turn - otherwise it waits for the 30-minute stall sentinel. Per-conversation cooldown in the engine prevents a compensation storm while upstream keeps breaking. */
  onSeveredTurn?(conv: string, model: string): void;
}

/** Dynamic tool definitions submitted by the page: the schema travels with the turn (form/canvas and other page-closure tools; the executors live in the page) */
export interface PageToolSpec {
  name: string;
  description: string;
  /** Parameter definition in JSON Schema form */
  parameters: Record<string, unknown>;
  /* Heavy-operation metadata (submit_form / flow_control): the engine suspends for approval first (approvals.json, same card as task tools); only an approved call is raised to the page; a rejection is fed back without reaching the page. */
  approval?: { title: string; reason: string };
}

/** Turn materials submitted by the page: the system block and tool-name list are assembled by the page from capsule state */
export interface TurnSubmit {
  text: string;
  models: string[];
  images?: string[];
  /** System block assembled by the page (persona/research guide/web-search notes, injected in order) */
  system: string[];
  /** List of tool-registry keys (names supported by buildTools) */
  tools: string[];
  /* Page dynamic tools: the engine only holds the schema, the executor stays in the page (engine suspends -> page executes -> resolvePageTool resumes). The callback surface is indexed by column x callId, so multi-model turns cannot route; only single-model turns are accepted. */
  pageTools?: PageToolSpec[];
  /** Title for a new conversation (omitted for existing ones) */
  title?: string;
  /* Single-stream flag of assistant conversations: history is stored in the fixed bucket '*' regardless of the executing model. Home-page multi-model comparison omits it - each column keeps its own per-model bucket with independent context. */
  singleStream?: boolean;
  /* adapterUri: a twinkle-server LoRA sent as adapter_uri with the turn's chat requests */
  sampling?: { temperature?: number; topP?: number; maxTokens?: number; adapterUri?: string };
  /** Context window assumed for the conversation (the context-length setting of the page) */
  contextTokens?: number;
  /** UI language of the submitting page: the engine's user-facing copy (approval cards, notices) follows it; in expo the machine preference is not the visitor's */
  uiLocale?: 'zh' | 'en';
  /** Conversation token for demo mode (MS default model; required when models.json has no key) */
  apiKey?: string;
  /** Page bypass-approval switch: the engine approves every approval in that turn with the same semantics (wakeup turns unaffected) */
  noApproval?: boolean;
}

/** Turn increments pushed over SSE (the only event surface the page subscribes to) */
export interface TurnEvent {
  type: 'turn-start' | 'user' | 'assistant-start' | 'delta' | 'assistant' | 'tool' | 'page-tool' | 'error' | 'turn-done';
  conv: string;
  model: string;
  /** delta: this increment fragment */
  content?: string;
  reasoning?: string;
  toolCalls?: ToolCall[];
  /** assistant/tool/error: the full message just persisted (the page replaces the tail with it) */
  message?: ChatMessage;
  /* page-tool: a suspended tool call raised to the page (executor in the page; after execution the result returns via resolvePageTool to continue the turn; after a refresh listPendingPageTools replays it). arguments is a JSON string of call args (except create_link, whose payload is a navigation-intent object). */
  call?: { id: string; name: string; arguments: string };
  /** page-tool: the real executing model of the suspended turn (single-stream conversations still route by it after a model switch) */
  executor?: string;
  error?: string;
}

export interface TurnApproval {
  id: string;
  conv: string;
  model: string;
  title: string;
  reason: string;
  command?: string;
  createdAt: string;
}

export interface TurnEngineHandle {
  /** Page-submitted turn: rejected as a whole if any column is running (the page button already has a streaming guard) */
  submitTurn(conv: string, req: TurnSubmit): { turnId: string } | { error: string };
  /** Wakeup turn (research/script events): takes the lock in a synchronous section; prepare consumes the event and synthesizes the message inside the lock. Returns false = the column is running and the event was not consumed (the caller retries next tick). apiKey is the visitor's conversation token (exhibition mode: the token lives in the browser, so the server holds the last one per conversation). */
  runWakeupTurn(conv: string, model: string, prepare: () => Promise<string>, apiKey?: string): boolean;
  /** SSE subscription: returns an unsubscribe function */
  subscribe(conv: string, fn: (ev: TurnEvent) => void): () => void;
  /** True while the column is running (including approval suspension): shared by submit rejection and page button state */
  busy(conv: string, model: string): boolean;
  /** True if any column of the conversation is running: used by the stall sentinel's in-flight check */
  busyConv(conv: string): boolean;
  /** Names of the conversation's running columns (for SSE reconnect sync: restore button state after a page refresh) */
  busyModels(conv: string): string[];
  /** Page stop button: aborts the column's page-submitted turn (wakeup turns are not page-controlled) */
  abortTurn(conv: string, model: string): void;
  /** Conversation deletion: aborts all running turns of the conversation and blocks further persistence - abort takes effect asynchronously, so a turn may still flush its tail message at the next await boundary and would recreate the deleted bucket. */
  retire(conv: string): void;
  listPendingApprovals(conv: string): TurnApproval[];
  /** The page returns the result of a suspended tool (false on unknown callId; the result is the text fed back as the tool result) */
  resolvePageTool(conv: string, model: string, callId: string, result: string): boolean;
  /** Suspended page-tool calls of the column (all columns of the conversation if model is omitted; for mount/reconnect replay; executor = the real executing model) */
  listPendingPageTools(conv: string, model?: string): { id: string; name: string; arguments: string; executor?: string }[];
  /** Shared allowlist (loaded into the browser's local allow set when the conversation loads, so engine and page approve consistently) */
  listAllowedCommands(): string[];
  /** Browser-side decision; on approve with 'always allow' checked, the command carried by the approval is added to the allowlist. Returns false on unknown id */
  resolveApproval(id: string, approve: boolean, alwaysAllow?: boolean): boolean;
  /** Browser 'always allow' syncs the allowlist (called when the page approves) */
  addAllowedCommand(command: string): void;
  /** Whether the conversation is bypass-approval on the engine side (persisted in approvals.json): source of truth for the page switch display */
  isBypassed(conv: string): boolean;
  /** Page switch toggles sync immediately (without waiting for the next turn submit): writes/removes bypassConvs and persists */
  setBypass(conv: string, on: boolean): void;
}

interface ApprovalsFile {
  /** Bypass-approval command allowlist (shell command names etc.; shared by browser and engine) */
  allowed: string[];
  /** Conversation-level bypass-approval switch (list of conv ids): the page's bypass checkbox is synced and persisted with the turn, so wakeup turns after the browser closes are also bypassed and never stuck on an invisible approval; setBypass adds/removes immediately on toggle, the submit-time sync is only a fallback. */
  bypassConvs: string[];
  pending: TurnApproval[];
}

/** Tools the exhibition mode leaves out: each one runs commands, writes files or starts scripts on the shared runtime machine, where the approval card is answered by the visitor themselves */
const EXPO_HIDDEN_TOOLS = new Set(['shell', 'write_file', 'edit_file', 'run_script']);
/* Research tools the exhibition mode leaves out: they deploy or export weights on the shared machine, or install a script component that can only be run by the (also removed) run_script */
const EXPO_HIDDEN_RESEARCH_TOOLS = new Set(['deploy_checkpoint', 'export_checkpoint', 'install_challenger']);
/* Per-session Auto Research round cap in exhibition mode: budget.maxIterations is clamped to this and start_train refuses further rounds. The remote twinkle-server is fair-use, so one visitor's automated loop cannot occupy it indefinitely; a visitor can raise the budget on the record up to this cap. */
export const EXPO_RESEARCH_MAX_ROUNDS = 5;

/* Exhibition-mode boundaries, injected into every turn: the runtime machine is shared, so nothing runs or is written on it, training goes to the remote twinkle-server and scoring goes through the same gateway. Without this the model promises script-based scoring or data generation that no longer exists. */
const EXPO_LIMITS = [
  '## Exhibition mode limits (this runtime machine is shared by many visitors)',
  '- No shell, no file writes, no scripts: shell / write_file / edit_file / run_script are not mounted, and neither are deploy_checkpoint / export_checkpoint / install_challenger.',
  '- Training runs on the remote twinkle-server only: start_train must pass remote=true (LoRA on a resident base model), and datasets must be hub ids - a local path on this machine belongs to someone else and is rejected.',
  '- Scoring runs on the same remote gateway: the metric must be an evalscope benchmark from the registry (metric_kind=evalscope). Custom scoring (metric_kind=custom) is unavailable because it needs a scoring script, and evaluation timing must be checkpoint.',
  '- Data preparation by script is unavailable: iterations can only differ in training knobs, the hub dataset and the base model. Say this plainly instead of promising a data-generation step.',
  `- Auto Research budget: at most ${EXPO_RESEARCH_MAX_ROUNDS} training rounds per session (start_train refuses further rounds and a round in flight). When the budget is spent, settle with update_research (escalated) and summarize; the visitor can raise the budget on the record to continue.`,
  '- Wrap-up: report the remote checkpoint URI (twinkle://...) and the per-round scores; deployment and export are not available here.',
].join('\n');

/* Tool registry: the page requests tools by name (building a tool needs execution-plane params like conv/model). 'task:<module>' covers the module task tools used by each business page's assistant; the pending-create channels of 'search_models' and 'home' are passed in by the engine (onPendingCreate, see hangPageTool in createTurnEngine). */
function buildTools(
  names: string[],
  conv: string,
  bucket: string,
  model: string,
  userRequest: string,
  onPendingCreate: (link: CreatedLink) => Promise<string>,
  expo: boolean,
): AgentTool[] {
  const out: AgentTool[] = [];
  for (const name of names) {
    if (name === 'read_skill') out.push(readSkillDocTool());
    else if (name === 'list_catalog') out.push(listCatalogTool());
    else if (name === 'search_models') out.push(searchModelsTool());
    else if (name === 'env_info') out.push(envInfoTool());
    else if (name === 'read_swift_source') out.push(readSwiftSourceTool());
    else if (name === 'workspace') {
      const ws = workspaceTools(conv, bucket);
      out.push(...(expo ? ws.filter((tool) => !EXPO_HIDDEN_TOOLS.has(tool.schema.function.name)) : ws));
    }
    else if (name === 'research') {
      const rs = researchTools(conv, bucket, expo);
      out.push(...(expo ? rs.filter((tool) => !EXPO_HIDDEN_RESEARCH_TOOLS.has(tool.schema.function.name)) : rs));
    }
    else if (name === 'web') out.push(webSearchTool());
    else if (name === 'home') out.push(...homeTools({ userRequest, conv, model: bucket, onPendingCreate }));
    else if (name.startsWith('task:')) out.push(...moduleTaskTools(name.slice(5) as 'train' | 'eval' | 'export' | 'deploy' | 'script'));
  }
  return out;
}

let currentEpoch = 0;

/** Fixed bucket key for assistant conversations: history is model-agnostic (single stream); the model is only the turn executor */
const SINGLE_STREAM_BUCKET = '*';

export function createTurnEngine(deps: TurnEngineDeps): TurnEngineHandle {
  const epoch = ++currentEpoch;
  const isCurrent = (): boolean => epoch === currentEpoch;
  /* Bucket key resolution depends solely on the submitted flag - single-stream (assistant) stores in '*', otherwise per-model buckets (home comparison). No 'bucket * exists => single-stream' inference: home comparison columns stay independent even for migrated assistant conversations. busy/abort/callback match the actual lock/suspended entries (see each method). Storage/locks/approvals/page-tool/summaries all key by bucket; SSE and model calls still use the real model. */
  const bucketKeyOf = (model: string, singleStream?: boolean): string =>
    singleStream ? SINGLE_STREAM_BUCKET : model;
  /* Compensation notice for abnormally dead turns (5-minute per-conversation cooldown), shared by epoch bumps and same-epoch stream breaks. A compensating event means 'continue the turn', not 're-run'; inside the storm window it is silently dropped (the stall sentinel remains the final fallback). */
  const severedAt = new Map<string, number>();
  const notifySevered = (conv: string, model: string): void => {
    const key = `${conv}\u0000${model}`;
    const now = Date.now();
    if (now - (severedAt.get(key) ?? 0) < 5 * 60_000) return;
    severedAt.set(key, now);
    deps.onSeveredTurn?.(conv, model);
  };
  /* Summary storage switched to the node backend (full-table file I/O, same semantics as localStorage) */
  setSummaryStorage({
    load: () => {
      try {
        const parsed = JSON.parse(readFileSync(deps.summariesFile(), 'utf-8'));
        return parsed && typeof parsed === 'object' ? parsed : {};
      } catch {
        return {};
      }
    },
    save: (all) => {
      try {
        const dir = deps.dataDir();
        if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
        const tmp = `${deps.summariesFile()}.tmp`;
        writeFileSync(tmp, JSON.stringify(all));
        renameSync(tmp, deps.summariesFile());
      } catch {
        /* Write failure is treated like a browser quota overflow: summarize again next time */
      }
    },
  } satisfies SummaryStorage);

  /** Deleted conversations: all further persistence is blocked (see retire) */
  const retired = new Set<string>();
  /** Deletion-guarded version of appendTurn (all persistence in this engine goes through it) */
  const appendTurn: TurnEngineDeps['appendTurn'] = (conv, model, msg) => {
    if (retired.has(conv)) return;
    deps.appendTurn(conv, model, msg);
  };
  /** Turn locks: conv\u0000bucketKey -> { turnId, bucket } (held while running, including approval suspension; bucket lets busy/abort match the real bucket) */
  const running = new Map<string, { turnId: string; bucket: string }>();
  /** Abort channel of page turns (wakeup turns are not page-controlled and are not tracked here) */
  const aborters = new Map<string, AbortController>();
  /** SSE subscribers: conv -> listener set */
  const listeners = new Map<string, Set<(ev: TurnEvent) => void>>();
  let approvals: ApprovalsFile = { allowed: [], bypassConvs: [], pending: [] };

  const approvalsFile = () => join(deps.dataDir(), 'approvals.json');
  const saveApprovals = (): void => {
    try {
      const dir = deps.dataDir();
      if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
      const tmp = `${approvalsFile()}.tmp`;
      writeFileSync(tmp, JSON.stringify(approvals));
      renameSync(tmp, approvalsFile());
    } catch {
      /* Persist failure: the whitelist falls back to process-local scope */
    }
  };
  /* Startup recovery: allowlist and in-flight approvals survive restarts (pre-epoch turns are terminated; pending ones are left for the user to clear) */
  try {
    const a = JSON.parse(readFileSync(approvalsFile(), 'utf-8')) as ApprovalsFile;
    if (a && typeof a === 'object') {
      approvals = {
          allowed: Array.isArray(a.allowed) ? a.allowed : [],
          bypassConvs: Array.isArray(a.bypassConvs) ? a.bypassConvs : [],
          pending: Array.isArray(a.pending) ? a.pending : [],
        };
    }
  } catch {
    /* No file */
  }

  const broadcast = (ev: TurnEvent): void => {
    const set = listeners.get(ev.conv);
    if (!set) return;
    for (const fn of set) {
      try {
        fn(ev);
      } catch {
        /* A failing subscriber must not break the turn */
      }
    }
  };

  /* Page-tool suspension (a third suspension kind, isomorphic to approval suspension): dynamic tool executors live in the page (form setters, canvas ops, jump buttons); the engine raises the call (SSE page-tool event), suspends the turn and waits for the page to execute and resume via resolvePageTool. No timeout, no persistence: a page refresh does not kill the engine (reconnect replays via listPendingPageTools), and a server epoch bump kills turns anyway. create_link uses the same channel: the payload is a CreatedLink navigation intent, the page renders a 'go to view' button, and click/later returns the result. */
  const pendingPageTools = new Map<
    string,
    { resolve: (result: string) => void; name: string; arguments: string; executor: string }
  >();
  const hangPageTool = (conv: string, bucket: string, model: string, name: string, payload: unknown): Promise<string> =>
    new Promise((resolve) => {
      const callId = randomUUID();
      const key = `${conv}\u0000${bucket}\u0000${callId}`;
      const argumentsText = JSON.stringify(payload ?? {});
      pendingPageTools.set(key, { resolve, name, arguments: argumentsText, executor: model });
      broadcast({ type: 'page-tool', conv, model, executor: model, call: { id: callId, name, arguments: argumentsText } });
      /* Epoch detection has the same shape as approval: polls every 1s; the old instance's suspended call never gets a callback and settles as interrupted */
      const poll = setInterval(() => {
        if (!isCurrent()) {
          clearInterval(poll);
          pendingPageTools.delete(key);
          resolve(`Page tool ${name} was interrupted by a server restart; this operation did not complete.`);
          return;
        }
        /* Consumed by resolvePageTool/abort: stop sampling */
        if (!pendingPageTools.has(key)) clearInterval(poll);
      }, 1000);
    });
  /* Page-submitted tool definitions -> engine-side AgentTool: optional approval segment first (rejection is fed back directly), page execution suspension after */
  const buildPageTools = (specs: PageToolSpec[], conv: string, bucket: string, model: string): AgentTool[] =>
    specs.map((spec) => ({
      schema: {
        type: 'function' as const,
        function: { name: spec.name, description: spec.description, parameters: spec.parameters },
      },
      execute: async (args: Record<string, unknown>, ctx: ToolContext) => {
        if (spec.approval) {
          const ok = await ctx.requestApproval(spec.approval.title, spec.approval.reason);
          if (!ok) return 'The user rejected this operation. Adjust and retry, or ask the user what they want.';
        }
        return await hangPageTool(conv, bucket, model, spec.name, args);
      },
    }));

  /* Engine-side requestApproval: bypass switch or allowlist hit approves; otherwise suspends the turn (persists pending, polls every 1s for the browser decision - suspension, no timeout). A new request supersedes the old undecided pending in the same conversation (one card at a time, same as page useApproval's auto-reject of the previous one). */
  const requestApproval = (conv: string, bucket: string, bypass: boolean) => (title: string, reason: string, command?: string) =>
    new Promise<boolean>((resolve) => {
      if (bypass) {
        resolve(true);
        return;
      }
      if (command && approvals.allowed.includes(command)) {
        resolve(true);
        return;
      }
      approvals.pending = approvals.pending.filter((p) => !(p.conv === conv && p.model === bucket));
      const req: TurnApproval = {
        id: randomUUID(),
        conv,
        model: bucket,
        title,
        reason,
        ...(command ? { command } : {}),
        createdAt: new Date().toISOString().slice(0, 19).replace('T', ' '),
      };
      approvals.pending.push(req);
      saveApprovals();
      console.log(`[turn] 审批挂起（${conv}）：${title}`);
      const poll = setInterval(() => {
        /* Epoch bump (vite hot restart): pending now belongs to the new instance's memory, this instance will never see a decision - settle as rejected so the turn finishes */
        if (!isCurrent()) {
          clearInterval(poll);
          resolve(false);
          return;
        }
        const cur = approvals.pending.find((p) => p.id === req.id);
        if (cur === undefined) {
          clearInterval(poll);
          const decision = resolvedDecisions.get(req.id) ?? false;
          resolvedDecisions.delete(req.id);
          resolve(decision);
        }
      }, 1000);
    });
  /* Decisions are not persisted (decided = consumed); polling picks the result from here when pending disappears, then cleans up */
  const resolvedDecisions = new Map<string, boolean>();

  /* Turn core: the two entry points (page submit / event wakeup) differ only in the assembled materials; execution and persistence share one flow. Persistence is decoupled from rendering - increments are aggregated in engine memory, and the full message (including toolCalls) is appended at once: the OpenAI protocol requires role:'tool' to directly follow the assistant carrying tool_calls, otherwise the next turn's history has dangling tool results. */
  const runTurnCore = async (
    conv: string,
    model: string,
    opts: {
      userMsg: ChatMessage;
      system: ChatMessage[];
      tools: AgentTool[];
      label: string;
      /** Page turns carry page knobs; wakeup turns use machine-level defaults */
      /* adapterUri: a twinkle-server LoRA sent as adapter_uri with the turn's chat requests */
  sampling?: { temperature?: number; topP?: number; maxTokens?: number; adapterUri?: string };
  /** Context window assumed for the conversation; wakeup turns leave it out and read the machine-level setting */
  contextTokens?: number;
      /** UI language of the page (the machine preference is not the visitor's in expo); wakeup turns leave it out */
      uiLocale?: 'zh' | 'en';
      /** Page-submitted turns can be aborted by the stop button; wakeup turns are not page-controlled */
      abortable?: AbortController;
      /** Conversation token carried by the page (MS default model; required when models.json has no key) */
      apiKey?: string;
      /** Page bypass-approval switch: every approval in the turn is approved directly */
      bypassApproval?: boolean;
      /** Lock id already acquired by the caller in a synchronous section (wakeup-turn race fix); if omitted this function acquires it */
      ownedTurnId?: string;
      /** Bucket key for storage/lock/suspension ('*' for single-stream); falls back to the model name (home buckets) */
      bucketKey?: string;
    },
  ): Promise<void> => {
    /* Sync the static locale mirror to the UI language of this turn: agent tools, approval cards and notices run here (server-side) and read tStatic, which otherwise stays zh. Page turns get their reply-language directive from the client-built system array; this mirror covers the user-facing copy produced inside the loop. The page's language wins over the machine preference (in expo they are not the same visitor's). */
    setCurrentLocale(opts.uiLocale ?? deps.uiLocale());
    const bucket = opts.bucketKey ?? model;
    const key = `${conv}\u0000${bucket}`;
    const turnId = opts.ownedTurnId ?? randomUUID();
    running.set(key, { turnId, bucket });
    if (opts.abortable) aborters.set(key, opts.abortable);
    try {
      broadcast({ type: 'turn-start', conv, model });
      const bucketHistory = deps.readTurns(conv, bucket);
      if (bucketHistory === null) {
        /* convs.json unreadable: give up this turn (no persistence; the event is compensated by the next stall wakeup) */
        console.log(`[turn] ${conv} turns 读失败，放弃本回合`);
        broadcast({ type: 'turn-done', conv, model, error: 'turns unreadable' });
        return;
      }
      const dialogue = archiveResearchReceipts([...bucketHistory, opts.userMsg]);
      /* Closed-iteration receipts archived to one-liners first (see archiveResearchReceipts): cheaper history enters compressHistory, so budget trimming fires later and less often - at large context settings (262k+) it may never fire in an 8-iteration run, while at 100k it still fires occasionally (assistant texts and args are not archivable) */
      const contextTokens = opts.contextTokens ?? deps.contextTokens();
      /* Exhibition limits ride on every turn's system block (page turns assemble theirs in the browser, wakeup turns here) */
      const systemBlocks: ChatMessage[] = deps.isExpo()
        ? [...opts.system, { role: 'system', content: EXPO_LIMITS }]
        : opts.system;
      /* Dynamic lessons injection (head of workspace/EXPERIMENTS.md): computed before compression so its size shares the budget */
      const experimentsHead = deps.readExperimentsHead();
      const compressed = await compressHistory({
        convId: conv,
        modelId: bucket,
        dialogue,
        ...(opts.apiKey ? { apiKey: opts.apiKey } : {}),
        /* The fixed system (guides/skills docs) shares the context budget with the conversation: the threshold must subtract it. The tail experiments injection is fixed-size standing content too (a few k tokens) - counted in, or the threshold would quietly widen by its size */
        reservedTokens:
          estimateTokens(systemBlocks, bucket) +
          (experimentsHead ? estimateTokens([{ role: 'system', content: experimentsHead }], bucket) : 0),
        contextTokens,
      });
      if (!isCurrent()) {
        /* Epoch bump during startup: the wakeup event was consumed by prepare, notify compensation */
        notifySevered(conv, model);
        return;
      }
      /* Dynamic injection rides at the TAIL of the dialogue, not the system block: EXPERIMENTS.md changes whenever the model writes lessons, and a changed middle block would invalidate the cached prefix for everything after it on every such turn. At the tail only the injection line itself ever moves; the system block and the whole verbatim history above it stay byte-stable for the upstream prefix cache. Page turns and wakeup turns get it through the same shared core, so their assembly no longer drifts on this block. */
      const history: ChatMessage[] = [
        ...systemBlocks,
        ...compressed,
        ...(experimentsHead
          ? [{ role: 'system' as const, content: `## Past experiments and pitfalls (head of workspace/EXPERIMENTS.md, newest first; read the whole file with read_file for older entries)\n${experimentsHead}` }]
          : []),
      ];
      appendTurn(conv, bucket, opts.userMsg);
      /* The wakeup turn's synthesized user message appears live in the open page's view (page turns append locally already; the SSE side dedups) */
      broadcast({ type: 'user', conv, model, message: opts.userMsg });
      let acc = '';
      let accReasoning = '';
      let accToolCalls: ToolCall[] = [];
      let pendingNotice = '';
      /* Real usage of the streaming round feeding the message being built (onUsage arrives after streamChat, before any flush that follows); cleared with the flush so a round without usage never inherits the previous round's numbers */
      let pendingUsage: ChatUsage | undefined;
      const flushAssistant = (): void => {
        if (!acc && !accReasoning && !accToolCalls.length) return;
        const msg: ChatMessage = {
          role: 'assistant',
          content: acc,
          /* Notices travel in a dedicated field: human-only (rendered normally), never sent to the model - splicing them into the content would leave them in history for the model to re-read, and re-reads get persisted, so notices snowball. */
          ...(pendingNotice ? { notice: pendingNotice } : {}),
          ...(accReasoning ? { reasoning: accReasoning } : {}),
          ...(accToolCalls.length ? { toolCalls: accToolCalls } : {}),
          ...(pendingUsage ? { usage: pendingUsage } : {}),
        };
        appendTurn(conv, bucket, msg);
        broadcast({ type: 'assistant', conv, model, message: msg });
        acc = '';
        accReasoning = '';
        accToolCalls = [];
        pendingNotice = '';
        pendingUsage = undefined;
      };
      await runAgentLoop({
        model,
        history,
        tools: opts.tools,
        ctx: {
          requestApproval: requestApproval(conv, bucket, opts.bypassApproval === true || approvals.bypassConvs.includes(conv)),
          allowedCommands: new Set(approvals.allowed),
        },
        sampling: opts.sampling ?? deps.chatDefaults(),
        /* The single-turn budget shares the ceiling of the compression threshold */
        historyBudgetTokens: contextTokens - contextReserveTokens(contextTokens),
        ...(opts.apiKey ? { apiKey: opts.apiKey } : {}),
        ...(opts.abortable ? { signal: opts.abortable.signal } : {}),
        events: {
          onAssistantStart: () => broadcast({ type: 'assistant-start', conv, model }),
          onDelta: (parts) => {
            acc += parts.content;
            accReasoning += parts.reasoning;
            if (parts.toolCalls?.length) accToolCalls = [...accToolCalls, ...parts.toolCalls];
            broadcast({
              type: 'delta',
              conv,
              model,
              ...(parts.content ? { content: parts.content } : {}),
              ...(parts.reasoning ? { reasoning: parts.reasoning } : {}),
              ...(parts.toolCalls?.length ? { toolCalls: parts.toolCalls } : {}),
            });
          },
          onToolResult: (call, result) => {
            flushAssistant();
            const msg: ChatMessage = { role: 'tool', content: result, toolCallId: call.id };
            appendTurn(conv, bucket, msg);
            broadcast({ type: 'tool', conv, model, message: msg });
          },
          onError: (errorText) => {
            flushAssistant();
            /* Epoch bump (vite hot restart cuts the in-flight stream, typically TypeError: terminated): the error comes from the restart, not the model; writing it into history would leave a poisoned message. Compensation is notified via onSeveredTurn; the new instance continues the turn. */
            if (!isCurrent()) return;
            /* Same-epoch stream-level interruption (upstream break/network jitter, typically TypeError: terminated): the error stays visible, but the wakeup event was consumed with the turn - push compensation too; the cooldown prevents wake loops while upstream keeps breaking. */
            notifySevered(conv, model);
            const msg: ChatMessage = { role: 'assistant', content: errorText };
            appendTurn(conv, bucket, msg);
            broadcast({ type: 'error', conv, model, message: msg, error: errorText });
          },
          onNotice: (noticeText) => {
            /* Non-fatal notices (truncation etc.) persist with the next assistant message (dedicated notice field): keep them even when there is no content */
            if (noticeText) pendingNotice = pendingNotice ? `${pendingNotice}\n\n${noticeText}` : noticeText;
          },
          onUsage: (usage) => {
            /* Real usage of the round that just finished: attached to the assistant message this aggregation is building */
            pendingUsage = usage;
          },
        },
      });
      if (!isCurrent()) {
        /* Epoch bump mid-turn: compensate the consumed wakeup event; the new instance takes over */
        notifySevered(conv, model);
        return;
      }
      flushAssistant();
      console.log(`[turn] 回合完成 ${opts.label}（${conv}/${model}）`);
      broadcast({ type: 'turn-done', conv, model });
    } catch (e) {
      console.log(`[turn] 回合失败 ${opts.label}: ${String(e)}`);
      broadcast({ type: 'turn-done', conv, model, error: String(e) });
    } finally {
      /* Release by ownership: an epoch bump or supersession may happen between acquire and release, so only clear the lock we hold */
      if (running.get(key)?.turnId === turnId) running.delete(key);
      aborters.delete(key);
    }
  };

  return {
    submitTurn(conv, req) {
      for (const m of req.models) {
        if (running.has(`${conv}\u0000${bucketKeyOf(m, req.singleStream)}`)) return { error: 'turn in flight' };
      }
      /* The page-tool callback surface is indexed by column x callId and cannot route across models - single-model only */
      if (req.pageTools?.length && req.models.length !== 1) return { error: 'page tools require a single model' };
      const turnId = randomUUID();
      if (req.title) deps.upsertChat(conv, req.title);
      /* Conversation-level bypass is synced with the turn and persisted: on = every turn of this conversation (including background wakeups) is bypassed */
      const bypassIdx = approvals.bypassConvs.indexOf(conv);
      if (req.noApproval && bypassIdx < 0) {
        approvals.bypassConvs.push(conv);
        saveApprovals();
      } else if (!req.noApproval && bypassIdx >= 0) {
        approvals.bypassConvs.splice(bypassIdx, 1);
        saveApprovals();
      }
      for (const m of req.models) {
        const bucket = bucketKeyOf(m, req.singleStream);
        const abortable = new AbortController();
        void withVisitorKey(req.apiKey ?? '', () => runTurnCore(conv, m, {
          userMsg: { role: 'user', content: req.text, ...(req.images?.length ? { images: req.images } : {}) },
          system: req.system.map((content) => ({ role: 'system' as const, content })),
          tools: [
            ...buildTools(req.tools, conv, bucket, m, req.text, (link) => hangPageTool(conv, bucket, m, 'create_link', link), deps.isExpo()),
            ...(req.pageTools?.length ? buildPageTools(req.pageTools, conv, bucket, m) : []),
          ],
          label: 'page',
          sampling: req.sampling,
          contextTokens: req.contextTokens,
          ...(req.uiLocale ? { uiLocale: req.uiLocale } : {}),
          abortable,
          bucketKey: bucket,
          ...(req.apiKey ? { apiKey: req.apiKey } : {}),
          ...(req.noApproval ? { bypassApproval: true } : {}),
        }));
      }
      return { turnId };
    },
    runWakeupTurn(conv, model, prepare, apiKey) {
      /* The lock is acquired in a synchronous section: event consumption (prepare has an await inside) and skills assembly happen after acquiring - during the assembly window page submits are rejected as running, so there is no 'idle at check, double write at execution'. prepare is only called after the lock is acquired: a false return means the event was not taken (the caller retries next tick), so wakeup events are never lost. */
      /* Wakeup turns carry no submit flag: if the conversation already has a '*' bucket (assistant single stream), continue in it instead of splitting a new bucket */
      const singleBucket = deps.readTurns(conv, SINGLE_STREAM_BUCKET);
      const bucket = singleBucket !== null && singleBucket.length ? SINGLE_STREAM_BUCKET : model;
      const key = `${conv}\u0000${bucket}`;
      if (running.has(key)) return false;
      const turnId = randomUUID();
      running.set(key, { turnId, bucket });
      void (async () => {
        let text = '';
        try {
          text = (await prepare()).trim();
        } catch (e) {
          console.log(`[turn] 唤醒事件取走失败（${conv}/${model}）: ${String(e)}`);
        }
        if (!text) {
          /* Event taken concurrently or take failed: release the lock and exit (the event source replays on its own) */
          if (running.get(key)?.turnId === turnId) running.delete(key);
          return;
        }
        /* Wakeup turn assembly: research guide + task/action guide + skills index (one-line purpose + read_skill expands the body on demand). The EXPERIMENTS.md lessons head is injected by the shared core at the dialogue tail (cache-friendly), so it is not part of the system block here. Toolset = the full research set (workspace + research + home + standing query tools). */
        let skillsSystem = '';
        try {
          skillsSystem = buildSkillsSystem(await listSkills());
        } catch {
          /* Skill registry unreachable: skip injection; the read_skill tool still works */
        }
        if (!isCurrent()) return; /* Epoch bump: the lock dies with the old instance's closure; the new instance has an independent Map */
        await withVisitorKey(apiKey ?? '', () => runTurnCore(conv, model, {
          userMsg: { role: 'user', content: text },
          system: [
            /* Reply language follows the UI locale (read live from machine preferences); wakeup turns have no page-side assembly, so the instruction is added here */
            { role: 'system', content: replyLanguageSystem(deps.uiLocale()) },
            { role: 'system', content: RESEARCH_GUIDE },
            { role: 'system', content: HOME_SYSTEM },
            { role: 'system', content: WORKBENCH_GUIDE },
            ...(skillsSystem ? [{ role: 'system' as const, content: skillsSystem }] : []),
          ],
          tools: buildTools(
            ['read_skill', 'list_catalog', 'env_info', 'read_swift_source', 'workspace', 'research', 'home'],
            conv,
            bucket,
            model,
            text,
            /* create_* in wakeup turns also goes through suspension: the page replays the button on return and the model waits for the user's decision */
            (link) => hangPageTool(conv, bucket, model, 'create_link', link),
            deps.isExpo(),
          ),
          label: 'wakeup',
          ownedTurnId: turnId,
          bucketKey: bucket,
          ...(apiKey ? { apiKey } : {}),
        }));
      })();
      return true;
    },
    subscribe(conv, fn) {
      const set = listeners.get(conv) ?? new Set();
      set.add(fn);
      listeners.set(conv, set);
      return () => {
        set.delete(fn);
        if (!set.size) listeners.delete(conv);
      };
    },
    busy(conv, model) {
      /* Match against the real locked bucket: a single-stream turn ('*') counts as running for any model query */
      for (const [key, entry] of running) {
        if (key.startsWith(`${conv}\u0000`) && (entry.bucket === model || entry.bucket === SINGLE_STREAM_BUCKET)) return true;
      }
      return false;
    },
    busyConv(conv) {
      for (const key of running.keys()) if (key.startsWith(`${conv}\u0000`)) return true;
      return false;
    },
    busyModels(conv) {
      const out: string[] = [];
      for (const key of running.keys()) {
        if (key.startsWith(`${conv}\u0000`)) out.push(key.slice(conv.length + 1));
      }
      return out;
    },
    abortTurn(conv, model) {
      /* Abort all running columns of the conversation that match: same-model bucket + single-stream '*' bucket (the stop button does not care who the executor is) */
      const buckets = new Set<string>();
      for (const [key, entry] of running) {
        if (key.startsWith(`${conv}\u0000`) && (entry.bucket === model || entry.bucket === SINGLE_STREAM_BUCKET)) {
          aborters.get(key)?.abort();
          buckets.add(entry.bucket);
        }
      }
      /* Stopping also settles pending approvals: pending disappearing makes the engine poll finish as rejected, so unstarted tools no longer execute */
      const before = approvals.pending.length;
      approvals.pending = approvals.pending.filter((p) => !(p.conv === conv && buckets.has(p.model)));
      if (approvals.pending.length !== before) saveApprovals();
      /* Page-tool suspensions are settled too: otherwise the turn hangs on await forever and the button/card never disappears */
      for (const [key, entry] of [...pendingPageTools]) {
        if (!key.startsWith(`${conv}\u0000`)) continue;
        const bucket = key.slice(conv.length + 1).split('\u0000')[0];
        if (buckets.has(bucket)) {
          pendingPageTools.delete(key);
          entry.resolve(`The user stopped the turn; page tool ${entry.name} was not executed.`);
        }
      }
    },
    retire(conv) {
      retired.add(conv);
      for (const model of this.busyModels(conv)) this.abortTurn(conv, model);
    },
    listPendingApprovals(conv: string) {
      return approvals.pending.filter((p) => p.conv === conv);
    },
    resolvePageTool(conv, model, callId, result) {
      /* callId is a globally unique UUID: locate by conv + callId without bucket-key inference (still settles after a model switch) */
      const suffix = `\u0000${callId}`;
      for (const [key, entry] of pendingPageTools) {
        if (key.startsWith(`${conv}\u0000`) && key.endsWith(suffix)) {
          pendingPageTools.delete(key);
          entry.resolve(result);
          return true;
        }
      }
      return false;
    },
    listPendingPageTools(conv, model) {
      /* Without model, return all pending calls of the conversation; with it, filter by the real executing model (executor is returned with each entry) */
      const out: { id: string; name: string; arguments: string; executor?: string }[] = [];
      for (const [key, entry] of pendingPageTools) {
        if (!key.startsWith(`${conv}\u0000`)) continue;
        if (model && entry.executor !== model) continue;
        out.push({ id: key.split('\u0000')[2], name: entry.name, arguments: entry.arguments, executor: entry.executor });
      }
      return out;
    },
    listAllowedCommands() {
      return [...approvals.allowed];
    },
    resolveApproval(id, approve, alwaysAllow) {
      const idx = approvals.pending.findIndex((p) => p.id === id);
      if (idx < 0) return false;
      const [req] = approvals.pending.splice(idx, 1);
      resolvedDecisions.set(id, approve);
      if (approve && alwaysAllow && req.command) {
        if (!approvals.allowed.includes(req.command)) approvals.allowed.push(req.command);
      }
      saveApprovals();
      return true;
    },
    addAllowedCommand(command) {
      if (!approvals.allowed.includes(command)) {
        approvals.allowed.push(command);
        saveApprovals();
      }
    },
    isBypassed(conv) {
      return approvals.bypassConvs.includes(conv);
    },
    setBypass(conv, on) {
      const idx = approvals.bypassConvs.indexOf(conv);
      if (on && idx < 0) {
        approvals.bypassConvs.push(conv);
        saveApprovals();
      } else if (!on && idx >= 0) {
        approvals.bypassConvs.splice(idx, 1);
        saveApprovals();
      }
    },
  };
}

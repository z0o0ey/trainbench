// Copyright (c) ModelScope Contributors. All rights reserved.

/** TrainBench backend client for Research sessions. The backend is a vite middleware (~/.trainbench/research.json persistence + watcher state transitions + event queue). Events are take-and-delete: the chat page polls with consume=1 and injects the result as a synthetic message to wake the main model; events queue up server-side while the page is closed and are delivered at once on return. */

import { apiBase, apiFetch } from './base';
import type { MessageKey } from '../i18n/static';
import { tStatic } from '../i18n/static';

export interface ResearchMetric {
  kind: 'evalscope' | 'custom';
  dataset: string;
  metricName: string;
  limit?: number;
  judge?: string;
}

export interface ResearchTrainConfig {
  taskType: 'sft' | 'pt' | 'rl';
  tuner: 'full' | 'lora' | 'trainable_tokens';
  params: Record<string, string | number | boolean>;
  gpus?: number[];
  gpuCount?: number;
  /** Ray cluster address (effective when params.mode='ray'); empty = local cluster (auto) */
  rayAddress?: string;
  plugins?: string[];
}

export interface ResearchIteration {
  index: number;
  dataVersion?: string;
  trainTaskId?: string;
  evalTaskId?: string;
  score?: number;
  note?: string;
  /** Watcher dedup field: names of checkpoints already evaluated in parallel mode (echoed as-is when the group is returned) */
  evaluatedCkpt?: string;
  /** Watcher dedup field: the last eval step already recorded in during mode */
  lastEvalStep?: number;
}

export type ResearchStatus =
  | 'preparing'
  | 'training'
  | 'evaluating'
  | 'deciding'
  | 'done'
  | 'escalated'
  | 'stopped';

/** Status badge text (shared by the research list and the chat-side binding badge): i18n key, rendered with t() */
export const RESEARCH_STATUS_LABELS: Record<ResearchStatus, MessageKey> = {
  preparing: 'rs.preparing',
  training: 'rs.training',
  evaluating: 'rs.evaluating',
  deciding: 'rs.deciding',
  done: 'rs.done',
  escalated: 'rs.escalated',
  stopped: 'rs.stopped',
};

export interface ResearchSession {
  id: string;
  convId: string;
  modelId: string;
  /** Research short name (chosen by the AI in create_research); falls back to goal for display */
  name?: string;
  /** Short name origin: ai = initial AI name (translated); user = renamed (via UI or by the AI on the user's behalf, exempt from translation) */
  nameBy?: 'ai' | 'user';
  goal: string;
  baseModel: string;
  dataDir: string;
  evalPlan: {
    mode: 'during' | 'checkpoint' | 'parallel';
    metric: ResearchMetric;
    threshold: number;
    direction: 'higher' | 'lower';
  };
  budget: { maxIterations: number };
  trainConfig?: ResearchTrainConfig;
  status: ResearchStatus;
  iterations: ResearchIteration[];
  /** Wakeup event queue: deleted once taken by the chat page's poll */
  events: Array<{ at: string; kind: string; text: string }>;
  /** Event history (append-only): display source of the research page event stream */
  eventLog: Array<{ at: string; kind: string; text: string }>;
  /** Merge-window stamp for the wakeup queue (earliest still-pending event arrival; server-maintained, stripped from every API response - present in the type only to mirror the on-disk session shape) */
  firstPendingAt?: number;
  /** Isolation-window stamp for the wakeup queue (latest pending event arrival; refreshed on every enqueue, cleared on drain; server-maintained, stripped from every API response - present in the type only to mirror the on-disk session shape) */
  lastPendingAt?: number;
  /** Stall sentinel bookkeeping (maintained by the server every 2s): stallSince set = no in-flight task and non-terminal state (reset while a training/eval/script/headless turn is running); lastStallAt = the last stall wakeup time (1h cooldown). The chat badge uses this to show the next auto-wakeup time in a silent period. */
  stallSince?: number;
  lastStallAt?: number;
  /** Whether the terminal-state save-script reminder was already pushed (dedup flag so the watcher event and the update_research terminal hook push only once; server-maintained) */
  saveReminded?: boolean;
  createdAt: string;
  /** Last activity time (refreshed by the server on events/bookkeeping/maintenance); the list is sorted by it descending, falling back to createdAt */
  updatedAt?: string;
}

/** List shape (without events / eventLog) */
export type ResearchSummary = Omit<ResearchSession, 'events' | 'eventLog'>;

export async function listResearch(): Promise<ResearchSummary[]> {
  const res = await apiFetch(apiBase() + '/api/research');
  if (!res.ok) throw new Error(tStatic('api.loadResearchListFailed', { status: res.status }));
  return (await res.json()).sessions;
}

export async function getResearch(id: string): Promise<ResearchSession> {
  const res = await apiFetch(`${apiBase()}/api/research/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error((await res.json()).error ?? tStatic('api.loadFailed'));
  return (await res.json()).session;
}

export async function createResearch(input: {
  convId: string;
  modelId: string;
  /** Research short name (required by the create_research schema; after server trim, empty falls back to goal for display) */
  name?: string;
  goal: string;
  baseModel: string;
  dataDir?: string;
  evalPlan: {
    mode: 'during' | 'checkpoint' | 'parallel';
    metric: ResearchMetric;
    threshold: number;
    direction: 'higher' | 'lower';
  };
  budget: { maxIterations: number };
  trainConfig?: ResearchTrainConfig;
}): Promise<ResearchSession> {
  const res = await apiFetch(apiBase() + '/api/research', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? tStatic('api.createFailed'));
  return (await res.json()).session;
}

export async function updateResearch(
  id: string,
  patch: {
    /* Wakeup binding rebinding: the session/column that maintains the research (auto-attached by the update_research tool) receives training/script completion events; heals binding drift when the user resumes research in another session */
    convId?: string;
    modelId?: string;
    /* Research short name: shared by the UI rename dialog and the update_research tool; empty string clears it (display falls back to goal) */
    name?: string;
    goal?: string;
    baseModel?: string;
    dataDir?: string;
    status?: ResearchStatus;
    budget?: { maxIterations: number };
    iterations?: ResearchIteration[];
    /** Incremental ledger merge (update_research): field-level merge by index; entries/fields not mentioned survive as-is; entries carrying only an index are dropped */
    iterationsUpsert?: Array<Partial<ResearchIteration> & { index: number }>;
    trainConfig?: ResearchTrainConfig;
  },
  /* scriptSaveHint: the terminal-state save reminder instruction returned by the server on a non-terminal -> done/escalated transition when the research has attached scripts (model-driven research does not close out through watcher events, so the update_research receipt is the only delivery channel); optional for the caller to consume. */
  opts?: { onScriptSaveHint?: (hint: string) => void },
): Promise<ResearchSession> {
  const res = await apiFetch(`${apiBase()}/api/research/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? tStatic('api.updateFailed'));
  const body = (await res.json()) as { session: ResearchSession; scriptSaveHint?: string };
  if (body.scriptSaveHint) opts?.onScriptSaveHint?.(body.scriptSaveHint);
  return body.session;
}

/** Take and delete: returns the events taken this time (only one concurrent poll gets them) */
export async function consumeResearchEvents(
  id: string,
): Promise<Array<{ at: string; kind: string; text: string }>> {
  const res = await apiFetch(`${apiBase()}/api/research/${encodeURIComponent(id)}/events?consume=1`);
  if (!res.ok) throw new Error(tStatic('api.readEventsFailed', { status: res.status }));
  return (await res.json()).events;
}

/** Stop a research session: only detaches the watcher; does not stop training/eval (use their task pages) */
export async function stopResearch(id: string): Promise<void> {
  const res = await apiFetch(`${apiBase()}/api/research/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(tStatic('api.stopFailed', { status: res.status }));
}

/** Delete a research session (hard delete): the archive entry and the session's own data directory (research/<id>/) are removed together */
export async function deleteResearch(id: string): Promise<void> {
  const res = await apiFetch(`${apiBase()}/api/research/${encodeURIComponent(id)}?purge=1`, { method: 'DELETE' });
  if (!res.ok) throw new Error(tStatic('api.deleteFailed', { status: res.status }));
}

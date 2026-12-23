// Copyright (c) ModelScope Contributors. All rights reserved.

/** Synthetic message for wakeup events, shared by the page (ChatPage dual pump) and the server-side headless runner: the same text keeps the model's view identical under browser and server driving. */
import type { ChatMessage, ToolCall } from '../api/models';
import type { ResearchSession } from '../api/research';

export const WAKEUP_PREFIX = '[Auto Research wakeup]';

/* Synthetic message for Research event wakeups: several events merged into one user message (the backlog accumulated while the page was closed is delivered at once on reopen). A closing action hint supplies context; the conversation may have no Auto Research context when events arrive. */
export function composeWakeupMessage(s: ResearchSession, events: ResearchSession['events']): string {
  return [
    `${WAKEUP_PREFIX} Auto Research session ${s.id} - ${s.goal}`,
    ...events.map((e) => `- [${e.kind}] ${e.text}`),
    'Decide by the Auto Research guide: read the latest session before touching Auto Research records; if the target is not met, continue with Challenger iteration or resume, and ask the user directly when a decision is theirs to make.',
  ].join('\n');
}

/** Synthetic message for script-finished events (background scripts of Auto Research/code mode; same shape for headless and page) */
export function composeScriptWakeupMessage(events: { text: string; modelId?: string }[]): string {
  return events.map((e) => `[Script event] ${e.text}`).join('\n\n');
}

/** View-only archive of closed-iteration tool receipts. The replayed history is the dominant token cost, and closed iterations' receipts are dead weight there: their information value (scores, notes, task ids) has already settled into the ledger and event texts the model carried away, while the raw text would be replayed by every following turn. Rules, in three sentences: (1) the latest research wakeup user message (including the just-injected one) marks the iteration boundary; history without one is not a research loop and is untouched. (2) Before the boundary, every tool receipt collapses to a one-line archive with the tool name, args head and original size, keeping the toolCallId so protocol pairing survives. (3) Inside the boundary, the trailing turn group (the last assistant with tool calls plus everything after it) is kept whole - the model may be acting on that very output (e.g. reading the score off a just-finished scoring script receipt); past the boundary nothing is protected, since the next wakeup means the previous iteration has closed. Pure view transform: disk originals stay untouched, so every turn rebuilds from the persisted history; archive lines are recognized and left untouched, so the transform is idempotent even when applied twice. */
export function archiveResearchReceipts(history: ChatMessage[]): ChatMessage[] {
  let boundary = -1;
  for (let i = 0; i < history.length; i++) {
    const m = history[i];
    if (m.role === 'user' && m.content.startsWith(WAKEUP_PREFIX)) boundary = i;
  }
  if (boundary < 0) return history;
  let protectFrom = history.length;
  for (let i = history.length - 1; i >= boundary; i--) {
    const m = history[i];
    if (m.role === 'assistant' && m.toolCalls?.length) {
      protectFrom = i;
      break;
    }
  }
  const calls = new Map<string, ToolCall>();
  for (const m of history) {
    if (m.role === 'assistant' && m.toolCalls?.length) {
      for (const c of m.toolCalls) calls.set(c.id, c);
    }
  }
  return history.map((m, i) => {
    if (m.role !== 'tool' || i >= boundary || i >= protectFrom || m.content.startsWith('[archived: ')) return m;
    const call = m.toolCallId ? calls.get(m.toolCallId) : undefined;
    const args = String(call?.arguments ?? '').trim();
    const brief = args.length > 80 ? `${args.slice(0, 80)}…` : args;
    return {
      ...m,
      content: `[archived: ${call?.name ?? 'tool'}(${brief}) — original ${m.content.length} chars; outcome already recorded in the ledger/events, re-fetch the tool on demand]`,
    };
  });
}

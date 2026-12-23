// Copyright (c) ModelScope Contributors. All rights reserved.

/** Backend client for model config and chat. The backend is the swift-api middleware in the vite dev server (see vite.config.ts): config lives in ~/.trainbench/models.json on the running machine (TRAINBENCH_HOME overrides the root); keys only exist server-side: the list endpoint returns masks and chat is relayed by the server. */

import { apiBase, apiFetch, sessionKeyHeader } from './base';
import { tStatic } from '../i18n/static';

/** Model connection config. apiKey is always a mask or empty string on the frontend */
export interface ModelConfig {
  /** User-chosen name, also the value of the model field in chat requests */
  id: string;
  /** Root URL of an OpenAI-compatible service, e.g. https://api.openai.com/v1 */
  baseUrl: string;
  apiKey?: string;
  /** Real remote model name */
  model: string;
  /** twinkle-server LoRA the connection uses by default (twinkle:// path or hub id); a request adapter_uri wins */
  adapterUri?: string;
  note?: string;
  /** Liveness probe result for local deploy entries (backend probes only entries whose note marks a swift deploy); remote APIs are not probed */
  alive?: boolean;
  /** Exhibition mode: the entry belongs to this visitor's own in-memory connections (editable); machine-side entries are read-only */
  own?: boolean;
}

/** Real token usage reported by the server for one chat round (usage chunk of the final chunk; absent when the upstream does not honour stream_options.include_usage). Persisted on assistant messages for observation - toOpenAiShape does not carry it (it must never enter a request body). */
export interface ChatUsage {
  /** usage.prompt_tokens of the round: the whole request body including history replay - the billing-view input */
  input?: number;
  /** usage.completion_tokens of the round */
  output?: number;
  /** usage.prompt_tokens_details.cached_tokens: the prefix the upstream served from cache (billed at a discount) */
  cached?: number;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  /** Image attachments of a user message (data URLs). Turned into the image_url part of OpenAI multimodal content arrays on request; the render layer uses them directly as <img> src. */
  images?: string[];
  /** Chain of thought. Assistant messages only; absent for non-thinking models */
  reasoning?: string;
  /** Web search source list. User messages only; present only when search was enabled and returned results */
  sources?: { title: string; url: string }[];
  /** Tool calls initiated by an assistant message (simplified shape, converted to the OpenAI three-level shell on request) */
  toolCalls?: ToolCall[];
  /** Call id of the role='tool' result message */
  toolCallId?: string;
  /** Non-fatal notices (single-turn context truncation etc.). Assistant messages only; display only. toOpenAiShape does not carry them: a notice folded into the content would persist in history, be repeated by the model, and be persisted again, forming a self-amplifying loop. */
  notice?: string;
  /** Real server-reported usage of the round that produced this assistant message (observation only; never sent upstream). Absent when the upstream does not report usage. */
  usage?: ChatUsage;
}

/** One tool call. arguments is a JSON string (parameter values are all strings) */
export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

export async function listModels(): Promise<ModelConfig[]> {
  const res = await apiFetch(apiBase() + '/api/models');
  if (!res.ok) throw new Error(tStatic('api.loadModelsFailed', { status: res.status }));
  const data = (await res.json()) as { models: ModelConfig[] };
  return data.models;
}

export async function saveModel(config: ModelConfig): Promise<void> {
  /* apiFetch carries the session token: in exhibition mode the server stores the entry under this visitor instead of the machine-side file */
  const res = await apiFetch(apiBase() + '/api/models', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? tStatic('api.saveFailed'));
}

export async function deleteModel(id: string): Promise<void> {
  const res = await apiFetch(`${apiBase()}/api/models?id=${encodeURIComponent(id)}`, { method: 'DELETE' });
  // Pass the server's rejection message through (e.g. 409 for a live deploy), same convention as saveModel
  if (!res.ok) throw new Error((await res.json()).error ?? tStatic('api.deleteFailed', { status: res.status }));
}

/* Home default model list (GET /api/ms-models): the server PUTs to dolphin, which picks the top-ranked entry of each of DeepSeek/Kimi/Qwen; default is the overall top one. When dolphin is unreachable or no family matches, the server returns an empty list (no hard-coded models injected) and the frontend merges nothing extra. */
export interface MsDefaultModels {
  models: { model: string; label: string }[];
  default: string;
}

export async function listMsModels(opts: { apiKey?: string | null } = {}): Promise<MsDefaultModels> {
  /* The server lists only the candidates that answer a real chat request; that probe needs a token (the visitor's in expo, sent here; the machine-side one in normal mode) */
  const res = await fetch(apiBase() + '/api/ms-models', { headers: sessionKeyHeader(opts.apiKey) });
  if (!res.ok) throw new Error(tStatic('api.readDefaultModelsFailed', { status: res.status }));
  return (await res.json()) as MsDefaultModels;
}

/** MS inference service base (used to decide ownership of default-list entries and manually added entries) */
const MS_INFERENCE_URL = 'https://api-inference.modelscope.cn/v1';

/** Merge the default list with models.json entries for the dropdown: MS inference entries (host=api-inference) first; a manually added same-source entry whose remote model name collides with a popular entry replaces it -- the user's custom name/notes survive and each model shows once; non-overlaps follow as usual (3+n). The return value also carries the mapped default: when the official default points at a model replaced by a manual entry, the manual entry's id is emitted instead, so the default selection never dangles on a name absent from the dropdown. */
export function mergeMsModels(
  ms: MsDefaultModels | null,
  configs: ModelConfig[],
): { models: ModelConfig[]; default: string } {
  const msConfigs: ModelConfig[] = (ms?.models ?? []).map((m) => ({
    id: m.model,
    baseUrl: MS_INFERENCE_URL,
    model: m.model,
  }));
  const isMsInference = (c: ModelConfig) => {
    try {
      return new URL(c.baseUrl).host === 'api-inference.modelscope.cn';
    } catch {
      return false;
    }
  };
  const manualByModel = new Map(configs.filter(isMsInference).map((c) => [c.model, c]));
  /* Front section: walk popular entries one by one -- a same-name manual entry replaces the official one */
  const front = msConfigs.map((hot) => manualByModel.get(hot.model) ?? hot);
  /* default mapping: when a manual entry with the same remote model name as the official default exists, the selection follows the manual id */
  const dManual = ms?.default ? configs.find((c) => isMsInference(c) && c.model === ms.default) : undefined;
  /* Back section: manual entries already consumed by a replacement do not appear again; the rest stay as-is (non-same-source entries unaffected) */
  const used = new Set(front.map((c) => c.model));
  const rest = configs.filter((c) => !(isMsInference(c) && used.has(c.model)));
  return { models: [...front, ...rest], default: dManual ? dManual.id : ms?.default ?? '' };
}

/** Splits chain-of-thought out of the content stream (Qwen3-style thinking models). Stream shape is think -> think-end -> content: the open tag is usually implicit from the prompt and not visible in deltas, while the closing tag always precedes content, so content starts in "thinking" mode and switches on the closing tag (or an explicit open tag); tags themselves are swallowed. Tags may straddle SSE chunks, so a trailing partial tag is held until the next chunk. Non-thinking models have no tags, so their whole content lands in the think bucket until finish() moves it back. If the server already emits a separate reasoning_content delta field, content passes through untouched. */
const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';

/** The two outputs of one split delta; empty string = nothing on that channel in this chunk */
export interface DeltaParts {
  content: string;
  reasoning: string;
  /** Complete tool calls split out of the content stream in this chunk */
  toolCalls?: ToolCall[];
}

class ThinkSplitter {
  private mode: 'reasoning' | 'content' = 'reasoning';
  private pending = '';
  private sawTag = false;
  private passthrough = false;

  feed(reasoningText: string, contentText: string): DeltaParts {
    if (reasoningText) this.passthrough = true;
    if (this.passthrough) return { content: contentText, reasoning: reasoningText };

    let buf = this.pending + contentText;
    this.pending = '';
    let content = '';
    let reasoning = '';
    for (;;) {
      /* Whichever tag comes first is handled: the open tag enters thinking, the closing tag returns to content */
      const openAt = buf.indexOf(THINK_OPEN);
      const closeAt = buf.indexOf(THINK_CLOSE);
      const at = openAt >= 0 && (closeAt < 0 || openAt < closeAt) ? openAt : closeAt;
      if (at < 0) {
        /* No complete tag: hold the tail if it is a prefix of either tag until the next chunk; emit the rest */
        let hold = 0;
        for (let n = Math.min(THINK_CLOSE.length - 1, buf.length); n > 0; n--) {
          const tail = buf.slice(buf.length - n);
          if (THINK_OPEN.startsWith(tail) || THINK_CLOSE.startsWith(tail)) {
            hold = n;
            break;
          }
        }
        const seg = buf.slice(0, buf.length - hold);
        if (this.mode === 'reasoning') reasoning += seg;
        else content += seg;
        this.pending = buf.slice(buf.length - hold);
        return { content, reasoning };
      }
      const tag = at === openAt ? THINK_OPEN : THINK_CLOSE;
      const seg = buf.slice(0, at);
      if (this.mode === 'reasoning') reasoning += seg;
      else content += seg;
      buf = buf.slice(at + tag.length);
      this.mode = tag === THINK_OPEN ? 'reasoning' : 'content';
      this.sawTag = true;
    }
  }

  /** Stream end: the held tail can no longer become a complete tag; flush it per the current mode (not via feed, which would hold it again) */
  finish(): DeltaParts {
    const text = this.pending;
    this.pending = '';
    return this.mode === 'reasoning'
      ? { content: '', reasoning: text }
      : { content: text, reasoning: '' };
  }
}

/* Tool call block splitter: chained after ThinkSplitter, consuming only its content channel. The deploy gateway renders request tools into the template, but vLLM has no auto tool choice enabled, so the model writes calls in Qwen native form directly into content: a tool_call tag pair wrapping a function-name tag plus parameter tag pairs, then the (usually empty) trailing content; an eos literal occasionally slips in at stream end and is stripped too. Blocks may straddle SSE chunks: unclosed blocks are buffered, and a content tail that could be half an opening tool_call tag or half an eos literal is held for the next chunk. Tag literals are assembled from code points instead of being written into source: this repo's edit pipeline silently rewrites them, so the assembled ones are the only trusted source. */
const CODE = (...codes: number[]) => String.fromCharCode(...codes);
const TOOL_OPEN = CODE(60, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62);
const TOOL_CLOSE = CODE(60, 47, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62);
const FUNC_HEAD = CODE(60, 102, 117, 110, 99, 116, 105, 111, 110, 61);
const PARAM_HEAD = CODE(60, 112, 97, 114, 97, 109, 101, 116, 101, 114, 61);
const PARAM_CLOSE = CODE(60, 47, 112, 97, 114, 97, 109, 101, 116, 101, 114, 62);
const EOS_TOKEN = CODE(60, 124, 105, 109, 95, 101, 110, 100, 124, 62);
const GT = CODE(62);

class ToolCallSplitter {
  private buf = '';
  private block: string | null = null;
  private seq = 0;

  feed(text: string): { content: string; toolCalls?: ToolCall[] } {
    if (this.block !== null) this.block += text;
    else this.buf += text;
    const toolCalls: ToolCall[] = [];
    let content = '';
    /* Pending block: emit the call once the closing tag arrives; text after the block returns to the content buffer */
    if (this.block !== null) {
      const close = this.block.indexOf(TOOL_CLOSE);
      if (close < 0) return { content };
      const inner = this.block.slice(0, close);
      this.buf = this.block.slice(close + TOOL_CLOSE.length) + this.buf;
      this.block = null;
      const call = this.parseBlock(inner);
      if (call) toolCalls.push(call);
    }
    for (;;) {
      const eos = this.buf.indexOf(EOS_TOKEN);
      if (eos >= 0) {
        content += this.buf.slice(0, eos);
        this.buf = this.buf.slice(eos + EOS_TOKEN.length);
        continue;
      }
      const open = this.buf.indexOf(TOOL_OPEN);
      if (open < 0) {
        let hold = 0;
        for (let n = Math.min(TOOL_OPEN.length - 1, this.buf.length); n > 0; n--) {
          const t = this.buf.slice(this.buf.length - n);
          if (TOOL_OPEN.startsWith(t) || EOS_TOKEN.startsWith(t)) {
            hold = n;
            break;
          }
        }
        content += this.buf.slice(0, this.buf.length - hold);
        this.buf = this.buf.slice(this.buf.length - hold);
        return toolCalls.length ? { content, toolCalls } : { content };
      }
      content += this.buf.slice(0, open);
      const after = this.buf.slice(open + TOOL_OPEN.length);
      this.buf = '';
      const close = after.indexOf(TOOL_CLOSE);
      if (close >= 0) {
        /* Block complete within one chunk: parse in place and keep scanning the remaining text */
        const inner = after.slice(0, close);
        this.buf = after.slice(close + TOOL_CLOSE.length);
        const call = this.parseBlock(inner);
        if (call) toolCalls.push(call);
        continue;
      }
      this.block = after;
      return toolCalls.length ? { content, toolCalls } : { content };
    }
  }

  /** Stream end: flush the held partial-tag tail as content; an unclosed block will never complete, so drop it */
  finish(): string {
    const text = this.buf;
    this.buf = '';
    this.block = null;
    return text;
  }

  private parseBlock(inner: string): ToolCall | undefined {
    const fi = inner.indexOf(FUNC_HEAD);
    if (fi < 0) return undefined;
    let rest = inner.slice(fi + FUNC_HEAD.length);
    const nameEnd = rest.indexOf(GT);
    if (nameEnd < 0) return undefined;
    const name = rest.slice(0, nameEnd).trim();
    rest = rest.slice(nameEnd + 1);
    const args: Record<string, string> = {};
    for (;;) {
      const pi = rest.indexOf(PARAM_HEAD);
      if (pi < 0) break;
      rest = rest.slice(pi + PARAM_HEAD.length);
      const keyEnd = rest.indexOf(GT);
      if (keyEnd < 0) break;
      const key = rest.slice(0, keyEnd).trim();
      rest = rest.slice(keyEnd + 1);
      const pc = rest.indexOf(PARAM_CLOSE);
      if (pc < 0) break;
      let val = rest.slice(0, pc);
      if (val.startsWith('\n')) val = val.slice(1);
      if (val.endsWith('\n')) val = val.slice(0, -1);
      args[key] = val;
      rest = rest.slice(pc + PARAM_CLOSE.length);
    }
    if (!name) return undefined;
    return {
      id: `call_${Date.now().toString(36)}_${++this.seq}`,
      name,
      arguments: JSON.stringify(args),
    };
  }
}

/** Simplified message shape in turns -> OpenAI request body shape (tool result messages and assistant messages with calls) */
function toOpenAiShape(m: ChatMessage) {
  if (m.role === 'tool') {
    return { role: 'tool', tool_call_id: m.toolCallId, content: m.content };
  }
  if (m.role === 'assistant' && m.toolCalls?.length) {
    return {
      role: 'assistant',
      content: m.content,
      tool_calls: m.toolCalls.map((c) => ({
        id: c.id,
        type: 'function',
        function: { name: c.name, arguments: c.arguments },
      })),
    };
  }
  /* User messages with images become OpenAI multimodal shape: content turns from a string into a text + image_url segment array consumed in order by multimodal models. */
  if (m.role === 'user' && m.images?.length) {
    return {
      role: 'user',
      content: [
        ...(m.content ? [{ type: 'text', text: m.content }] : []),
        ...m.images.map((url) => ({ type: 'image_url', image_url: { url } })),
      ],
    };
  }
  return { role: m.role, content: m.content };
}

/** Streaming chat: POST /api/chat/completions (standard OpenAI protocol, SSE). onDelta fires per delta (split content / reasoning / toolCalls); onError fires on error text at the end. Sampling options are standard OpenAI fields passed through, and tools are passed through too (the deploy gateway renders them into the template). Returns all tool calls made by the model in this stream and the final finish_reason: empty toolCalls no longer means natural end; finish_reason="length" means the reply was cut by max_tokens (chain-of-thought and content share the budget, and content gets nothing when thinking eats it all), so callers must distinguish final turn from truncation. apiKey is the session channel for demo mode: the server authenticates default models absent from models.json via the x-swift-api-key header (the token lives only in browser memory); omit it in normal mode, behavior unchanged. signal is the stop channel: on abort fetch/read throws AbortError, swallowed here; the tails held by the splitters are flushed and the call returns normally, so received deltas are kept and callers need not distinguish stop from natural end. A failed request (network refusal) and an upstream 5xx each retry once (800ms backoff); an interruption after the stream started is not retried, since replaying would duplicate deltas already delivered. */
export async function streamChat(
  modelId: string,
  messages: ChatMessage[],
  onDelta: (parts: DeltaParts) => void,
  options?: {
    temperature?: number;
    topP?: number;
    maxTokens?: number;
    tools?: unknown[];
    apiKey?: string;
    /** twinkle-server LoRA for this request (adapter_uri in the body: twinkle:// path or hub id); the turn engine carries it on its sampling object */
    adapterUri?: string;
    signal?: AbortSignal;
  },
): Promise<{ toolCalls: ToolCall[]; finishReason?: string; promptTokens?: number; completionTokens?: number; cachedTokens?: number }> {
  /* Stall watchdog: an upstream black hole (after connect: no response headers, no bytes, no disconnect) hangs fetch/read forever without any error, leaving the UI spinning. Two timeouts: headers not arriving (normal SSE returns them within seconds) and a long zero-byte stretch mid-stream (thinking models stream deltas continuously, so long silence means the link is dead). On trigger, abort the connection and throw explicitly so the error card prompts a resend. Shares the abort channel with the stop button; the stalled flag distinguishes user stop (silent return with received deltas) from timeout (flush then throw). */
  const HEADERS_STALL_MS = 120_000;
  const CHUNK_STALL_MS = 300_000;
  const ac = new AbortController();
  options?.signal?.addEventListener('abort', () => ac.abort(), { once: true });
  let stalled: 'headers' | 'chunk' | null = null;
  let stallTimer: ReturnType<typeof setTimeout> | undefined;
  const armStall = (ms: number, phase: 'headers' | 'chunk') => {
    clearTimeout(stallTimer);
    stallTimer = setTimeout(() => {
      stalled = phase;
      ac.abort();
    }, ms);
  };
  const disarmStall = () => clearTimeout(stallTimer);
  const stallError = () =>
    stalled === 'headers'
      ? new Error(tStatic('api.stallHeaders', { model: modelId, seconds: HEADERS_STALL_MS / 1000 }))
      : new Error(tStatic('api.stallChunk', { model: modelId, minutes: CHUNK_STALL_MS / 60_000 }));
  /* stream_options.include_usage asks the server to append a usage chunk after the last delta; a server rejecting the field answers 400 and the request is resent once without it (usage then absent = no calibration, everything else unchanged) */
  let withUsage = true;
  const doPost = () =>
    fetch(apiBase() + '/api/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...sessionKeyHeader(options?.apiKey),
      },
      body: JSON.stringify({
        model: modelId,
        messages: messages.map(toOpenAiShape),
        stream: true,
        ...(withUsage ? { stream_options: { include_usage: true } } : {}),
        ...(options?.tools ? { tools: options.tools } : {}),
        /* Always sent once chosen: '' is the bare base model and overrides a connection default */
        ...(options?.adapterUri !== undefined ? { adapter_uri: options.adapterUri } : {}),
        ...(options?.temperature !== undefined && { temperature: options.temperature }),
        ...(options?.topP !== undefined && { top_p: options.topP }),
        ...(options?.maxTokens !== undefined && { max_tokens: options.maxTokens }),
      }),
      signal: ac.signal,
    });
  let res: Response;
  try {
    try {
      armStall(HEADERS_STALL_MS, 'headers');
      res = await doPost();
    } catch (e) {
      if ((e as { name?: string })?.name === 'AbortError') throw e;
      await new Promise((r) => setTimeout(r, 800));
      /* If the retry fails too, let it throw; the upper layer renders the error card */
      armStall(HEADERS_STALL_MS, 'headers');
      res = await doPost();
    }
    if (res.status === 400 && withUsage) {
      withUsage = false;
      armStall(HEADERS_STALL_MS, 'headers');
      res = await doPost();
    }
    if (res.status >= 500) {
      await new Promise((r) => setTimeout(r, 800));
      armStall(HEADERS_STALL_MS, 'headers');
      res = await doPost();
    }
  } catch (e) {
    /* A watchdog abort becomes an explicit timeout error (black-hole requests do not self-heal in 800ms, so no retry); a user stop keeps the original semantics: AbortError propagates as is and the caller wraps up silently */
    if ((e as { name?: string })?.name === 'AbortError' && stalled) throw stallError();
    throw e;
  } finally {
    disarmStall();
  }
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => '');
    throw new Error(text || tStatic('api.requestFailed', { status: res.status }));
  }

  const splitter = new ThinkSplitter();
  const toolSplitter = new ToolCallSplitter();
  const toolCalls: ToolCall[] = [];
  /* Final-turn signal: the last non-empty finish_reason in the stream (stop / length / tool_calls...) */
  let finishReason: string | undefined;
  /* Real prompt token count of this request (usage.prompt_tokens of the final chunk, present only when the server honours stream_options.include_usage); undefined = not reported, the caller must not rely on it */
  let promptTokens: number | undefined;
  /* Output and cache-served prefix of the same usage chunk (observation channel; the cache figure exists only on upstreams that report prompt_tokens_details) */
  let completionTokens: number | undefined;
  let cachedTokens: number | undefined;
  /* Standard OpenAI streaming tool call channel: delta.tool_calls[] are keyed by index, id and function.name arrive in the first piece, arguments are appended piece by piece. Remote OpenAI-compatible APIs (e.g. api-inference) use this channel; the local deploy gateway writes calls as Qwen native tags into content for ToolCallSplitter. Both channels coexist, usually only one is active per stream, and parsing both does not duplicate (different sources). */
  const stdCalls = new Map<number, { id: string; name: string; args: string }>();
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let done = false;
  /* Heartbeat-immune in-stream watchdog: the deadline only advances on bytes carrying data: lines; SSE keep-alive comment frames (": ping") do not count. Otherwise an upstream that finished its content but never sends [DONE], kept alive by heartbeats, can hang a turn forever: the UI stays in streaming state and script/research wakeup continuation is silently blocked by the send guard (the overnight-stall shape). uses includes instead of per-line prefix checks: for a data line torn across chunks, its "data:" prefix is in the earlier half. */
  let dataDeadline = Date.now() + CHUNK_STALL_MS;
  try {
    for (; !done;) {
      armStall(Math.max(1, dataDeadline - Date.now()), 'chunk');
      const r = await reader.read();
      disarmStall();
      done = r.done;
      if (r.value) {
        const text = decoder.decode(r.value, { stream: true });
        /* A continuation piece also counts as progress: if the unfinished half line in the buffer starts with data:, this piece continues the same event (later pieces of an overlong event carry no prefix; do not mistake them for heartbeats) */
        const midDataEvent = /^data:/.test(buffer);
        if (text.includes('data:') || midDataEvent) dataDeadline = Date.now() + CHUNK_STALL_MS;
        buffer += text;
      }
      // SSE events are separated by blank lines; a line may be data: / a comment / blank
      const events = buffer.split('\n');
      buffer = events.pop() ?? '';
      for (const line of events) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === '[DONE]') {
          done = true;
          break;
        }
        /* parse gets its own try: the bare catch below only tolerates "half a JSON"; a business error (upstream error chunk) thrown in the same try would be swallowed and the fix becomes a no-op */
        type Delta = { reasoning_content?: unknown; content?: unknown; tool_calls?: unknown };
        let chunk: {
          error?: unknown;
          usage?: { prompt_tokens?: unknown; completion_tokens?: unknown; prompt_tokens_details?: { cached_tokens?: unknown } };
          choices?: { finish_reason?: unknown; delta?: Delta }[];
        };
        try {
          chunk = JSON.parse(payload);
        } catch {
          /* A half JSON event waits for the next round; non-JSON heartbeat lines are skipped */
          continue;
        }
        /* OpenAI-shaped streaming error chunk (upstream template/engine errors are converted by the gateway to {"error":{message,type}}): if not thrown here, it has no choices, gets silently swallowed as an empty chunk, and looks like an "empty stream" */
        const errObj = chunk.error;
        if (errObj) {
          const msg = typeof errObj === 'object' && errObj !== null && 'message' in errObj
            ? String((errObj as { message?: unknown }).message)
            : String(errObj);
          throw new Error(tStatic('api.upstreamStreamError', { msg }));
        }
        const choice: { finish_reason?: unknown; delta?: Delta } = chunk.choices?.[0] ?? {};
        /* The usage chunk carries no choices (empty array): it never touches finishReason or the deltas */
        if (typeof chunk.usage?.prompt_tokens === 'number' && chunk.usage.prompt_tokens > 0) promptTokens = chunk.usage.prompt_tokens;
        if (typeof chunk.usage?.completion_tokens === 'number' && chunk.usage.completion_tokens > 0) completionTokens = chunk.usage.completion_tokens;
        const detail = chunk.usage?.prompt_tokens_details;
        if (detail && typeof detail === 'object' && typeof detail.cached_tokens === 'number' && detail.cached_tokens > 0) cachedTokens = detail.cached_tokens;
        if (typeof choice.finish_reason === 'string' && choice.finish_reason) finishReason = choice.finish_reason;
        const delta: Delta = choice.delta ?? {};
        const reasoning = typeof delta.reasoning_content === 'string' ? delta.reasoning_content : '';
        const content = typeof delta.content === 'string' ? delta.content : '';
        /* Assembly of standard-channel pieces (degraded streams without index all count as call 0) */
        if (Array.isArray(delta.tool_calls)) {
          for (const tc of delta.tool_calls as {
            index?: number;
            id?: unknown;
            function?: { name?: unknown; arguments?: unknown };
          }[]) {
            const idx = typeof tc.index === 'number' ? tc.index : 0;
            const slot = stdCalls.get(idx) ?? { id: '', name: '', args: '' };
            if (typeof tc.id === 'string' && tc.id) slot.id = tc.id;
            if (typeof tc.function?.name === 'string' && tc.function.name) slot.name = tc.function.name;
            if (typeof tc.function?.arguments === 'string') slot.args += tc.function.arguments;
            stdCalls.set(idx, slot);
          }
        }
        const parts = splitter.feed(reasoning, content);
        const tOut = toolSplitter.feed(parts.content);
        if (parts.reasoning || tOut.content) {
          onDelta({ content: tOut.content, reasoning: parts.reasoning });
        }
        if (tOut.toolCalls?.length) {
          toolCalls.push(...tOut.toolCalls);
          onDelta({ content: '', reasoning: '', toolCalls: tOut.toolCalls });
        }
      }
    }
  } catch (e) {
    /* Stop button: read throws AbortError on abort; received deltas are flushed in the cleanup below and not lost */
    if ((e as { name?: string })?.name !== 'AbortError') throw e;
    done = true;
  }
  disarmStall();
  /* Cleanup: flush the tails held by both splitters. The Think tail passes through the tool splitter first (it may carry half a block); the content finally flushed by the tool splitter is treated as a partial-tag tail. */
  const tail = splitter.finish();
  const tOut = toolSplitter.feed(tail.content);
  const tTail = toolSplitter.finish();
  if (tail.reasoning || tOut.content || tTail) {
    onDelta({ content: tOut.content + tTail, reasoning: tail.reasoning });
  }
  if (tOut.toolCalls?.length) {
    toolCalls.push(...tOut.toolCalls);
    onDelta({ content: '', reasoning: '', toolCalls: tOut.toolCalls });
  }
  /* Standard-channel calls are assembled at stream end: arguments are complete from the pieces, and a missing id is filled in (tool_result tool_call_id must match on echo). A call needs a name to count; some services emit empty placeholder pieces with only an index. */
  if (stdCalls.size) {
    const calls: ToolCall[] = [...stdCalls.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([i, s]) => ({
        id: s.id || `call_${Date.now().toString(36)}_${i}`,
        name: s.name,
        arguments: s.args || '{}',
      }))
      .filter((c) => c.name);
    if (calls.length) {
      toolCalls.push(...calls);
      onDelta({ content: '', reasoning: '', toolCalls: calls });
    }
  }
  /* When the watchdog fires mid-stream: the tail is flushed and received deltas are kept, but the stream is dead; flush, then throw an explicit timeout error so the caller renders the error card prompting a resend. */
  if (stalled) throw stallError();
  return { toolCalls, finishReason, promptTokens, completionTokens, cachedTokens };
}

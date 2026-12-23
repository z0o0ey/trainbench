// Copyright (c) ModelScope Contributors. All rights reserved.

import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { fileURLToPath, URL } from 'node:url';
import { homedir, tmpdir } from 'node:os';
import { join, resolve, sep, dirname, extname, relative, isAbsolute } from 'node:path';
import { Readable } from 'node:stream';
import { StringDecoder } from 'node:string_decoder';
import { readFileSync, writeFileSync, appendFileSync, renameSync, rmSync, statfsSync, mkdirSync, existsSync, readdirSync, statSync, realpathSync, createReadStream, openSync, readSync, closeSync } from 'node:fs';
import { type IncomingMessage, type ServerResponse } from 'node:http';
import { createInterface } from 'node:readline';
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { connect, createServer, isIP } from 'node:net';
import { createHash, randomUUID } from 'node:crypto';
import { createTurnEngine, EXPO_RESEARCH_MAX_ROUNDS, type TurnEngineHandle } from './server/turnEngine';
import { currentVisitorKey } from './server/visitorContext';
import { composeWakeupMessage, composeScriptWakeupMessage } from './src/agent/wakeup';
import type { ChatMessage } from './src/api/models';
import { tStatic } from './src/i18n/static';

/** swift-side API in the dev server (no separate backend): config stored in ~/.trainbench (TRAINBENCH_HOME overrides the root).
 * Remote model/Tavily requests are proxied server-side so API keys never reach the browser; standard OpenAI wire shape (/chat/completions, SSE). */

/** Model connection config. id is the user-chosen name; model is the real remote model name. */
interface StoredModel {
  id: string;
  baseUrl: string;
  apiKey?: string;
  model: string;
  /** twinkle-server LoRA used by default (twinkle:// path or hub id); a request adapter_uri wins */
  adapterUri?: string;
  note?: string;
}

const MASK = '***';

/* Interpreter for swift task subprocesses: must be the python that has ray/vllm/twinkle installed (the first python on PATH in a container may not). Priority: SWIFT_PYTHON env > pythonPath in settings (~/.trainbench/trainbench-settings.json) > built-in default. Read on every spawn so settings changes apply without restart. */
function resolvePython(): string {
  const saved = loadTrainbenchSettings().pythonPath;
  return process.env.SWIFT_PYTHON || (saved && saved.trim()) || '/usr/local/bin/python';
}

/* Env for task subprocesses: the task interpreter's bin dir is prepended to PATH so nested swift/python invocations (CLIs started inside scripts, subprocesses started inside training/eval) resolve to the same environment; otherwise, with several installs on the machine, the outer layer runs correctly while inner layers land in a different one. Same source of truth as resolvePython. */
function spawnEnv(): NodeJS.ProcessEnv {
  const useHf = hubMode() === 'hf';
  /* HF_TOKEN: credential for downloading gated/private models when hub=hf, taken from the HF Token setting. When the setting is empty it is not overridden, so an HF_TOKEN exported in the shell keeps working. */
  const hfToken = String(loadTrainbenchSettings().hfToken ?? '').trim();
  return {
    ...process.env,
    PATH: `${dirname(resolvePython())}:${process.env.PATH ?? ''}`,
    /* hub=hf: swift subprocesses download models/datasets via HuggingFace. Injecting USE_HF matches swift's use_hf_hub() (swift/dev/utils/env.py), which get_hub branches on throughout. Users exporting USE_HF=1 before starting TrainBench get the same behavior since hubMode() reads the same variable. ms is the swift default and needs no injection. */
    ...(useHf ? { USE_HF: '1' } : {}),
    ...(useHf && hfToken ? { HF_TOKEN: hfToken } : {}),
  };
}

function swiftHome(): string {
  /* TRAINBENCH_HOME gives the TrainBench data plane its own root, so multiple TrainBench instances (or an older web-ui) sharing one account keep locks and single-writer files apart. Defaults to ~/.trainbench rather than the ms-swift ecosystem's ~/.swift (what SWIFT_HOME points to). */
  return process.env.TRAINBENCH_HOME || join(homedir(), '.trainbench');
}

function modelsFile(): string {
  return join(swiftHome(), 'models.json');
}

function loadModels(): StoredModel[] {
  const file = modelsFile();
  if (!existsSync(file)) return [];
  try {
    return JSON.parse(readFileSync(file, 'utf-8')) as StoredModel[];
  } catch {
    return [];
  }
}

function saveModels(models: StoredModel[]): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(modelsFile(), JSON.stringify(models, null, 2));
}

/* Exhibition mode: model connections a visitor registered for themselves. models.json is a shared machine file, so these live in process memory only, keyed by the credential fingerprint - never written to disk, gone after a restart (same lifetime as the expo conversation store). */
const visitorModels = new Map<string, StoredModel[]>();

/** Model config for one owner: machine-side entries win, then the visitor's own. `owner` is a credential fingerprint (researchOwnerOf); creation rejects an id that already exists in models.json, so a visitor can never shadow a machine-side entry. */
function resolveModelForOwner(id: string, owner?: string): StoredModel | undefined {
  const machine = loadModels().find((m) => m.id === id);
  if (machine) return machine;
  if (launchMode() !== 'expo' || !owner || owner === 'machine') return undefined;
  return (visitorModels.get(owner) ?? []).find((m) => m.id === id);
}

/** Same, from a request credential (empty = machine-side credentials). */
function resolveModel(id: string, key?: string): StoredModel | undefined {
  return resolveModelForOwner(id, key ? researchOwnerOf(key) : undefined);
}

/* Global TrainBench preferences, persisted machine-side in the same ~/.trainbench directory as models.json. Holds UI prefs, pythonPath, default chat sampling and the system prompt library; the internal structure of systemPrompts is defined by the frontend and passed through opaquely. */
function trainbenchSettingsFile(): string {
  return join(swiftHome(), 'trainbench-settings.json');
}

/** Only pythonPath needs a server-side default; other field defaults are filled in by the frontend Settings. */
interface TrainbenchSettingsFile {
  pythonPath?: string | null;
  /* twinkle-server endpoint preference (global default for remote training, sibling of pythonPath). Task-level server_base_url/server_api_key params take priority; when empty, TRAINBENCH_SERVER_BASE_URL applies, then the hub default. The token lives in the local settings file, the same storage as the ModelScope token; not specific to expo mode. */
  serverBaseUrl?: string | null;
  serverApiKey?: string | null;
  /** Hub source preference for model/dataset downloads and the skill catalog: modelscope by default, 'hf' for HuggingFace. */
  hub?: 'ms' | 'hf';
  [key: string]: unknown;
}

function readSettingsFile(): TrainbenchSettingsFile {
  try {
    const raw = readFileSync(trainbenchSettingsFile(), 'utf-8');
    const saved = JSON.parse(raw) as TrainbenchSettingsFile;
    return saved && typeof saved === 'object' ? saved : {};
  } catch {
    /* Missing or corrupt file: all defaults */
    return {};
  }
}

/* Startup env injection (same convention as HF_TOKEN in spawnEnv): the settings file wins; env only fills empty fields, never written back.
   Normal mode only - expo keeps credentials per browser session; MS_TOKEN also feeds remote training and the MS inference proxy. */
function loadTrainbenchSettings(): TrainbenchSettingsFile {
  const saved = readSettingsFile();
  if (launchMode() === 'expo') return saved;
  const msToken = String(saved.msToken ?? '').trim() || String(process.env.MS_TOKEN ?? '').trim();
  const hfToken = String(saved.hfToken ?? '').trim() || String(process.env.HF_TOKEN ?? '').trim();
  return { ...saved, ...(msToken ? { msToken } : {}), ...(hfToken ? { hfToken } : {}) };
}

/** Pick a copy variant by the UI locale (settings file re-read per call): error bodies, toasts and the
    [TrainBench] system lines pushed into task logs all follow the interface language (2026-12-09, user call —
    previously task-log lines were Chinese-only by design). Lines already written to a log stay in the language
    of their moment: they are records, not live UI. */
function errMsg(zh: string, en: string): string {
  return (loadTrainbenchSettings() as { locale?: string }).locale === 'zh' ? zh : en;
}

function saveTrainbenchSettings(next: Record<string, unknown>): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(trainbenchSettingsFile(), JSON.stringify(next, null, 2));
}

/* Launch mode: TRAINBENCH_MODE=expo enables expo mode (multiple users sharing one host: the ModelScope access token stays in browser session memory, the training lock is remote, machine-side config is read-only). Default normal: single user, token stored in the local settings file. Only the env at startup is honored. */
function launchMode(): 'normal' | 'expo' {
  return process.env.TRAINBENCH_MODE === 'expo' ? 'expo' : 'normal';
}

/* Deployment default for the UI language: TRAINBENCH_LANGUAGE=zh makes fresh sessions open in Chinese. It is a default, not a lock — an explicit choice made in settings (persisted machine-side or in the expo session) always wins; anything unset/unparseable falls back to en. */
function launchLocale(): 'zh' | 'en' {
  return (process.env.TRAINBENCH_LANGUAGE ?? '').trim().toLowerCase() === 'zh' ? 'zh' : 'en';
}

/* Hub source for model/dataset downloads and the skill catalog. Priority: TRAINBENCH_HUB (explicit TrainBench override) > USE_HF (swift's execution-layer variable, passed through by spawnEnv, so TrainBench must read it too; strtobool semantics, both true and false values count as locked) > settings toggle > modelscope. spawn env, skill groups and catalog ids all read hubMode() live, so toggling takes effect without restart. */
function hubEnvValue(): string {
  return (process.env.TRAINBENCH_HUB ?? '').trim().toLowerCase();
}

/** strtobool parsing of USE_HF (mirrors swift's use_hf_hub): unparseable means unset */
function useHfEnvValue(): 'hf' | 'ms' | null {
  const v = (process.env.USE_HF ?? '').trim().toLowerCase();
  if (['1', 'true', 't', 'yes', 'y', 'on'].includes(v)) return 'hf';
  if (['0', 'false', 'f', 'no', 'n', 'off'].includes(v)) return 'ms';
  return null;
}

/** Locked when either hub variable has a valid value; the settings page disables the toggle accordingly */
function hubEnvLocked(): boolean {
  const v = hubEnvValue();
  return v === 'ms' || v === 'hf' || useHfEnvValue() !== null;
}

function hubMode(): 'ms' | 'hf' {
  const env = hubEnvValue();
  if (env === 'hf' || env === 'ms') return env;
  const useHf = useHfEnvValue();
  if (useHf !== null) return useHf;
  return loadTrainbenchSettings().hub === 'hf' ? 'hf' : 'ms';
}

/** modelscope inference API model injected on the expo home page (model is the real remote model name) */
interface MsModel {
  model: string;
  label: string;
}

/* SWIFT_MS_INFERENCE_BASE / SWIFT_DOLPHIN_URL: test hooks that point the catalog chain at a local fake endpoint for end-to-end verification; unset in production */
const MS_INFERENCE_BASE = process.env.SWIFT_MS_INFERENCE_BASE || 'https://api-inference.modelscope.cn/v1';

/* dolphin model list API: must be PUT (the gateway only routes PUT; POST/GET return 404). The SingleCriterion inference_type=1 in the body filters inference-service models; SortBy=Default orders by pinned first, then download popularity. The response is read from Data.Model.Models[]. */
const DOLPHIN_MODELS_URL = process.env.SWIFT_DOLPHIN_URL || 'https://modelscope.cn/api/v1/dolphin/models';
const DOLPHIN_MODELS_BODY = {
  PageSize: 30,
  PageNumber: 1,
  SortBy: 'Default',
  Target: '',
  SingleCriterion: [
    { category: 'inference_type', DateType: 'int', predicate: 'equal', IntValue: 1 },
  ],
  Criterion: [],
};

/* Tasks usable in home-page chat (text-to-image and image-to-image are excluded: unavailable under the chat protocol) */
const CHAT_TASKS = new Set(['text-generation', 'image-text-to-text']);

/* Candidate pool: the top entries of three model families on the popularity list. The home list
   keeps its first usable models, sorted by id so the order does not follow the daily ranking */
const MS_MODEL_FAMILIES = ['deepseek', 'kimi', 'qwen'];
const MS_DEFAULT_MODELS = 3;

/* One entry per credential hash: expo visitors each carry their own token, and a single slot would make them evict each other and re-probe on every message. Expired entries are dropped on write */
const msDefaultsCache = new Map<string, { at: number; models: MsModel[] }>();
const MS_DEFAULTS_TTL_MS = 5 * 60_000;

/* Set of model ids currently available on the inference service (health check); ids=null means the list could not be fetched */
let msAvailableCache: { at: number; ids: Set<string> | null } | null = null;
const MS_AVAILABLE_TTL_MS = 5 * 60_000;

/** Available models of the MS inference service (GET /v1/models, OpenAI-compatible, anonymous). Fetch failure or an empty list returns null: an unhealthy check must not wipe out the popularity ranking, and explicit errors at chat time are the fallback. Cached for a few minutes. */
async function fetchMsInferenceAvailable(): Promise<Set<string> | null> {
  if (msAvailableCache && Date.now() - msAvailableCache.at < MS_AVAILABLE_TTL_MS) {
    return msAvailableCache.ids;
  }
  let ids: Set<string> | null = null;
  try {
    const res = await fetch(`${MS_INFERENCE_BASE}/models`, { signal: AbortSignal.timeout(8000) });
    if (!res.ok) throw new Error(`/models ${res.status}`);
    const json = (await res.json()) as { data?: { id?: unknown }[] };
    const list = Array.isArray(json.data) ? json.data : [];
    const parsed = new Set(list.map((m) => String(m.id ?? '').trim()).filter(Boolean));
    if (!parsed.size) throw new Error('/models 空清单');
    ids = parsed;
  } catch {
    ids = null;
  }
  msAvailableCache = { at: Date.now(), ids };
  return ids;
}

/* Candidates probed per family, most popular first: the first one that answers is listed */
const MS_FAMILY_CANDIDATES = 5;

type Probe = 'alive' | 'dead' | 'unknown';

/** One minimal chat completion per candidate. 'dead' only on a clear answer about that model: a 4xx naming it (the "no provider supported" case) or a 2xx without choices. Auth failures, rate limits, 5xx and network errors are 'unknown' - they say nothing about this one model. */
async function probeMsModel(model: string, apiKey: string): Promise<Probe> {
  try {
    const res = await fetch(`${MS_INFERENCE_BASE}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify({
        model,
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 1,
        stream: false,
      }),
      signal: AbortSignal.timeout(20000),
    });
    /* 429 is the service's rate limit for this token, not a verdict on the model */
    if (!res.ok) return res.status >= 500 || [401, 403, 408, 429].includes(res.status) ? 'unknown' : 'dead';
    const json = (await res.json().catch(() => ({}))) as { choices?: unknown };
    return Array.isArray(json.choices) && json.choices.length > 0 ? 'alive' : 'dead';
  } catch {
    return 'unknown';
  }
}

/** Default home-page model list: PUT dolphin -> filter to chat-usable tasks -> health check (intersection with the inference service's /v1/models) -> with a token, one real chat request per candidate until three answer; the list is those three, sorted by id (without a token the first three available are, unprobed). Returns an empty list when dolphin is unreachable or no family matches; no hard-coded models are injected. Cached for a few minutes per token; the cache is empty at startup, so the first home-page load triggers a full check. */
async function listMsDefaultModels(apiKey: string = ''): Promise<{ models: MsModel[]; default: string }> {
  const key = apiKey ? createHash('sha256').update(apiKey).digest('hex') : '';
  const cached = msDefaultsCache.get(key);
  if (cached && Date.now() - cached.at < MS_DEFAULTS_TTL_MS) {
    return { models: cached.models, default: cached.models[0]?.model ?? '' };
  }
  let picked: { model: string; label: string; index: number }[] = [];
  try {
    const res = await fetch(DOLPHIN_MODELS_URL, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(DOLPHIN_MODELS_BODY),
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) throw new Error(`dolphin ${res.status}`);
    const json = (await res.json()) as {
      Data?: { Model?: { Models?: Record<string, unknown>[] } };
    };
    const entries = json.Data?.Model?.Models ?? [];
    const chatModels = entries
      .map((m, index) => ({ m, index }))
      .filter(
        ({ m }) =>
          Array.isArray(m.Tasks) &&
          (m.Tasks as { Name?: string }[]).some((t) => t && CHAT_TASKS.has(t.Name ?? '')),
      );
    const available = await fetchMsInferenceAvailable();
    const candidates = MS_MODEL_FAMILIES.map((family) =>
      chatModels
        .filter(({ m }) => {
          const id = `${String(m.Path ?? '')}/${String(m.Name ?? '')}`;
          return id.toLowerCase().includes(family) && (!available || available.has(id));
        })
        .slice(0, MS_FAMILY_CANDIDATES),
    );
    const flat = candidates.flat();
        /* Probed in popularity order, one request at a time (parallel requests on one token trip the rate limit), stopped at the third live answer;
       the whole probe stops on 'unknown' (auth failure / rate limit / outage says nothing about the model). */
    const alive: typeof flat = [];
    const probeOf = new Map<object, Probe>();
    if (apiKey) {
      for (const c of flat) {
        const probe = await probeMsModel(`${String(c.m.Path)}/${String(c.m.Name)}`, apiKey);
        if (probe === 'unknown') break;
        probeOf.set(c, probe);
        if (probe === 'alive') {
          alive.push(c);
          if (alive.length >= MS_DEFAULT_MODELS) break;
        }
      }
    }
    /* The slots go to the live answers first; candidates never ruled out (no token, probe cut
       short) fill the rest in popularity order. Only a definite 'dead' is skipped */
    picked = [...alive, ...flat.filter((c) => !alive.includes(c) && probeOf.get(c) !== 'dead')]
      .slice(0, MS_DEFAULT_MODELS)
      .map((c) => ({ model: `${String(c.m.Path)}/${String(c.m.Name)}`, label: String(c.m.ChineseName || c.m.Name || ''), index: 0 }))
      .sort((a, b) => a.model.localeCompare(b.model));
    if (!picked.length) throw new Error('dolphin 无家族匹配');
  } catch {
    picked = [];
  }
  const models: MsModel[] = picked.map(({ model, label }) => ({ model, label }));
  for (const [k, entry] of msDefaultsCache) if (Date.now() - entry.at >= MS_DEFAULTS_TTL_MS) msDefaultsCache.delete(k);
  msDefaultsCache.set(key, { at: Date.now(), models });
  return { models, default: models[0]?.model ?? '' };
}

/* Plugin registry (~/.trainbench/plugins.json). Each entry is one external_plugins source (local .py / local directory / hub id), read by the plugin dropdowns on the training pages. */
interface StoredPlugin {
  /** Registry name (defaults to source) */
  id: string;
  /** Local .py / local directory / hub id (ms:// or hf://); goes to --external_plugins on the command line */
  source: string;
  /** Type label (free-form tag such as model/dataset/template/reward/tool/sampler/loss/optimizer) */
  tags: string[];
  note?: string;
}

function pluginsFile(): string {
  return join(swiftHome(), 'plugins.json');
}

function loadPlugins(): StoredPlugin[] {
  const file = pluginsFile();
  if (!existsSync(file)) return [];
  try {
    return (JSON.parse(readFileSync(file, 'utf-8')) as StoredPlugin[]).filter((p) => p?.id && p?.source);
  } catch {
    return [];
  }
}

function savePlugins(plugins: StoredPlugin[]): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(pluginsFile(), JSON.stringify(plugins, null, 2));
}

/* External data roots (~/.trainbench/data-roots.json): local directories holding the user's raw data. The agent's file tools get read-only access (list/read); write and edit always return 403. The point is to let the model inspect raw data when writing preprocessing scripts, not to give it write access, and to skip copying GB-scale data into the workspace. */
function dataRootsFile(): string {
  return join(swiftHome(), 'data-roots.json');
}

function loadDataRoots(): string[] {
  const file = dataRootsFile();
  if (!existsSync(file)) return [];
  try {
    const raw = JSON.parse(readFileSync(file, 'utf-8')) as unknown;
    return Array.isArray(raw) ? raw.map(String).filter(Boolean) : [];
  } catch {
    return [];
  }
}

function saveDataRoots(roots: string[]): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(dataRootsFile(), JSON.stringify(roots, null, 2));
}

/* Persistence for orchestration experiments (~/.trainbench/flows.json): the scaffold is only the initial state. Canvas state (nodes/edges/frames) is persisted with its name and source scaffold, surviving browser refreshes and dev server restarts. Corrupt reads degrade to an empty list. */
interface StoredFlow {
  id: string;
  name: string;
  /** Key of the scaffold this was created from; '' for blank creation */
  preset: string;
  /** Name origin: 'auto' = creation naming (preset/blank, untitled fallback — display falls back to the live-translated scaffold name), 'user' = explicit rename write (exempt). Legacy rows without the marker are exempt like 'user'. */
  nameBy?: 'auto' | 'user';
  /** Canvas state (frontend nodes/edges/frames shape), purely declarative data */
  graph: unknown;
  createdAt: string;
  updatedAt: string;
}

function flowsFile(): string {
  return join(swiftHome(), 'flows.json');
}

function loadFlows(): StoredFlow[] {
  const file = flowsFile();
  if (!existsSync(file)) return [];
  try {
    const raw = JSON.parse(readFileSync(file, 'utf-8')) as unknown;
    return (Array.isArray(raw) ? raw : []).filter(
      (f) => f && typeof f === 'object' && typeof (f as StoredFlow).id === 'string' && (f as StoredFlow).graph,
    );
  } catch {
    return [];
  }
}

function saveFlows(flows: StoredFlow[]): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(flowsFile(), JSON.stringify(flows, null, 2));
}

/** Flows persist the canvas authoring form: each node's params must be the NodeParam[] override list (or omitted). The runtime declaration form (params as a dict — the serializeGraph shape submitted to sessions) cannot be rendered by the editor: paramsOf spreads it as an array and the edit page dies on the router error boundary. Rejected at the write boundary so declaration-form graphs never re-enter the store. */
function flowGraphHasCanvasParams(graph: unknown): boolean {
  const nodes = (graph as { nodes?: unknown } | undefined)?.nodes;
  if (!Array.isArray(nodes)) return false;
  return nodes.every((n) => {
    const params = (n as { params?: unknown } | undefined)?.params;
    return params == null || Array.isArray(params);
  });
}

/** confineTo for external roots: allowed only when the path falls inside a registered root (relative to it or absolute) and its physical location is inside that root too */
function confineExternal(p: string): string | null {
  const roots = loadDataRoots();
  for (const root of roots) {
    const abs = confineTo(root, p);
    if (abs && withinRealRoots(abs, roots)) return abs;
  }
  return null;
}

/* Which registered root a guarded external absolute path belongs to (grep resolves relative paths against it) */
function externalRootOf(abs: string): string | null {
  for (const root of loadDataRoots()) {
    if (abs === root || abs.startsWith(root + sep)) return root;
  }
  return null;
}

/* Scans top-level .py files in the workspace plugin directory (workspace/plugins/): plugins written by the agent appear directly in the plugin page and as form candidates without manual registration. Top level only, no recursion: one .py is one plugin, subdirectories do not count. */
function workspacePlugins(): StoredPlugin[] {
  const dir = join(workspaceRoot(), 'plugins');
  let names: string[];
  try {
    names = readdirSync(dir).filter((n) => n.endsWith('.py'));
  } catch {
    /* Directory not created yet: no agent-produced plugins */
    return [];
  }
  const registered = new Set(loadPlugins().map((p) => p.id));
  return names.map((n) => {
    const base = n.replace(/\.py$/, '');
    return {
      /* Add a source suffix to distinguish from a manually registered entry of the same name; never overwrite it */
      id: registered.has(base) ? `${base} (workspace)` : base,
      source: join(dir, n),
      tags: ['workspace'],
      note: errMsg('agent 写进工作空间 plugins/ 的插件文件', 'Plugin file written by the agent under workspace/plugins/'),
    };
  });
}

/* Tokenizer for the extra args field on the creation page: supports quoted values containing spaces (single or double quotes), everything else is split on whitespace. Quoted content is kept verbatim (no variable expansion), matching how users write run.sh in a terminal. */
function splitExtraArgs(raw: string): string[] {
  const out: string[] = [];
  for (const m of String(raw ?? '').matchAll(/"([^"]*)"|'([^']*)'|(\S+)/g)) {
    out.push(m[1] ?? m[2] ?? m[3]);
  }
  return out.filter(Boolean);
}

/* Shared plumbing for task executors: the five task kinds (deploy/eval/export/train/script) share one log and public shape: 500-line ring buffer, optional line-by-line persistence, and the proc handle stripped before leaving through the API. Each executor keeps its own pushXxxLog / publicXxx names, with the implementation centralized here. */

/** Ring log (keeps the last 500 lines); persisted line by line when persist is provided (recoverable after restart adoption) */
function pushTaskLog<T extends { log: string[] }>(task: T, line: string, persist?: (line: string) => void): void {
  task.log.push(line);
  if (task.log.length > 500) task.log.splice(0, task.log.length - 500);
  try {
    persist?.(line);
  } catch {
    /* Persist failure does not affect the in-memory state; it is only unrecoverable after a restart */
  }
}

/** Public shape: strips the child process handle (proc is not serializable and must not reach the API) */
function publicOf<T extends { proc?: unknown }>(t: T): Omit<T, 'proc'> {
  const { proc: _proc, ...rest } = t;
  return rest;
}

/* Model/dataset candidates for the searchable dropdowns on the creation page. Source of truth: swift's two registries, swift.model.MODEL_MAPPING (expanding each ModelMeta's model_groups into all hub ids, growing automatically as swift adds models) and swift.dataset.loader.DATASET_MAPPING (dataset ids + tags; a fire-emoji tag marks datasets highlighted in the legacy docs). A hub id registered in several groups or under several loaders is listed once (tags merged) or under its registry key. Probed once and cached; models already in the local modelscope cache are merged in with a cached hint. A hub id shared by several registered loaders (one repo, one preprocessor per task) is listed under each loader's registry key instead, with the hub id kept as a search hint: swift resolves a bare hub id to the last loader registered over it, whichever entry the picker meant. On probe failure (broken python env) it degrades to an empty list, and the dropdown still accepts free input. */
interface CatalogEntry {
  id: string;
  /** Model: model_type from the registry; dataset: none */
  modelType?: string;
  tags: string[];
  /** Downloaded to the local cache (set for both registry and non-registry entries); models only */
  cached?: boolean;
  /** Datasets listed under a registry key: the hub repo the loaders over it share */
  hub?: string;
}

let catalogCache: { models: CatalogEntry[]; datasets: CatalogEntry[] } | null = null;

const CATALOG_PROBE =
  'import json, os\n' +
  'use_hf = os.environ.get("USE_HF", "0").lower() in ("1", "true", "yes")\n' +
  'from swift.model import MODEL_MAPPING\n' +
  'models = {}\n' +
  'for model_type, meta in MODEL_MAPPING.items():\n' +
  '    tags = list(getattr(meta, "tags", None) or [])\n' +
  '    for group in (getattr(meta, "model_groups", None) or []):\n' +
  '        for model in (group.models or []):\n' +
  '            # hub 跟随 USE_HF 切 id 优先级：hf 模式下下拉里就是 HF 可下载的 id\n' +
  '            first, second = ("hf_model_id", "ms_model_id") if use_hf else ("ms_model_id", "hf_model_id")\n' +
  '            mid = getattr(model, first, None) or getattr(model, second, None)\n' +
  '            if mid:\n' +
  '                # one hub repo can sit in several registry groups: the id is what the command line takes, so it is listed once, tags merged\n' +
  '                row = models.setdefault(mid, {"id": mid, "modelType": model_type, "tags": []})\n' +
  '                row["tags"] = sorted(set(row["tags"]) | set(tags))\n' +
  'models = list(models.values())\n' +
  'from swift.dataset.loader import DATASET_MAPPING\n' +
  'rows = []\n' +
  'for key, meta in DATASET_MAPPING.items():\n' +
  '    fallback = key[0] if isinstance(key, tuple) else str(key)\n' +
  '    did = (getattr(meta, "hf_dataset_id", None) if use_hf else getattr(meta, "ms_dataset_id", None)) or fallback\n' +
  '    if did:\n' +
  '        rows.append((did, fallback, list(getattr(meta, "tags", None) or [])))\n' +
  '# a hub id several loaders share (one repo, one preprocessor per task) resolves to the last one registered, so it is replaced by the registry key\n' +
  'counts = {}\n' +
  'for did, _, _ in rows:\n' +
  '    counts[did] = counts.get(did, 0) + 1\n' +
  'datasets = [dict(id=fallback, tags=tags, hub=did) if counts[did] > 1 else dict(id=did, tags=tags) for did, fallback, tags in rows]\n' +
  'print(json.dumps({"models": models, "datasets": datasets}))\n';

const DATASET_PREVIEW_PROBE = "import sys, json\nds, n = sys.argv[1], int(sys.argv[2])\nfrom swift.dev.dataset.loader import load_dataset\ntrain, _ = load_dataset([ds], streaming=True)\nrows = []\nfor i, row in enumerate(train):\n    if i >= n: break\n    rows.append(row if isinstance(row, dict) else {'value': str(row)})\nprint(json.dumps({'rows': rows, 'truncated': len(rows) >= n}, ensure_ascii=False, default=str))\n";
const MODEL_STRUCTURE_PROBE = "import sys, json, os, glob, struct, re\nmodel = sys.argv[1]\nuse_hf = os.environ.get('USE_HF', '0').lower() in ('1', 'true', 'yes')\nmname = model.replace('/', '--')\nms_bases = []\nenv = os.environ.get('MODELSCOPE_CACHE')\nif env: ms_bases += [os.path.join(env, 'hub/models'), os.path.join(env, 'models')]\nms_bases += [os.path.expanduser('~/.cache/modelscope/hub/models'), os.path.expanduser('~/.cache/modelscope/models'), '/mnt/workspace/.cache/modelscope/hub/models', '/mnt/workspace/.cache/modelscope/models']\n# HF 缓存目录带 models-- 前缀，modelscope 无前缀；两边都扫（本地已有的\n# 缓存不论哪个 hub 都直接复用），hub 意图决定优先序\nhf_base = os.path.expanduser('~/.cache/huggingface/hub')\ncands = ([os.path.join(hf_base, 'models--' + mname)] if use_hf else [])\ncands += [os.path.join(b, mname) for b in ms_bases] + [os.path.join(b, model) for b in ms_bases]\nsnap = None\nfor cand in cands:\n    for s in sorted(glob.glob(os.path.join(cand, 'snapshots', '*'))):\n        if os.path.exists(os.path.join(s, 'config.json')):\n            snap = s; break\n    if snap: break\ndef _flatten(c):\n    # 多模态外层：文本主干参数嵌套在 text_config；拍平后统一取键\n    for nested in ('text_config', 'language_config', 'llm_config'):\n        if isinstance(c.get(nested), dict):\n            c = {**c.get(nested), **{k: v for k, v in c.items() if k != nested}}\n    # transformers 老一代配置键归一（gpt2 的 n_embd/n_layer/n_head 家族），\n    # 下游估算与取键循环统一按新键名走\n    if 'hidden_size' not in c and 'n_embd' in c: c['hidden_size'] = c['n_embd']\n    if 'num_hidden_layers' not in c and 'n_layer' in c: c['num_hidden_layers'] = c['n_layer']\n    if 'num_attention_heads' not in c and 'n_head' in c: c['num_attention_heads'] = c['n_head']\n    if 'intermediate_size' not in c and 'n_inner' in c: c['intermediate_size'] = c['n_inner']\n    return c\ndef _fetch_cfg_from_hub(model):\n    # 非缓存模型：只拉 config.json 小文件（AutoConfig 全量探测在本机常 30s\n    # 超时）。hub 跟随 USE_HF：hf 走 huggingface_hub（gated 模型凭 spawnEnv\n    # 注入的 HF_TOKEN），否则走 modelscope（训练侧同一通道）\n    if os.environ.get('USE_HF', '0').lower() in ('1', 'true', 'yes'):\n        from huggingface_hub import hf_hub_download\n        return _flatten(json.load(open(hf_hub_download(model, 'config.json'))))\n    from modelscope import snapshot_download\n    cfg_dir = snapshot_download(model, allow_file_pattern='config.json')\n    return _flatten(json.load(open(os.path.join(cfg_dir, 'config.json'))))\n\n\ninfo = {'model': model}\nmod_shapes = {}\ncfg = {}\nif snap:\n    cfg = _flatten(json.load(open(os.path.join(snap, 'config.json'))))\n    total = 0\n    st_files = sorted(glob.glob(os.path.join(snap, '*.safetensors')))\n    for f in st_files:\n        with open(f, 'rb') as fp:\n            n = struct.unpack('<Q', fp.read(8))[0]\n            meta = json.loads(fp.read(n))\n        for k, v in meta.items():\n            if k == '__metadata__': continue\n            numel = 1\n            for d in v.get('shape', []): numel *= d\n            total += numel\n            mod_shapes[k] = v.get('shape')\n    if st_files and total > 0:\n        info['paramsSource'] = 'safetensors'\n        info['params'] = total\n    else:\n        # 缓存里只有 config（snapshot_download 只拉过 config.json）：走估算分支\n        snap = None\nif not snap:\n    if not cfg:\n        cfg = _fetch_cfg_from_hub(model)\n    info['paramsSource'] = 'config-estimate'\n    h = cfg.get('hidden_size', 0) or 0\n    l = cfg.get('num_hidden_layers', 0) or 0\n    v = cfg.get('vocab_size', 0) or 0\n    inter = cfg.get('intermediate_size', 0) or 0\n    experts = cfg.get('num_experts') or cfg.get('moe_num_experts') or 1\n    per_layer = 12 * h * h + 3 * h * inter * experts\n    info['params'] = int(v * h + l * per_layer)\nfor k, key in [('modelType', 'model_type'), ('layers', 'num_hidden_layers'), ('hidden', 'hidden_size'),\n               ('heads', 'num_attention_heads'), ('kvHeads', 'num_key_value_heads'),\n               ('vocab', 'vocab_size'), ('intermediate', 'intermediate_size')]:\n    if cfg.get(key) is not None: info[k] = cfg.get(key)\nexperts = cfg.get('num_experts') or cfg.get('moe_num_experts') or (cfg.get('decoder_config') or {}).get('moe_num_experts')\nif experts: info['moeExperts'] = experts\nlora = {}\nfor name, shape in mod_shapes.items():\n    m = re.search(r'\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_a|in_proj_b|in_proj_z|out_proj)\\.weight$', name)\n    if m: lora.setdefault(m.group(1), []).append(shape)\ninfo['loraModules'] = {k: len(v) for k, v in lora.items()}\ninfo['loraShapes'] = {k: v[0] for k, v in lora.items()}\nprint(json.dumps(info))\n";
/** Cache of model-structure probe results: model structure does not change across restarts, so the probe is not started on every dialog open */
const modelStructureCache = new Map<string, Record<string, unknown>>();
/* Reward rule-name registry probe: decides whether orm/prm entries are rule names (no group) or model ids (own group) */
const ORM_RULES_PROBE = "import json\nout = {}\ntry:\n    from swift.dev.reward.orm import orms\n    out['orm'] = sorted(orms)\nexcept Exception:\n    out['orm'] = []\ntry:\n    import swift.dev.reward as _rw\n    out['prm'] = sorted(getattr(getattr(_rw, 'prm', None) or object(), 'prm_scorers', {}))\nexcept Exception:\n    out['prm'] = []\nprint(json.dumps(out))\n";
let ormRulesCache: Record<string, unknown> | null = null;

function listCatalog(): Promise<{ models: CatalogEntry[]; datasets: CatalogEntry[] }> {
  if (catalogCache) return Promise.resolve(catalogCache);
  return new Promise((resolvePromise) => {
    const proc = spawn(resolvePython(), ['-c', CATALOG_PROBE], { env: spawnEnv(), stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '';
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    const fail = () => resolvePromise({ models: [], datasets: [] });
    proc.on('error', fail);
    proc.on('close', (code) => {
      if (code !== 0) {
        /* Registry probe failed: fall back to an empty list; SearchSelect/TagInput still accept free input */
        fail();
        return;
      }
      try {
        const parsed = JSON.parse(out.trim().split('\n').pop() ?? '{}') as {
          models: CatalogEntry[];
          datasets: CatalogEntry[];
        };
        /* Local-cache marks and cache-only models: registry entries already downloaded locally also get cached=true (the agent and dropdowns use it to tell which models need no download); models absent from the registry (external/custom) are merged in as extra entries. */
        const cachedSet = new Set(cachedHubModels());
        const known = new Set(parsed.models.map((m) => m.id));
        const models = parsed.models.map((m) => (cachedSet.has(m.id) ? { ...m, cached: true } : m));
        const extra = [...cachedSet]
          .filter((id) => !known.has(id))
          .map((id) => ({ id, tags: [] as string[], cached: true }));
        catalogCache = {
          models: [...models, ...extra],
          datasets: parsed.datasets,
        };
        resolvePromise(catalogCache);
      } catch {
        fail();
      }
    });
  });
}

/* Models already downloaded into the local modelscope cache (org/name). MODELSCOPE_CACHE has two forms: .../modelscope (standard, hub content under hub/models) or directly .../modelscope/hub (local form, content under models/); both layouts are tried. */
function cachedHubModels(): string[] {
  const root = modelCacheRoot();
  for (const hub of [join(root, 'hub', 'models'), join(root, 'models')]) {
    try {
      return readdirSync(hub)
        /* Entries starting with -- are legacy caches that used the absolute path as the directory name (separators folded to --, so after replace they become malformed strings like /mnt--workspace--...): skip */
        .filter((d) => d.includes('--') && !d.startsWith('--'))
        .map((d) => d.replace('--', '/'));
    } catch {
      /* Layout missing: try the next one */
    }
  }
  return [];
}

/** Masks keys in list responses: the frontend never sees plaintext */
function mask(model: StoredModel): StoredModel {
  return { ...model, apiKey: model.apiKey ? MASK : '' };
}

/** Web search config. Only one search tool (Tavily), so it is not a list */
interface StoredSearch {
  tavilyKey?: string;
}

function searchFile(): string {
  return join(swiftHome(), 'search.json');
}

function loadSearch(): StoredSearch {
  const file = searchFile();
  if (!existsSync(file)) return {};
  try {
    return JSON.parse(readFileSync(file, 'utf-8')) as StoredSearch;
  } catch {
    return {};
  }
}

function saveSearch(search: StoredSearch): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  writeFileSync(searchFile(), JSON.stringify(search, null, 2));
}

/** Workspace for agent tools: file read/write is allowed only inside this subtree (TRAINBENCH_HOME changes the root). The shell working directory is pinned here too; nothing outside the current space is permitted. */
function workspaceRoot(): string {
  return join(swiftHome(), 'workspace');
}

/* Working directory of task subprocesses (train/eval/export/deploy): same root as the agent tool workspace. Must be pinned explicitly: without cwd they inherit the dev server's TrainBench root, where swift.dev periodically drops temp files (e.g. swift.dev.model.loader.base) that vite watch treats as source changes, triggering full page reloads that flicker with the log output. */
function taskCwd(): string {
  const root = workspaceRoot();
  if (!existsSync(root)) mkdirSync(root, { recursive: true });
  return root;
}

/** Confines a relative/absolute input path to the given root; returns null when it escapes */
function confineTo(root: string, p: string): string | null {
  const base = resolve(root);
  const abs = resolve(base, p || '.');
  if (abs !== base && !abs.startsWith(base + sep)) return null;
  return abs;
}

/* Physical path resolution: confineTo is purely lexical (path.resolve does not follow symlinks), so a symlink inside a root pointing outside passes lexically. Resolve the final physical path: realpath directly when the target exists; when it does not (writing a new file), realpath the nearest existing ancestor and append the remaining segments (which do not exist yet and cannot hide symlinks; if the ancestor itself is a symlink, the result already lies outside and the guard rejects it). */
function physicalPath(abs: string): string {
  try {
    return realpathSync(abs);
  } catch {
    let probe = dirname(abs);
    for (;;) {
      try {
        return join(realpathSync(probe), relative(probe, abs));
      } catch {
        const parent = dirname(probe);
        if (parent === probe) return abs; /* Nothing exists all the way up to the filesystem root: fall back to the lexical path */
        probe = parent;
      }
    }
  }
}

/** Physical guard: the real location of abs must lie under (or equal) the physical path of some allowed root */
function withinRealRoots(abs: string, roots: string[]): boolean {
  const real = physicalPath(abs);
  return roots.some((r) => {
    const realRoot = physicalPath(r);
    return real === realRoot || real.startsWith(realRoot + sep);
  });
}

/** Workspace form of confineTo (default root for the agent's file tools) */
function confineWorkspace(p: string): string | null {
  return confineTo(workspaceRoot(), p);
}

/** Dangerous shell command check: read-only whitelisted commands run directly; everything else (writes, package management, network, arbitrary interpreters) requires the user's approval on the frontend card. Deliberately conservative: a false block costs less than a false pass. Output-discarding redirections such as `ls 2>/dev/null` do not count as writes. */
const SAFE_COMMANDS = new Set([
  'ls', 'cat', 'head', 'tail', 'grep', 'find', 'wc', 'pwd', 'echo', 'du', 'df',
  'stat', 'file', 'tree', 'which', 'type', 'env', 'printenv', 'sort', 'uniq',
  'diff', 'whoami', 'date', 'id', 'uname', 'hostname', 'basename', 'dirname',
  'realpath', 'ps', 'true', 'false',
  /* Read-only text/data analysis tools (out-of-bounds args and real file redirections are blocked separately by the guards below) */
  'jq', 'awk', 'sed', 'cut', 'column', 'nl', 'rev', 'md5sum', 'sha256sum',
  'nproc', 'free', 'uptime',
  /* GPU status queries: routine read-only probing before training/deployment planning */
  'nvidia-smi',
  /* Shell flow tools: cd has no side effects (spawn cwd is pinned), timeout only wraps one layer (the real main command is extracted by effectiveCommand and judged separately), and piping to tee does not count as writing a file */
  'cd', 'timeout',
  /* Low-risk workspace writes: mkdir creates a directory, touch an empty file; delete/overwrite commands (rm/mv/cp) still require approval */
  'mkdir', 'touch',
  /* Read-only side of package/repo management (mutating subcommands like install/push are blocked by unsafeArgs) */
  'pip', 'pip3', 'git',
  /* Version probes like python -V / python3 --version do not execute arbitrary code; running scripts (python3 x.py / python3 -c) is not whitelisted and requires the user's checkbox or toggle */
  'python', 'python3',
]);

/** Output redirection forms that actually write a file: /dev/null (discard output) and fd duplication (2>&1) do not count as writes */
function redirectsToRealFile(cmd: string): boolean {
  /* target does not consume shell segment separators like ;/&/| (greedy \S+ would swallow '2>/dev/null; echo' into /dev/null; and break the exemption); & is in the excluded class, so the 2>&1 form never matches. Only /dev/null is exempt. */
  for (const m of cmd.matchAll(/(\d*)>>?\s*([^;\s&|]+)/g)) {
    if (m[2] !== '/dev/null') return true;
  }
  return false;
}

/** Argument-level write/execution exclusions for whitelisted commands: the command itself is read-only, but certain arguments cross the line (sed -i in-place edits, find -exec running arbitrary commands, awk system(), sort -o writing files, non-read-only pip/git subcommands). */
function unsafeArgs(first: string, rest: string[]): string | null {
  if (first === 'sed' && rest.some((a) => /^-i/.test(a))) return tStatic('agent.shellSedInplace');
  if (first === 'find' && rest.some((a) => /^-(exec|execdir|delete|ok|okdir|fprint0?|fprintf|fls)$/.test(a))) {
    return tStatic('agent.shellFindExec');
  }
  if (first === 'awk' && /\bsystem\s*\(/.test(rest.join(' '))) {
    return tStatic('agent.shellAwkSystem');
  }
  if (first === 'sort' && rest.some((a) => /^-o/.test(a))) return tStatic('agent.shellSortOutput');
  /* pip/git: only read-only subcommands allowed; install/uninstall/push/reset and other mutating ones still require approval */
  if (first === 'pip' || first === 'pip3') {
    const sub = rest.find((a) => !a.startsWith('-'));
    if (!['list', 'show', 'freeze'].includes(sub ?? '')) {
      return tStatic('agent.shellPip', { sub: sub ?? tStatic('agent.noSubcommand') });
    }
  }
  if (first === 'git') {
    const sub = rest.find((a) => !a.startsWith('-'));
    if (!['status', 'log', 'diff', 'show', 'branch', 'rev-parse'].includes(sub ?? '')) {
      return tStatic('agent.shellGit', { sub: sub ?? tStatic('agent.noSubcommand') });
    }
  }
  /* python: only version probes allowed; running scripts/-c/-m is arbitrary code execution and requires approval */
  if (first === 'python' || first === 'python3') {
    const sub = rest.filter((a) => !a.startsWith('-'));
    const flags = rest.filter((a) => a.startsWith('-') && a !== '-V' && a !== '--version');
    if (sub.length || flags.length) {
      return tStatic('agent.shellPython', { sub: sub[0] ?? flags[0] });
    }
  }
  return null;
}

/* Start index of the real main command of a command segment: strips a timeout <duration> prefix (the risk of 'timeout 30 python3 x.py' is python3, not timeout). Returns the token index of the main command. */
function effectiveCommandIndex(toks: string[]): number {
  let i = 0;
  if (toks[i] === 'timeout') {
    i += 1;
    while (i < toks.length && /^[\d.]+[a-z]?$/i.test(toks[i])) i += 1;
  }
  return i;
}

function classifyShell(cmd: string): { safe: boolean; reason?: string; command?: string } {
  if (/`|\$\(/.test(cmd)) return { safe: false, reason: tStatic('agent.shellSubstitution') };
  if (redirectsToRealFile(cmd)) return { safe: false, reason: tStatic('agent.shellRedirect') };
  const segments = cmd.split(/&&|\|\||;|\||\n/);
  for (let i = 0; i < segments.length; i++) {
    const toks = segments[i].trim().split(/\s+/).filter((t) => t && !/^[A-Za-z_][A-Za-z0-9_]*=/.test(t));
    if (!toks.length) continue;
    /* [main command, real args...] with the timeout prefix stripped: argument-level guards judge the real args */
    const cut = effectiveCommandIndex(toks);
    const first = (toks[cut] ?? '').replace(/^["']|["']$/g, '');
    if (!first) continue;
    if (!SAFE_COMMANDS.has(first)) {
      return {
        /* command is the name of the command that triggered the approval segment: the frontend's 'always allow in this session' is keyed on it, and the allow check re-examines every segment of the full command (see the builtin shell executor) */
        command: first,
        reason: tStatic('agent.shellNotWhitelisted', { n: i + 1, cmd: first }),
      };
    }
    const bad = unsafeArgs(first, toks.slice(cut + 1));
    if (bad) return { safe: false, command: first, reason: tStatic('agent.shellSegment', { n: i + 1, reason: bad }) };
  }
  /* command is returned only when there is a single main command (for the frontend pass-through check); multi-segment combinations fall back to the first segment */
  const heads = segments
    .map((s) => {
      const toks = s.trim().split(/\s+/).filter(Boolean);
      return (toks[effectiveCommandIndex(toks)] ?? '').replace(/^["']|["']$/g, '');
    })
    .filter(Boolean);
  return { safe: true, command: heads[0] };
}

/** Runs one command with /bin/bash: cwd pinned to the workspace, 30s limit, output capped at 256KB each */
function execShell(cmd: string): Promise<{ code: number; stdout: string; stderr: string; timedOut?: boolean }> {
  const root = workspaceRoot();
  if (!existsSync(root)) mkdirSync(root, { recursive: true });
  return new Promise((resolvePromise) => {
    const proc = spawn('/bin/bash', ['-c', cmd], { cwd: root, env: spawnEnv() });
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      proc.kill('SIGKILL');
    }, 30_000);
    proc.stdout?.on('data', (b: Buffer) => {
      if (stdout.length < 262_144) stdout += b.toString('utf-8');
    });
    proc.stderr?.on('data', (b: Buffer) => {
      if (stderr.length < 262_144) stderr += b.toString('utf-8');
    });
    proc.on('error', (e) => {
      clearTimeout(timer);
      resolvePromise({ code: -1, stdout, stderr: `${stderr}${e}` });
    });
    proc.on('close', (code) => {
      clearTimeout(timer);
      resolvePromise({ code: code ?? -1, stdout, stderr, ...(timedOut ? { timedOut: true } : {}) });
    });
  });
}

/* Agent locating primitive 1: line-range read. Streams lines [offset, offset+limit) so large files (GB-scale CSVs in external data roots) need not be read into memory. Each line is truncated to 8KB; reachedEnd tells whether the file end was reached. */
function readLines(abs: string, offset: number, limit: number): Promise<{ lines: string[]; reachedEnd: boolean }> {
  return new Promise((resolvePromise, rejectPromise) => {
    const collected: string[] = [];
    let lineno = 0;
    let reachedEnd = false;
    let earlyStop = false;
    const rl = createInterface({ input: createReadStream(abs, { encoding: 'utf-8' }), crlfDelay: Infinity });
    rl.on('line', (line: string) => {
      /* After close(), node line events may still fire (stream buffering), so collection must be stopped explicitly; otherwise the resolved array keeps being filled and the line count exceeds limit */
      if (earlyStop) return;
      lineno += 1;
      if (lineno >= offset) collected.push(line.length > 8192 ? `${line.slice(0, 8192)}…（单行超 8KB 已截断）` : line);
      if (collected.length >= limit) {
        earlyStop = true;
        rl.close();
      }
    });
    rl.on('close', () => {
      reachedEnd = !earlyStop;
      resolvePromise({ lines: collected, reachedEnd });
    });
    rl.on('error', rejectPromise);
  });
}

/* Agent locating primitive 3: data file profile. One scan yields line count/bytes/columns/samples and optional field value distributions, replacing data-probing micro-operations like wc -l + head + ad-hoc per-line counting. csv/tsv columns are split by delimiter; jsonl has one JSON object per line (unparseable lines are counted as badRows and skipped). GB-scale files are counted as a stream with an 8s time budget (on timeout counting stops and truncated is set: the line count is a lower bound). */
interface ProfileStats {
  distinct: number;
  /** True when distinct values exceed the collection cap (5000): the distribution lists only the top 20 */
  truncated: boolean;
  top: [string, number][];
}

interface ProfileResult {
  sizeBytes: number;
  rows: number;
  badRows: number;
  columns: string[];
  /** Sample records (each truncated to 500 chars): the first few, not a random sample */
  samples: string[];
  fieldStats?: ProfileStats;
  truncated: boolean;
}

/** Single-line CSV parsing (RFC4180 quotes / doubled-quote escaping); null means the closing quote is missing (multi-line field, needs buffered joining) */
function parseCsvLine(line: string, delimiter: string): string[] | null {
  const values: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      values.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (inQuotes) return null;
  values.push(cur);
  return values;
}

const PROFILE_COLUMN_SAMPLE = 500;
const PROFILE_SAMPLE_COUNT = 3;
const PROFILE_STATS_CAP = 5000;
const PROFILE_TOP_N = 20;

function profileFile(abs: string, field?: string): Promise<ProfileResult> {
  const ext = extname(abs).toLowerCase();
  return new Promise((resolvePromise, rejectPromise) => {
    const delimiter = ext === '.tsv' ? '\t' : ',';
    const result: ProfileResult = {
      sizeBytes: statSync(abs).size,
      rows: 0,
      badRows: 0,
      columns: [],
      samples: [],
      truncated: false,
    };
    let csvBuffer: string | null = null;
    const counts = new Map<string, number>();
    const deadline = Date.now() + 8000;
    const rl = createInterface({ input: createReadStream(abs, { encoding: 'utf-8' }), crlfDelay: Infinity });
    rl.on('line', (line: string) => {
      if (Date.now() > deadline) {
        result.truncated = true;
        rl.close();
        return;
      }
      let record: Record<string, unknown> | null = null;
      if (ext === '.jsonl') {
        try {
          const parsed = JSON.parse(line);
          record = parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null;
          if (!record) result.badRows += 1;
        } catch {
          result.badRows += 1;
        }
      } else {
        /* csv: RFC4180 quote state machine: delimiters, newlines and doubled quotes inside quotes are field content; multi-line fields are joined via buffering (parseCsvLine returning null means an unclosed quote). tsv has no quote-escaping semantics and is split by delimiter directly. */
        csvBuffer = csvBuffer === null ? line : `${csvBuffer}\n${line}`;
        const values = ext === '.csv' ? parseCsvLine(csvBuffer, delimiter) : csvBuffer.split(delimiter);
        if (values === null) return; /* Multi-line field: keep buffering the next physical line */
        csvBuffer = null;
        /* csv/tsv: the first line is the header; each following line maps to a record by column position */
        if (result.columns.length === 0) {
          if (line.trim()) result.columns = values.map((c) => c.trim());
          return;
        }
        record = Object.fromEntries(result.columns.map((c, i) => [c, values[i] ?? '']));
      }
      if (!record) return;
      result.rows += 1;
      if (result.rows <= PROFILE_COLUMN_SAMPLE) {
        for (const k of Object.keys(record)) if (!result.columns.includes(k)) result.columns.push(k);
        if (result.rows <= PROFILE_SAMPLE_COUNT) {
          const s = JSON.stringify(record);
          result.samples.push(s.length > 500 ? `${s.slice(0, 500)}…` : s);
        }
      }
      if (field !== undefined && field !== '' && field in record) {
        const v = String(record[field]);
        if (counts.size < PROFILE_STATS_CAP || counts.has(v)) counts.set(v, (counts.get(v) ?? 0) + 1);
      }
    });
    rl.on('close', () => {
      if (field !== undefined && field !== '') {
        result.fieldStats = {
          distinct: counts.size,
          truncated: counts.size >= PROFILE_STATS_CAP,
          top: [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, PROFILE_TOP_N),
        };
      }
      resolvePromise(result);
    });
    rl.on('error', rejectPromise);
  });
}

/* Agent locating primitive 2: recursive regex search. Returns 'relative path:line number:line content' (truncated to 300 chars). Skips .git/node_modules and binary files (NUL in the first 4KB); each file is streamed line by line, so GB-scale data files can be searched. Stops with truncated set when the 8s time budget, the 3000-file cap or maxResults is reached, hinting to narrow path/pattern instead of silently returning a seemingly complete result. */
const GREP_SKIP_DIRS = new Set(['.git', 'node_modules', '__pycache__', '.locks', '.vite', '.ruff_cache', '.pytest_cache']);

function looksBinary(abs: string): boolean {
  let fd: number | null = null;
  try {
    fd = openSync(abs, 'r');
    const buf = Buffer.alloc(4096);
    const n = readSync(fd, buf, 0, 4096, 0);
    return buf.subarray(0, n).includes(0);
  } catch {
    return true;
  } finally {
    if (fd !== null) closeSync(fd);
  }
}

async function grepFiles(
  re: RegExp,
  baseRoot: string,
  relPath: string,
  maxResults: number,
  state: { matches: string[]; scanned: number; truncated: boolean; deadline: number },
  skipDirs: readonly string[] = [],
): Promise<void> {
  if (state.matches.length >= maxResults || state.truncated) return;
  const abs = join(baseRoot, relPath);
  if (!existsSync(abs)) return;
  if (statSync(abs).isDirectory()) {
    const dirName = relPath.split(sep).pop() ?? '';
    if (GREP_SKIP_DIRS.has(dirName) || skipDirs.includes(dirName)) return;
    for (const name of readdirSync(abs)) {
      if (state.scanned >= 3000 || Date.now() > state.deadline) {
        state.truncated = true;
        return;
      }
      await grepFiles(re, baseRoot, join(relPath, name), maxResults, state, skipDirs);
      if (state.matches.length >= maxResults) {
        state.truncated = true;
        return;
      }
    }
    return;
  }
  state.scanned += 1;
  if (Date.now() > state.deadline || looksBinary(abs)) {
    if (Date.now() > state.deadline) state.truncated = true;
    return;
  }
  await new Promise<void>((resolvePromise) => {
    const rl = createInterface({ input: createReadStream(abs, { encoding: 'utf-8' }), crlfDelay: Infinity });
    let lineno = 0;
    let stop = false;
    rl.on('line', (line: string) => {
      if (stop) return;
      lineno += 1;
      if (re.test(line)) {
        state.matches.push(`${relPath.split(sep).join('/')}:${lineno}:${line.length > 300 ? `${line.slice(0, 300)}…` : line}`);
        if (state.matches.length >= maxResults) {
          stop = true;
          state.truncated = true;
          rl.close();
        }
      }
    });
    rl.on('close', () => resolvePromise());
    rl.on('error', () => resolvePromise());
  });
}

async function readJsonBody(req: { on?: any; headers?: Record<string, string | string[] | undefined> }): Promise<any> {
  /* CSRF guard: a page on another origin can only send a `text/plain` / form body without a CORS
   * preflight, and the dev server grants no cross-origin JSON preflight. A browser request (one with an
   * Origin header) must therefore be JSON; a non-browser caller sends no Origin and is unaffected. */
  const origin = req.headers?.origin;
  const contentType = String(req.headers?.['content-type'] ?? '');
  if (origin && contentType && !contentType.startsWith('application/json')) {
    throw new Error('cross-origin requests must send application/json');
  }
  const chunks: Buffer[] = [];
  await new Promise<void>((resolve, reject) => {
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => resolve());
    req.on('error', reject);
  });
  return JSON.parse(Buffer.concat(chunks).toString('utf-8') || '{}');
}

/* Sanitizes special-token literals (request side only, model-agnostic). Training data often embeds protocol-reserved strings of various models, such as ChatML's <|im_end|> or DeepSeek's fullwidth-pipe variants. Once they enter chat history, the upstream tokenizer's safety check rejects the whole request ('Disallowed special token found'), every send in that session fails from then on, and the error does not say which message is poisoned. Rather than enumerating token tables, this breaks the shared pipe-prefix shape: tokenizers match special tokens as full strings, so inserting a zero-width space after '<' in every sequence starting with <| or its fullwidth-pipe variant prevents a match regardless of length or closing. Normal text rarely contains <| (markdown tables and shell redirections do not use it); Gemma-style <start_of_turn> is indistinguishable from HTML tags and is deliberately left alone. A log line is emitted whenever sanitization happens. */
const SPECIAL_TOKEN_RE = /<[|｜]/g;
function sanitizeSpecialTokens(body: { messages?: unknown[] }): number {
  let count = 0;
  const scrub = (s: string) =>
    s.replace(SPECIAL_TOKEN_RE, (m) => {
      count += 1;
      return `<\u200b${m.slice(1)}`;
    });
  for (const msg of body.messages ?? []) {
    const m = msg as { content?: unknown; tool_calls?: Array<{ function?: { arguments?: unknown } }> };
    /* content has two shapes: a plain text string, or text parts inside a multimodal parts array */
    if (typeof m.content === 'string') m.content = scrub(m.content);
    else if (Array.isArray(m.content)) {
      for (const part of m.content) {
        const p = part as { text?: unknown };
        if (p && typeof p.text === 'string') p.text = scrub(p.text);
      }
    }
    /* Tool-call arguments of the assistant are JSON strings that also get rendered into the prompt through the chat template; poisoned data fragments written into tool arguments would leak out here. */
    if (Array.isArray(m.tool_calls)) {
      for (const call of m.tool_calls) {
        const fn = call?.function;
        if (fn && typeof fn.arguments === 'string') fn.arguments = scrub(fn.arguments);
      }
    }
  }
  return count;
}

/** Deploy task executor. Each deployment is one `python -m swift.dev.cli.deploy` subprocess (ATTACHED mode, deliberately without --detach): the process is owned by this service and stopping means SIGTERM (the driver shuts down Serve and the in-process Ray cluster gracefully). Multiple deployments are separate in-process clusters, each with its own port and the standard /v1 path. The task table is in-memory only, since attached deployments live as long as this service. Once ready, the endpoint is registered in ~/.trainbench/models.json (immediately usable on the chat/model pages) and removed on stop or failure. */
interface DeployTask {
  id: string;
  /** Public model name (--served_model_name, also the registry name in models.json) */
  servedName: string;
  /** User display name (rename); the list falls back to servedName when unset */
  name?: string;
  model: string;
  engine: string;
  port: number;
  status: 'starting' | 'running' | 'failed' | 'stopped';
  pid?: number;
  startedAt: string;
  /** Last activity time (refreshed by logs/status changes/renames; same format as startedAt); the list is sorted by it descending, falling back to startedAt */
  updatedAt?: string;
  /** Ring log (keeps the last 500 lines) */
  log: string[];
  registered: boolean;
  /** GPU indices to use (local mode, CUDA_VISIBLE_DEVICES); undefined = unrestricted */
  gpus?: number[];
  /** GPU count in cluster mode (remote resources only declare a count; mutually exclusive with gpus) */
  gpuCount?: number;
  /** Ray cluster address (--ray_address); empty = a dedicated cluster inside the task */
  rayAddress?: string;
  /** Tensor parallelism (effective when >1): spawn maps it to --vllm_tensor_parallel_size / --sglang_tp_size by engine */
  tp?: number;
  /** Pipeline parallelism (effective when >1): --vllm_pipeline_parallel_size / --sglang_pp_size */
  pp?: number;
  /** Expert parallelism (MoE): --vllm_enable_expert_parallel / --sglang_enable_ep_moe */
  ep?: boolean;
  /** Plugin sources (--external_plugins), registered in plugins.json */
  plugins?: string[];
  /** LoRA adapters (--adapters): checkpoint directories produced by training; supports the name=path form */
  adapters?: string[];
  /** Merge a single LoRA into the weights before serving (--merge_lora true): merged at startup, so requests need no adapter routing */
  mergeLora?: boolean;
  /** Raw extra args typed into the will-run command field (tokenized and appended at spawn) */
  extraArgs?: string;
}

const deployTasks = new Map<string, DeployTask & { proc?: ChildProcess }>();

function pushLog(task: DeployTask & { proc?: ChildProcess }, line: string): void {
  task.updatedAt = touchStamp();
  pushTaskLog(task, line);
}

function pickFreePort(from: number): Promise<number> {
  return new Promise((resolve, reject) => {
    const tryPort = (p: number): void => {
      const srv = createServer();
      srv.once('error', () => srv.close(() => tryPort(p + 1)));
      srv.listen(p, '0.0.0.0', () => srv.close(() => resolve(p)));
    };
    tryPort(from);
    setTimeout(() => reject(new Error('no free port')), 8000);
  });
}

/* Per-deployment Ray session root (RAY_TMPDIR): when ray.init() gets no address it reads /tmp/ray/ray_current_cluster and joins an existing local cluster; Serve's listening port is then fixed by that first cluster and the port chosen in the form is silently ignored (the engine serves on the old port while the gateway and readiness probe use the new one, so the deployment hangs in 'starting' forever). A dedicated tempdir keeps Ray from finding an existing cluster and starts this deployment's own in-process cluster, making the port field effective and deployments independent. */
function rayTmpDir(id: string): string {
  /* Keep the prefix short: Ray appends ray/session_<timestamp_pid>/sockets/plasma_store (a fixed ~69 chars) under this root, and AF_UNIX paths are limited to 107 chars */
  return join(tmpdir(), `ray-wd-${id}`);
}

/* Readiness is probed with a minimal chat request rather than /v1/models: the Ray Serve gateway is ready before the sampler, so /v1/models returns 200 while the engine is still initializing (or retrying a failed init), which would mark an unusable deployment as running. A real max_tokens=1 request is the only check that reaches the sampler (the gateway's deep healthz endpoint always returns 503 for sampler deployments). Serve rejects it (503/timeout) until ready and returns 200 afterwards; a failed probe has no side effects (retried next round). */
async function waitUntilReady(task: DeployTask & { proc?: ChildProcess }): Promise<void> {
  const url = `http://127.0.0.1:${task.port}/v1/chat/completions`;
  const deadline = Date.now() + 15 * 60 * 1000;
  while (Date.now() < deadline && task.status === 'starting') {
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: task.servedName,
          messages: [{ role: 'user', content: 'ping' }],
          max_tokens: 1,
        }),
        signal: AbortSignal.timeout(15_000),
      });
      if (res.ok) {
        /* The process may have exited and reached a terminal state (failed/stopped) while fetch was in flight: do not overwrite */
        if (task.status !== 'starting') return;
        task.status = 'running';
        task.updatedAt = touchStamp();
        registerDeployedModel(task);
        return;
      }
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
  /* Not ready after 15 minutes: mark as failed instead of staying in 'starting' forever; the log names the probed port so the state can be diagnosed. The process is kept so a slow-starting large model can still be judged manually and stopped. */
  if (task.status === 'starting') {
    task.status = 'failed';
    pushLog(task, errMsg(`[TrainBench] 端口 ${task.port} 15 分钟内未就绪，部署判为失败；查看上方日志排因，无用则停止任务释放显卡`, `[TrainBench] Port ${task.port} not ready within 15 minutes; deploy judged failed. Check the log above for the cause, or stop the task to free the GPUs`));
  }
}

/** Adapter entry -> the name requests route to, mirroring swift's split_served_name (only a bare name before '=' splits, so a path containing '=' survives) and its adapter-N default for unnamed entries. */
function adapterServedNames(adapters: string[]): string[] {
  return adapters.map((item, index) => {
    const eq = item.indexOf('=');
    const head = eq > 0 ? item.slice(0, eq) : '';
    return head && !head.includes('/') && !head.includes('\\') ? head : `adapter-${index + 1}`;
  });
}

/** The name requests use for the base weights, mirroring the spawn side: with adapter routing ms-swift names the base after the model basename and keeps the served name on the adapter key, so both stay routable. */
function publicModelName(task: DeployTask): string {
  return task.adapters?.length && !task.mergeLora ? task.model.split('/').filter(Boolean).pop()! : task.servedName;
}

/** Model ids this deployment serves: the base entry plus one per named adapter (v5 routes a request to an adapter by its name, so base and adapter are comparable on one endpoint). merge_lora bakes the adapter into the weights, leaving no adapter name routable. */
function deployedModelIds(task: DeployTask): string[] {
  const ids = [publicModelName(task)];
  if (task.mergeLora) return ids;
  for (const name of adapterServedNames(task.adapters ?? [])) {
    if (!ids.includes(name)) ids.push(name);
  }
  return ids;
}

/** Registers the deployment in models.json: immediately visible in the chat dropdown and the model management page. A deployment serving named adapters registers each of them too, so the chat page can compare base and adapter side by side. */
function registerDeployedModel(task: DeployTask): void {
  try {
    const ids = deployedModelIds(task);
    const models = loadModels().filter((m) => !ids.includes(m.id));
    const baseUrl = `http://127.0.0.1:${task.port}/v1`;
    for (const id of ids) {
      models.push({ id, baseUrl, apiKey: '', model: id, note: 'swift 部署' });
    }
    saveModels(models);
    task.registered = true;
  } catch (e) {
    pushLog(task, `[TrainBench] failed to register model: ${e}`);
  }
}

function unregisterDeployedModel(task: DeployTask): void {
  if (!task.registered) return;
  try {
    const ids = deployedModelIds(task);
    saveModels(loadModels().filter((m) => !ids.includes(m.id)));
    task.registered = false;
  } catch {
    /* best effort */
  }
}

function publicTask(t: DeployTask & { proc?: ChildProcess }) {
  return publicOf(t);
}

/* Eval task executor: one task = the model under test (a models.json entry) x several datasets, run serially as `swift eval --eval_url <endpoint> --eval_dataset <dataset>` subprocesses. One subprocess per dataset because EvalScope's limit is global at TaskConfig level, so evaluating a subset of each dataset requires separate calls each with --eval_limit. Reports are appended per dataset to resultJsonl and read back for the frontend when the task finishes. */
interface EvalItem {
  dataset: string;
  /** Evaluate only the first N items; undefined = all */
  limit?: number;
  /** Per-dataset dataset_args (e.g. subset_list passthrough): JSON-serialized into --eval_dataset_args */
  datasetArgs?: Record<string, unknown>;
}

interface EvalTask {
  id: string;
  /** models.json entry id (model under test) */
  modelId: string;
  /** User display name (rename); when unset the list falls back to 'model - dataset summary' */
  name?: string;
  /** Real model name on the server side (model field of the request body) */
  model: string;
  baseUrl: string;
  items: EvalItem[];
  /** Index of the item currently running (0-based; progress = current+1 / items.length) */
  current: number;
  status: 'starting' | 'running' | 'done' | 'failed' | 'stopped';
  startedAt: string;
  /** Last activity time (refreshed by logs/status changes/renames; same format as startedAt); the list is sorted by it descending, falling back to startedAt */
  updatedAt?: string;
  /** Ring log (keeps the last 500 lines) */
  log: string[];
  outputDir: string;
  resultJsonl: string;
  /** Per-dataset report lines read back from resultJsonl after completion */
  report?: { dataset: string; rows: unknown[] }[];
  /* Local direct-eval mode (used by the research watcher / agent): --model base + --adapters checkpoint, no server and no port. When set, the eval_url/api key path is bypassed. */
  local?: { model: string; adapters?: string[]; gpus?: number[] };
  /* Gateway form: the model under test is an OpenAI-compatible endpoint the caller names, optionally with a twinkle:// LoRA adapter sent as adapter_uri. No models.json entry is involved, so a visitor can score their own remote checkpoint with their own token. */
  remote?: { baseUrl: string; apiKey: string; model: string; adapterUri?: string };
  /** Credential fingerprint that owns the task (exhibition mode filters the list by it) */
  owner?: string;
  /** Plugin sources (--external_plugins), registered in plugins.json */
  plugins?: string[];
  /** Raw extra args typed into the will-run command field (tokenized and appended at each dataset spawn) */
  extraArgs?: string;
  proc?: ChildProcess;
}

const evalTasks = new Map<string, EvalTask>();

/* Requests in flight against a remote gateway per eval process (EvalScope's eval_num_proc). The default 16 is meant for a local endpoint; a shared remote service is kept at 4. */
const REMOTE_EVAL_CONCURRENCY = 4;

/* Last conversation token seen per conversation (exhibition mode keeps the token in the browser): a wakeup turn started by the watcher has no request of its own, so it reuses the token the page sent with that conversation's last turn. In memory only - after a restart the events stay queued until the visitor submits a turn again. */
const convKeys = new Map<string, string>();

function pushEvalLog(task: EvalTask, line: string): void {
  task.updatedAt = touchStamp();
  pushTaskLog(task, line);
}

/** Reads per-dataset reports from resultJsonl: one {Native: [row], ...} record per line (one line appended per dataset). The dataset name is taken from Native[0].dataset_name; there is no top-level dataset field, and pairing by items index would misalign when a failed dataset leaves no line. */
function readEvalReport(file: string): { dataset: string; rows: unknown[] }[] {
  try {
    return readFileSync(file, 'utf-8')
      .split('\n')
      .filter(Boolean)
      .map((l) => {
        const rec = JSON.parse(l) as { Native?: Array<{ dataset_name?: string }> };
        const rows = rec.Native ?? [];
        return { dataset: rows[0]?.dataset_name ?? '', rows };
      })
      .filter((r) => r.dataset);
  } catch {
    return [];
  }
}

function publicEvalTask(t: EvalTask) {
  const p = publicOf(t);
  /* The gateway credential never leaves the server */
  return p.remote ? { ...p, remote: { ...p.remote, apiKey: p.remote.apiKey ? MASK : '' } } : p;
}

/** EvalScope dataset registry (290 benchmarks): exported as JSON by spawning python once and cached in a module variable, since the registry is fixed per installed version. description is the first body paragraph after the Overview heading (max 400 chars); subsets lists a dataset's subsets (e.g. ceval's 52 subjects) and is passed down via eval_dataset_args as {dataset: {subset_list: [...]}} (the key must be subset_list; EvalScope silently drops unknown keys). */
let evalDatasetsCache: { name: string; prettyName: string; tags: string[]; metrics: string[]; description?: string; subsets?: string[] }[] | null = null;

function listEvalDatasets(): Promise<
  { name: string; prettyName: string; tags: string[]; metrics: string[]; description?: string; subsets?: string[] }[]
> {
  if (evalDatasetsCache) return Promise.resolve(evalDatasetsCache);
  return new Promise((resolvePromise, rejectPromise) => {
    const script =
      'import json\n' +
      'from evalscope.api.registry import BENCHMARK_REGISTRY\n' +
      'def first_para(md):\n' +
      "    parts = [p.strip() for p in (md or '').split('\\n\\n')]\n" +
      '    for i, p in enumerate(parts):\n' +
      "        if p.startswith('#'):\n" +
      '            for q in parts[i + 1:]:\n' +
      "                if q and not q.startswith('#'):\n" +
      '                    return q[:400]\n' +
      '            break\n' +
      "    return (parts[0] if parts else '')[:400]\n" +
      'out = []\n' +
      'for name, meta in sorted(BENCHMARK_REGISTRY.items()):\n' +
      "    out.append({'name': name, 'prettyName': getattr(meta, 'pretty_name', None) or name," +
      " 'tags': list(getattr(meta, 'tags', None) or []), 'metrics': [m.get('name', '') if isinstance(m, dict) else str(m)" +
      ' for m in (getattr(meta, "metric_list", None) or [])],' +
      " 'description': first_para(getattr(meta, 'description', None)) or None," +
      " 'subsets': list(getattr(meta, 'subset_list', None) or []) or None})\n" +
      'print(json.dumps(out))';
    const proc = spawn(resolvePython(), ['-c', script], { stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '';
    let err = '';
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    proc.stderr?.on('data', (b: Buffer) => {
      err += b.toString('utf-8');
    });
    proc.on('error', (e) => rejectPromise(e));
    proc.on('close', (code) => {
      if (code !== 0) {
        rejectPromise(new Error(`evalscope registry 探测失败 (exit ${code}): ${err.slice(0, 300)}`));
        return;
      }
      try {
        evalDatasetsCache = JSON.parse(out.trim().split('\n').pop() ?? '[]');
        resolvePromise(evalDatasetsCache);
      } catch (e) {
        rejectPromise(e);
      }
    });
  });
}

/** Eval chain: spawns datasets serially. Fails fast (later datasets do not run, reports of finished datasets remain); a stop (DELETE) kills the current subprocess and aborts the chain. Reports are read back once all datasets have run. */
async function runEvalChain(task: EvalTask): Promise<void> {
  task.status = 'running';
  /* Local direct-eval mode bypasses models.json (no key, no url); api mode is unchanged */
  const apiKey = task.local ? undefined : task.remote ? task.remote.apiKey : resolveModelForOwner(task.modelId, task.owner)?.apiKey;
  for (let i = 0; i < task.items.length; i++) {
    if (task.status !== 'running') return;
    const item = task.items[i];
    task.current = i;
    const model = task.local ? task.local.model : task.model;
    const args = [
      '-m', 'swift.dev.cli.eval',
      '--model', model,
      ...(task.local?.adapters?.length ? ['--adapters', ...task.local.adapters] : []),
      ...(task.local ? [] : ['--eval_url', task.baseUrl]),
      '--eval_dataset', item.dataset,
      ...(item.datasetArgs ? ['--eval_dataset_args', JSON.stringify(item.datasetArgs)] : []),
      '--eval_output_dir', task.outputDir,
      '--result_jsonl', task.resultJsonl,
      ...(task.plugins?.length ? ['--external_plugins', ...task.plugins] : []),
      ...(item.limit ? ['--eval_limit', String(item.limit)] : []),
      ...(task.local || !apiKey ? [] : ['--eval_api_key', apiKey]),
      /* Gateway form: the LoRA travels as adapter_uri in the request body (EvalScope passes generation_config.extra_body through the OpenAI client into the body top level, where twinkle-server reads it), and the request fan-out is kept small because the endpoint is a shared remote service */
      ...(task.remote?.adapterUri
        ? ['--eval_generation_config', JSON.stringify({ extra_body: { adapter_uri: task.remote.adapterUri } })]
        : []),
      ...(task.remote ? ['--eval_num_proc', String(REMOTE_EVAL_CONCURRENCY)] : []),
      ...splitExtraArgs(task.extraArgs ?? ''),
    ];
    pushEvalLog(
      task,
      `$ [${item.dataset}] ${resolvePython()} -m swift.dev.cli.eval --model ${model}` +
        `${task.local?.adapters?.length ? ` --adapters ${task.local.adapters.join(' ')}` : ''}` +
        `${task.local ? '' : ` --eval_url ${task.baseUrl}`} --eval_dataset ${item.dataset}${item.limit ? ` --eval_limit ${item.limit}` : ''}${item.datasetArgs ? ` --eval_dataset_args ${JSON.stringify(item.datasetArgs)}` : ''}`,
    );
    const code = await new Promise<number>((resolvePromise) => {
      const proc = spawn(resolvePython(), args, {
        env: {
          ...spawnEnv(),
          USE_SWIFT_V5: '1',
          ...(task.local?.gpus?.length ? { CUDA_VISIBLE_DEVICES: task.local.gpus.join(',') } : {}),
        },
        cwd: taskCwd(),
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      task.proc = proc;
      const onChunk = (buf: Buffer) =>
        buf.toString('utf-8').split('\n').filter(Boolean).forEach((l) => pushEvalLog(task, l));
      proc.stdout?.on('data', onChunk);
      proc.stderr?.on('data', onChunk);
      proc.on('error', (e) => {
        pushEvalLog(task, errMsg(`[TrainBench] eval spawn 失败: ${e}`, `[TrainBench] eval spawn failed: ${e}`));
        resolvePromise(-1);
      });
      proc.on('exit', (c) => resolvePromise(c ?? -1));
    });
    task.proc = undefined;
    if (task.status !== 'running') break; /* Stopped: exit comes from kill, do not advance */
    if (code !== 0) {
      pushEvalLog(task, errMsg(`[TrainBench] ${item.dataset} 评测失败 (exit ${code})，后续评测集不再执行`, `[TrainBench] eval on ${item.dataset} failed (exit ${code}); the remaining datasets are skipped`));
      task.status = 'failed';
      break;
    }
    pushEvalLog(task, errMsg(`[TrainBench] ${item.dataset} 完成`, `[TrainBench] eval on ${item.dataset} completed`));
  }
  /* A stop may land between the last dataset's exit and this point: do not overwrite the already-decided terminal state */
  if (task.status === 'running') task.status = 'done';
  /* Reports of finished datasets are read back for any terminal state (including the part completed before a failure/stop) */
  task.report = readEvalReport(task.resultJsonl);
  const { proc: _proc, log: _log, ...evalSnapshot } = task;
  /* The gateway credential never reaches history.json */
  recordHistory('eval', (evalSnapshot.remote
    ? { ...evalSnapshot, remote: { ...evalSnapshot.remote, apiKey: evalSnapshot.remote.apiKey ? MASK : '' } }
    : evalSnapshot) as Record<string, unknown>);
}

/* Export task: one swift export subprocess (a combination of LoRA merge / quantization / hub push). Attached lifecycle like deploy/eval: TrainBench owns the subprocess and stopping means SIGTERM. Export is a bounded job, so exit 0 means done; the output directory is shallow-scanned into artifacts for the detail page. */
interface ExportTask {
  id: string;
  /** User display name (rename); when unset the list falls back to 'source - operation summary' */
  name?: string;
  /** Base model (hub id or local path) */
  model: string;
  /** LoRA adapter (training checkpoint directory); required when mergeLora is set */
  adapters?: string;
  mergeLora: boolean;
  /** awq / gptq / bnb; bit width follows the method (awq|gptq=int4, bnb=int8) */
  quantMethod?: 'awq' | 'gptq' | 'bnb';
  /** Calibration dataset for awq / gptq (required by CLI validation) */
  calibDataset?: string;
  pushToHub: boolean;
  hubModelId?: string;
  outputDir: string;
  /** GPU indices to use (CUDA_VISIBLE_DEVICES); undefined = unrestricted (default card 0) */
  gpus?: number[];
  /** Plugin sources (--external_plugins), registered in plugins.json */
  plugins?: string[];
  /** Raw extra args typed into the will-run command field (tokenized and appended at spawn) */
  extraArgs?: string;
  status: 'running' | 'done' | 'failed' | 'stopped';
  startedAt: string;
  /** Last activity time (refreshed by logs/status changes/renames; same format as startedAt); the list is sorted by it descending, falling back to startedAt */
  updatedAt?: string;
  /** Ring log (keeps the last 500 lines) */
  log: string[];
  /** Shallow scan of outputDir after completion (file names + sizes in bytes) */
  artifacts?: { name: string; size: number }[];
  proc?: ChildProcess;
}

const exportTasks = new Map<string, ExportTask>();

function pushExportLog(task: ExportTask, line: string): void {
  task.updatedAt = touchStamp();
  pushTaskLog(task, line);
}

function publicExportTask(t: ExportTask) {
  return publicOf(t);
}

/** Same arguments as the task executor spawn: the detail page's create-command view is assembled with the same logic */
function exportArgs(task: ExportTask): string[] {
  const bits = task.quantMethod === 'bnb' ? 8 : 4;
  return [
    '-m', 'swift.dev.cli.export',
    '--model', task.model,
    ...(task.adapters ? ['--adapters', task.adapters] : []),
    ...(task.mergeLora ? ['--merge_lora', 'true'] : []),
    ...(task.quantMethod
      ? ['--quant_method', task.quantMethod, '--quant_bits', String(bits)]
      : []),
    ...(task.quantMethod === 'awq' || task.quantMethod === 'gptq'
      ? ['--dataset', task.calibDataset ?? '']
      : []),
    ...(task.pushToHub ? ['--push_to_hub', 'true'] : []),
    ...(task.pushToHub && task.hubModelId ? ['--hub_model_id', task.hubModelId] : []),
    ...(task.plugins?.length ? ['--external_plugins', ...task.plugins] : []),
    ...splitExtraArgs(task.extraArgs ?? ''),
    '--output_dir', task.outputDir,
  ];
}

function runExportTask(task: ExportTask): void {
  task.status = 'running';
  const args = exportArgs(task);
  pushExportLog(task, `$ ${resolvePython()} ${args.join(' ')}`);
  const proc = spawn(resolvePython(), args, {
    cwd: taskCwd(),
    env: {
      ...spawnEnv(),
      USE_SWIFT_V5: '1',
      /* Quantization/merge is a GPU job: honor the selected card to avoid landing on the occupied default card 0 */
      ...(task.gpus?.length ? { CUDA_VISIBLE_DEVICES: task.gpus.join(',') } : {}),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  task.proc = proc;
  const onChunk = (buf: Buffer) =>
    buf.toString('utf-8').split('\n').filter(Boolean).forEach((l) => pushExportLog(task, l));
  proc.stdout?.on('data', onChunk);
  proc.stderr?.on('data', onChunk);
  proc.on('error', (e) => pushExportLog(task, errMsg(`[TrainBench] export spawn 失败: ${e}`, `[TrainBench] export spawn failed: ${e}`)));
  proc.on('exit', (code) => {
    task.proc = undefined;
    /* Exit caused by a stop (SIGTERM) is not a failure */
    if (task.status !== 'running') {
      const { proc: _p, log: _l, ...earlySnapshot } = task;
      recordHistory('export', earlySnapshot as Record<string, unknown>);
      return;
    }
    if (code === 0) {
      task.status = 'done';
      pushExportLog(task, errMsg('[TrainBench] 导出完成', '[TrainBench] Export completed'));
      try {
        task.artifacts = readdirSync(task.outputDir)
          .filter((f) => f !== 'output.log')
          .map((f) => {
            const st = statSync(join(task.outputDir, f));
            return { name: f, size: st.isFile() ? st.size : 0 };
          })
          .sort((a, b) => a.name.localeCompare(b.name));
      } catch {
        /* Output dir missing or unreadable: leave the artifact list empty; the error is already logged */
      }
    } else {
      task.status = 'failed';
      pushExportLog(task, errMsg(`[TrainBench] 导出失败 (exit ${code ?? -1})`, `[TrainBench] Export failed (exit ${code ?? -1})`));
    }
    const { proc: _proc, log: _log, ...exportSnapshot } = task;
    recordHistory('export', exportSnapshot as Record<string, unknown>);
  });
}

/* Training task: one `swift sft` subprocess (USE_SWIFT_V5 routes to the dev side). Core form fields are structured (model/datasets/tuner/plugins/GPU selection); the other training knobs travel freely as params KV (key = CLI flag name), so the backend needs no field per hyperparameter. Full spawn args are assembled at creation time and stored in args, keeping spawn and the detail page's create command in sync. */
interface TrainMetric {
  step: number;
  loss?: number;
  lr?: number;
  gradNorm?: number;
  epoch?: number;
  /* Algorithm-specific metrics (reward, rewards/margins, etc.): keys match the metric names in log lines */
  extra?: Record<string, number>;
}

/* Metrics bound: a long run logs tens of thousands of steps, so memory and the 2s poll payload would grow without limit. Decimating keeps the whole step range (the x axis still starts at the first logged step) by keeping each bucket's lowest and highest loss, so spikes survive - an even sample would flatten them. */
const METRICS_KEEP = 4000;
const METRICS_WIRE = 2000;

function decimateMetrics(metrics: TrainMetric[], limit: number): TrainMetric[] {
  if (metrics.length <= limit) return metrics;
  const buckets = Math.max(1, Math.floor((limit - 2) / 2));
  const size = metrics.length / buckets;
  /* The first and last points are pinned: the head is where the x axis starts, the tail is the current step and the dot drawn at the curve's end */
  const out: TrainMetric[] = [metrics[0]];
  for (let b = 0; b < buckets; b += 1) {
    const from = Math.floor(b * size);
    const to = Math.min(metrics.length, Math.floor((b + 1) * size));
    if (from >= to) continue;
    let lo = from;
    let hi = from;
    for (let i = from + 1; i < to; i += 1) {
      const v = metrics[i].loss ?? Number.NEGATIVE_INFINITY;
      if (v < (metrics[lo].loss ?? Number.NEGATIVE_INFINITY)) lo = i;
      if (v > (metrics[hi].loss ?? Number.NEGATIVE_INFINITY)) hi = i;
    }
    const first = Math.min(lo, hi);
    const second = Math.max(lo, hi);
    if (metrics[first] !== metrics[0]) out.push(metrics[first]);
    if (second !== first && metrics[second] !== metrics[0]) out.push(metrics[second]);
  }
  const last = metrics[metrics.length - 1];
  if (out[out.length - 1] !== last) out.push(last);
  return out;
}

interface TrainTask {
  id: string;
  /** User display name (rename); when unset the list falls back to 'model - tuner - dataset summary' */
  name?: string;
  /* Adopted tasks have no subprocess handle, only the recorded pid */
  pid?: number;
  /* v5 has only three training commands: sft / pt / rl. dpo, grpo, gkd, opsd and others are all algorithm variants of `swift rl --rl_type <t>` (the 12-value Literal of RLConfig.rl_type), not standalone commands; the module name is derived as swift.dev.cli.<taskType>. 'code' is a fourth form: user-written Python against the swift.dev native API, saved to workspace/train-code/<id>.py and run by the interpreter (POST mode='code'). */
  taskType: 'sft' | 'pt' | 'rl' | 'code';
  model: string;
  datasets: string[];
  valDatasets?: string[];
  tuner: 'full' | 'lora' | 'trainable_tokens';
  /** Plugin sources (external_plugins), registered in plugins.json */
  plugins: string[];
  /** Local GPU selection (CUDA_VISIBLE_DEVICES) */
  gpus?: number[];
  /** Cluster GPU count (--parallel_spec) */
  gpuCount?: number;
  /* Ray cluster address (effective when params.mode='ray'): injected through the RAY_ADDRESS env var at spawn (the training CLI has no --ray_address flag). Not stored in params/args: params keys are CLI flag names that end up on the command line, and args is the command line assembled at creation; the address goes through the env channel. */
  rayAddress?: string;
  /** Training knobs from the form (key = CLI flag name, value is a scalar) */
  params: Record<string, string | number | boolean>;
  /* Server-side run id in remote mode (parsed from driver log echoes: the training id of add_adapter or the first segment of the save twinkle:// URI). Checkpoint listing/prune/stop server API calls rely on it to map a TrainBench task to a server training_run. */
  remoteRunId?: string;
  /* Metrics of interest (preselected by task type on the creation page, editable): the detail/compare pages use it to decide which curves to plot. Not stored in params, since params keys are CLI flag names that end up on the spawn command line. */
  watchMetrics?: string[];
  /** Extra args typed by the user in the will-run command field, tokenized and appended verbatim */
  extraArgs?: string;
  outputDir: string;
  /** Full spawn args assembled at creation time: spawn and createCommand share the same source */
  args: string[];
  /** Resume lineage: which task's checkpoint to resume from (passed in by one-click resume / research iteration) */
  parentTaskId?: string;
  status: 'running' | 'done' | 'failed' | 'stopped';
  startedAt: string;
  /* Last activity time (refreshed by log pushes/new metrics on disk/adoption/rename; same format as startedAt): the task list is sorted by it descending. Default means no activity yet (normally set by pushTrainLog at creation); sorting falls back to startedAt. */
  updatedAt?: string;
  /** Ring log (keeps the last 500 lines) */
  log: string[];
  /** Credential fingerprint that owns the task (exhibition mode filters the list by it) */
  owner?: string;
  /** Progress (tqdm frames) and metrics (loss lines) parsed from the training log */
  step?: number;
  totalSteps?: number;
  /** Wall-clock progress from v5's step-line suffix ('elapsed=0:53:41  eta=0:10:00') */
  elapsed?: string;
  eta?: string;
  /** Rollout aggregates v5 prints once per iteration, waiting for the step line they belong to */
  pendingIteration?: Record<string, number>;
  metrics: TrainMetric[];
  proc?: ChildProcess;
}

/** Wall-clock stamp in the machine's local timezone (CST on this host), 'YYYY-MM-DD HH:mm:ss'. Deliberately matches the run-directory names (v0-...), log lines and file mtimes so every surface shares one clock; the previous toISOString() form stored UTC and the UI showed a time 8h off from local. Naive local strings still sort chronologically as strings. */
function localStamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

/** Activity timestamp (same format as startedAt; naive local strings sort chronologically as strings) */
function touchStamp(): string {
  return localStamp();
}

const trainTasks = new Map<string, TrainTask>();

/* Structured metrics source (<output_dir>/metrics.jsonl, appended by the training-side StepState at each logging step): TrainBench reads it first and falls back to log parsing, so curves still work for old tasks or an unupgraded training side. An mtime cache avoids re-reading the whole file on every poll; adopted tasks also restore their curves from it after a restart. */
const metricsFileMtime = new Map<string, number>();

/* Location of metrics.jsonl: the training-side StepState writes it under the version directory <output_dir>/v0-<ts>/ (outputDir itself is only the parent); the early flat form <output_dir>/metrics.jsonl is still supported. With several version directories (resume opens a new one), the one with the newest mtime wins. */
function locateMetricsFile(outputDir: string): string | null {
  let best: { file: string; mtimeMs: number } | null = null;
  const consider = (file: string): void => {
    try {
      const st = statSync(file);
      if (!best || st.mtimeMs > best.mtimeMs) best = { file, mtimeMs: st.mtimeMs };
    } catch {
      /* Candidate path missing: try the next */
    }
  };
  consider(join(outputDir, 'metrics.jsonl'));
  try {
    for (const d of readdirSync(outputDir)) {
      consider(join(outputDir, d, 'metrics.jsonl'));
    }
  } catch {
    /* outputDir unreadable or missing: the flat candidates were already tried */
  }
  return best ? best.file : null;
}

function syncTrainMetricsFile(task: TrainTask): void {
  const file = locateMetricsFile(task.outputDir);
  if (!file) return;
  try {
    const st = statSync(file);
    if (metricsFileMtime.get(task.id) === st.mtimeMs) return;
    metricsFileMtime.set(task.id, st.mtimeMs);
    /* New metrics on disk also count as task activity (remote mode has no stdout pushes; this is the only stamp) */
    task.updatedAt = touchStamp();
    const metrics: TrainMetric[] = [];
    for (const line of readFileSync(file, 'utf-8').split('\n')) {
      if (!line.trim()) continue;
      try {
        const r = JSON.parse(line) as Record<string, unknown>;
        const step = Number(r.step);
        const loss = Number(r.loss);
        if (!Number.isInteger(step) || !Number.isFinite(loss)) continue;
        /* lr comes in two forms: 'learning rate' from the CLI side (including multi-param-group variants) and lr from the runtime side */
        let lr: number | undefined;
        for (const [k, v] of Object.entries(r)) {
          if (k === 'lr' || k.startsWith('learning rate')) {
            const n = Number(v);
            if (Number.isFinite(n)) {
              lr = n;
              break;
            }
          }
        }
        const gradNorm = Number(r.grad_norm);
        const totalSteps = Number(r.total_steps);
        /* All other numeric keys go into extra (reward, rewards/margins, etc.), same rule as log parsing */
        const extra: Record<string, number> = {};
        for (const [k, v] of Object.entries(r)) {
          if (k === 'step' || k === 'loss' || k === 'grad_norm' || k === 'lr' || k === 'epoch' || k === 'total_steps' || k.startsWith('learning rate')) continue;
          const n = Number(v);
          if (Number.isFinite(n)) extra[k] = n;
        }
        metrics.push({
          step,
          loss,
          ...(Number.isFinite(gradNorm) ? { gradNorm } : {}),
          ...(lr !== undefined ? { lr } : {}),
          ...(Object.keys(extra).length ? { extra } : {}),
        });
        if (Number.isFinite(totalSteps) && totalSteps > 0) task.totalSteps = totalSteps;
      } catch {
        /* Skip bad lines without affecting the rest */
      }
    }
    if (metrics.length) {
      task.metrics = decimateMetrics(metrics, METRICS_KEEP);
      task.step = metrics[metrics.length - 1].step;
    }
  } catch {
    /* No file: keep the log-parsed values */
  }
}

/* In remote mode the server-side run id is parsed from driver log echoes: '[remote] server training created: id=xxx' from add_adapter and 'remote checkpoint saved: twinkle://<run>/...' from each save (the first URI segment is the run id). pushTrainLog captures them line by line; adoption/history recovery reuse the same parsing over persisted log lines. */
function remoteRunIdFromLine(line: string): string | undefined {
  return (line.match(/server training created: id=(\S+)/) ?? line.match(/twinkle:\/\/([^/\s]+)/))?.[1];
}

/* Credentials stay in process memory only: mask server_api_key in everything persisted or served; in-memory task.params/args keep the real value for spawn/resume/stop.
   Creation forms re-inject the credential from the login session, so masked reads never feed back into a submission. */
function maskTrainArgs(args: string[]): string[] {
  const out = [...args];
  for (let i = 0; i < out.length - 1; i++) if (out[i] === '--server_api_key') out[i + 1] = '***';
  return out;
}
function maskTrainParams(params: Record<string, string | number | boolean>): Record<string, string | number | boolean> {
  /* An empty value means no key was given: shown as-is, only a real value is masked */
  return params.server_api_key ? { ...params, server_api_key: '***' } : params;
}

/* Params allowed into a persisted research snapshot. In exhibition mode server_api_key is the visitor's token, which exists only in the browser: a snapshot carrying it writes the token to the shared machine's disk, and the next start_train reusing that snapshot would send the stale value instead of the current token. Normal mode keeps it (machine-side credential, reused across iterations). */
function snapshotTrainParams<T extends Record<string, unknown>>(params: T): T {
  if (launchMode() !== 'expo') return params;
  const { server_api_key: _key, ...rest } = params;
  return rest as T;
}

function pushTrainLog(task: TrainTask, line: string): void {
  /* Log activity is task activity: the 'recently updated' sort order relies on it (terminal state transitions are stamped here too) */
  task.updatedAt = touchStamp();
  /* Persisted log: read_train_log can still read it after restart adoption (same convention as script tasks) */
  pushTaskLog(task, line, (l) => appendFileSync(join(dirname(task.outputDir), 'output.log'), `${l}\n`));
  if (task.params.mode === 'remote' && !task.remoteRunId) {
    const rid = remoteRunIdFromLine(line);
    if (rid) task.remoteRunId = rid;
  }
  /* The authoritative progress lines are swift.dev's own logger lines, e.g. [INFO:swift.dev] step 3  loss=2.2546  lr=5.000000e-05  grad_norm=11.3125  reward=0.0312 (the step 3/100 form with a total is also supported; algorithm-specific metrics such as DPO's rewards/margins=0.8541 or rewards/accuracies=85.0% may appear). tqdm frames must not be parsed: the log mixes in loading bars like 'Loading weights: 100%|...| 290/290' that would be mistaken for training progress. Parsing has two layers: step/loss/grad_norm/lr go to fixed fields (compatible with the historical frontend contract), and every other key=value goes to extra, so new training-side metrics plot automatically without the frontend maintaining an algorithm list.
     v5 appends a position suffix to every step line: '  [250/250]  elapsed=0:53:41  s/it=12.88  eta=0:10:00'. The total lives only there (metrics.jsonl carries no total_steps), so an unparsed suffix is what left the progress bar at '250 / 0'. The suffix keys are not metrics and must stay out of extra.
     v5 also prints rollout aggregates once per iteration instead of on every step line ('iteration 3  adv=...  reward=...'): they belong to the steps that follow, so they are held until the next step line. */
  const m = line.match(/step (\d+)(?:\/(\d+))?/);
  const position = line.match(/\[(\d+)\/(\d+)\]/);
  const kv = /([A-Za-z_][\w/.\-]*)=([\d.]+(?:[eE][+-]?\d+)?)%?/g;
  if (line.includes('swift.dev') && !m && /^iteration \d+/.test(line.replace(/^\[[^\]]*\]\s*/, ''))) {
    /* Iteration-level aggregates: no step of their own, so they wait for the step line they describe */
    const held: Record<string, number> = {};
    for (const pair of line.matchAll(kv)) {
      const value = Number(pair[2]);
      if (Number.isFinite(value)) held[pair[1]] = value;
    }
    task.pendingIteration = held;
    return;
  }
  if (m && line.includes('swift.dev')) {
    task.step = Number(m[1]);
    const total = position ? Number(position[2]) : m[2] ? Number(m[2]) : 0;
    if (total > 0) task.totalSteps = total;
    /* When max_steps is set explicitly the total is that value (in epoch mode the log has no total, so the progress bar shows no percentage) */
    if (!task.totalSteps && typeof task.params.max_steps === 'number' && task.params.max_steps > 0) {
      task.totalSteps = task.params.max_steps;
    }
    const elapsed = line.match(/\belapsed=([\d:]+)/)?.[1];
    const eta = line.match(/\beta=([\d:]+)/)?.[1];
    if (elapsed) task.elapsed = elapsed;
    if (eta) task.eta = eta;
    /* Any key=value in the line: keys may contain slashes/underscores/alphanumerics; values may be scientific notation or percentages (85.0%). */
    const extra: Record<string, number> = { ...(task.pendingIteration ?? {}) };
    task.pendingIteration = undefined;
    let loss: number | undefined;
    let gradNorm: number | undefined;
    let lr: number | undefined;
    for (const pair of line.matchAll(kv)) {
      const key = pair[1];
      const value = Number(pair[2]);
      if (!Number.isFinite(value)) continue; /* NaN/Infinity are not plotted */
      if (key === 'loss') loss = value;
      else if (key === 'grad_norm') gradNorm = value;
      else if (key === 'lr') lr = value;
      else if (key !== 'elapsed' && key !== 's/it' && key !== 'eta') extra[key] = value;
    }
    if (loss !== undefined) {
      task.metrics.push({
        step: Number(m[1]),
        loss,
        ...(gradNorm !== undefined ? { gradNorm } : {}),
        ...(lr !== undefined ? { lr } : {}),
        ...(Object.keys(extra).length ? { extra } : {}),
      });
      if (task.metrics.length > METRICS_KEEP) task.metrics = decimateMetrics(task.metrics, METRICS_KEEP / 2);
    }
  }
}

function publicTrainTask(t: TrainTask) {
  const p = publicOf(t);
  return {
    ...p,
    metrics: decimateMetrics(p.metrics ?? [], METRICS_WIRE),
    params: maskTrainParams(p.params),
    args: maskTrainArgs(p.args),
  };
}

/* Checkpoint lineage (~/.trainbench/train/<id>/lineage.json, written only by TrainBench): records the origin at creation (base/datasets/knobs/parent task) and appends the produced checkpoint list at terminal state. The agent reads it through list_checkpoints, so a checkpoint's origin and resumability do not have to be guessed by browsing directories. */
function trainLineageFile(outputDir: string): string {
  return join(dirname(outputDir), 'lineage.json');
}

/* Dataset fingerprint: hub ids record only the name; local files (absolute/relative paths) add byte size and mtime. A weak but cheap fingerprint (full hashes are too expensive for large datasets) that is enough to tell whether the data was modified afterwards. */
function datasetEntry(name: string): { name: string; bytes?: number; mtimeMs?: number } {
  const entry: { name: string; bytes?: number; mtimeMs?: number } = { name };
  try {
    const p = name.startsWith('/') ? name : join(taskCwd(), name);
    const st = statSync(p);
    if (st.isFile()) {
      entry.bytes = st.size;
      entry.mtimeMs = st.mtimeMs;
    }
  } catch {
    /* Hub id or nonexistent path: record the name only */
  }
  return entry;
}

function writeTrainLineage(task: TrainTask): void {
  const remote = task.params.mode === 'remote';
  /* Records the endpoint actually used (task-level param or global preference); resume and monitoring locate the server by it */
  const remoteEndpoint = remote ? taskRemoteEndpoint(task) : null;
  const checkpoints = listTrainCheckpoints(task.outputDir).map((c) => ({
    name: c.name,
    path: join(task.outputDir, c.name),
    mtimeMs: c.mtimeMs,
    ...(remote ? { remote: true } : {}),
  }));
  const versions = probeStackVersions();
  const lineage = {
    taskId: task.id,
    taskType: task.taskType,
    model: task.model,
    datasets: task.datasets.map(datasetEntry),
    ...(task.valDatasets?.length ? { valDatasets: task.valDatasets.map(datasetEntry) } : {}),
    tuner: task.tuner,
    params: maskTrainParams(task.params),
    status: task.status,
    startedAt: task.startedAt,
    ...(task.parentTaskId ? { parentTaskId: task.parentTaskId } : {}),
    ...(versions.swift ? { swiftVersion: versions.swift } : {}),
    ...(versions.twinkle ? { twinkleVersion: versions.twinkle } : {}),
    ...(remote
      ? {
          remote: {
            serverBaseUrl: remoteEndpoint?.baseUrl ?? '',
            /* Server-side run id (parsed from driver log echoes): used for checkpoint listing and resume */
            ...(task.remoteRunId ? { runId: task.remoteRunId } : {}),
          },
        }
      : {}),
    checkpoints,
    updatedAt: localStamp(),
  };
  try {
    const dir = dirname(trainLineageFile(task.outputDir));
    if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
    const tmp = `${trainLineageFile(task.outputDir)}.tmp`;
    writeFileSync(tmp, JSON.stringify(lineage, null, 2));
    renameSync(tmp, trainLineageFile(task.outputDir));
  } catch {
    /* Lineage write failure does not affect the task itself */
  }
  /* Terminal state also goes into the history index (without log/metrics: restored from output.log/metrics.jsonl after restart) */
  if (task.status !== 'running') {
    const { log: _log, metrics: _metrics, proc: _proc, ...snapshot } = task;
    recordHistory('train', { ...snapshot, params: maskTrainParams(task.params), args: maskTrainArgs(task.args) } as Record<string, unknown>);
  }
}

/* Flags owned by the training executor: buildTrainArgs assembles these keys itself (--model/--dataset/--tuner/--output_dir, etc.). If a research snapshot's params carry the same keys, argv gets duplicates and the parser rejects them with a conflicting ValueError. trainConfig.params holds knobs only; owned keys are always stripped at PATCH and at snapshot finalization. */
const TRAIN_OWNED_KEYS = new Set([
  /* Must be changed in sync with the set of the same name in src/agent/researchTools.ts (frontend and backend cannot share imports); covers the train/export executors */
  'model', 'dataset', 'val_dataset', 'tuner', 'external_plugins', 'nproc_per_node', 'output_dir',
]);

/* ------------------------------------------------------------------ */
/* remote (twinkle-server) endpoint resolution and server API forwarding */
/* ------------------------------------------------------------------ */

/** Deployment default twinkle-server endpoint: TRAINBENCH_SERVER_BASE_URL at server startup, '' when unset; sits between the user's serverBaseUrl setting and the hub default.
 * GET /api/mode relays it to the frontend as the settings field's initial value. */
function serverBaseEnv(): string {
  return String(process.env.TRAINBENCH_SERVER_BASE_URL ?? '').trim().replace(/\/+$/, '');
}

/** Global endpoint preference: lives with pythonPath in ~/.trainbench/trainbench-settings.json, read at spawn time. An empty
 * serverBaseUrl falls through to the deployment default; the hub default is applied one level up (effectiveRemoteEndpoint). */
function remoteEndpointPref(): { baseUrl: string; apiKey: string } {
  const saved = loadTrainbenchSettings();
  /* The MS PAT doubles as the twinkle-server credential: an explicit server key wins,
     otherwise the MS token (settings file or MS_TOKEN env) permeates into remote training.
     The display mask is never a credential. */
  const serverKey = String(saved.serverApiKey ?? '').trim();
  const apiKey = (serverKey && serverKey !== MASK ? serverKey : '') || String(saved.msToken ?? '').trim();
  return { baseUrl: String(saved.serverBaseUrl ?? '').trim() || serverBaseEnv(), apiKey };
}

/* Default twinkle-server endpoint: follows the hub (ms = China site, hf = international site), read through the same priority chain as hubMode so switching hub changes the endpoint without restart. A value explicitly set in settings takes priority; this is only the fallback. */
const TWINKLE_BASES = { ms: 'https://www.modelscope.cn/twinkle', hf: 'https://modelscope.ai/twinkle' } as const;
function twinkleDefaultBase(): string {
  return TWINKLE_BASES[hubMode() === 'hf' ? 'hf' : 'ms'];
}

/** Whether an OpenAI base URL is a twinkle-server gateway: the hub default base or the configured remote server, each with or without the /api/v1 prefix. Those endpoints take the remote-training credential (server key or MS token) and the adapter_uri LoRA field. */
function isTwinkleEndpoint(baseUrl: string): boolean {
  const base = baseUrl.replace(/\/+$/, '');
  const roots = [...Object.values(TWINKLE_BASES), remoteEndpointPref().baseUrl.replace(/\/+$/, '')].filter(Boolean);
  return roots.some((root) => base === root || base.startsWith(`${root}/api/v1`));
}

/** OpenAI-compatible base of a twinkle-server gateway: --eval_url is handed to an OpenAI client verbatim, and the gateway serves chat/completions under its /api/v1 route prefix (the swift remote-training client appends that prefix itself). The bare gateway root therefore gets the prefix here; an address that already carries /v1 or /api/v1 is used as is. */
function twinkleOpenAiBase(baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, '');
  return /\/(api\/)?v1$/.test(base) ? base : `${base}/api/v1`;
}

/** Effective remote endpoint of a task: task-level server_* params override the global preference, which overrides the hub default; null when not remote */
function effectiveRemoteEndpoint(
  task: { params: Record<string, string | number | boolean> },
): { baseUrl: string; apiKey: string } | null {
  if (task.params.mode !== 'remote') return null;
  const pref = remoteEndpointPref();
  /* Trailing slash is stripped at the source: argv injection (twinkle_client does not strip it and would produce //api/v1), lineage and fetch all share this value */
  /* Visitors never choose the endpoint: expo keeps the machine's configured gateway, so a task-level
   * base URL cannot aim the machine credential (or a visitor token) at an arbitrary host. */
  const ownBase = launchMode() === 'expo' ? '' : String(task.params.server_base_url ?? '').trim();
  const configuredBase = pref.baseUrl || twinkleDefaultBase();
  const baseUrl = (ownBase || configuredBase).replace(/\/+$/, '');
  /* '***' is the persisted/display mask, never a credential: treat it as absent so a masked
     value copied back into a new task falls through to the preference injection chain. A
     preference key is bound to the configured endpoint; never forward it to a different host. */
  const rawKey = String(task.params.server_api_key ?? '').trim();
  const taskKey = rawKey === MASK ? '' : rawKey;
  const configuredEndpoint = twinkleApiBase(baseUrl) === twinkleApiBase(configuredBase);
  const apiKey = taskKey || (configuredEndpoint ? pref.apiKey : '');
  return baseUrl ? { baseUrl, apiKey } : null;
}

function remoteTrainingEndpoint(task: { params: Record<string, string | number | boolean> }) {
  const endpoint = effectiveRemoteEndpoint(task);
  if (!endpoint) return null;
  const saved = loadTrainbenchSettings();
  const machineKey = machineServerKeyFor(endpoint.baseUrl);
  const msToken = String(saved.msToken ?? '').trim();
  /* Expo tasks carry the visitor token, and normal-mode forms auto-inject the MS token.
     Neither authenticates to a machine-configured private gateway. Only for that exact
     endpoint, substitute the dedicated server key; an explicit task key still wins in
     normal mode. Visitor-scoped listings never call this resolver. */
  if (machineKey && (launchMode() === 'expo' || !endpoint.apiKey || endpoint.apiKey === msToken)) {
    return { ...endpoint, apiKey: machineKey };
  }
  return endpoint;
}

/** Value following `flag` in a spawn argv ('' when absent). */
function argValue(args: string[], flag: string): string {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : '';
}

/** Endpoint and credential the task was actually launched with (spawn argv snapshot). Stop/checkpoint
 * calls authorize by the token that created the run, so a settings change between start and release
 * must not swap them (else the server answers unknown handle / 401 / 403). twinkle_client falls back
 * to TWINKLE_SERVER_TOKEN / 'EMPTY_TOKEN' when no --server_api_key flag was passed, so the snapshot
 * mirrors that fallback; tasks restored from masked history re-resolve the credential live. */
function taskRemoteEndpoint(task: {
  params: Record<string, string | number | boolean>;
  args?: string[];
}): { baseUrl: string; apiKey: string } | null {
  const args = task.args ?? [];
  const baseUrl = argValue(args, '--server_base_url').replace(/\/+$/, '');
  if (!baseUrl) return remoteTrainingEndpoint(task);
  const rawKey = argValue(args, '--server_api_key');
  if (rawKey && rawKey !== MASK) return { baseUrl, apiKey: rawKey };
  if (rawKey === MASK) {
    const resolved = remoteTrainingEndpoint(task);
    if (resolved?.apiKey) return { baseUrl, apiKey: resolved.apiKey };
  }
  return { baseUrl, apiKey: String(process.env.TWINKLE_SERVER_TOKEN ?? '').trim() || 'EMPTY_TOKEN' };
}

/** Spawn argv for the remote endpoint: the endpoint is always resolvable (hub default as fallback); apiKey is not injected when empty (server auth disabled) */
function remoteEndpointArgs(task: { params: Record<string, string | number | boolean> }): string[] {
  const endpoint = remoteTrainingEndpoint(task);
  if (!endpoint) return [];
  return ['--server_base_url', endpoint.baseUrl, ...(endpoint.apiKey ? ['--server_api_key', endpoint.apiKey] : [])];
}

/* Remote endpoint reachability probe: one TCP connect (3s timeout) at task creation; an unreachable endpoint is rejected outright because the CLI would otherwise hang in endless retries. Only the connection layer is checked (any HTTP response counts as alive), with the same direct-connect semantics as twinkleServerFetch; resume and research iteration go through the same POST entry and are covered too. */
async function assertRemoteEndpointReachable(baseUrl: string): Promise<void> {
  let host: string;
  let port: number;
  try {
    const url = new URL(baseUrl);
    host = url.hostname;
    port = url.port ? Number(url.port) : (url.protocol === 'https:' ? 443 : 80);
  } catch {
    throw new Error(`地址无法解析为 URL：${baseUrl}`);
  }
  await new Promise<void>((resolve, reject) => {
    const socket = connect({ host, port });
    const bail = (why: string) => {
      socket.destroy();
      reject(new Error(`${host}:${port} ${why}`));
    };
    socket.setTimeout(3_000, () => bail('连接超时'));
    socket.once('error', (err) => bail(`连接失败（${err.message}）`));
    socket.once('connect', () => {
      socket.destroy();
      resolve();
    });
  });
}

/* twinkle-server gateway root normalization, same rule as twinkle_client (append /api/v1 unless base already ends with it): the preference may hold either the gateway root or the prefixed form. The trailing slash is stripped first, so '.../api/v1/' is not misjudged and given a second segment. The gateway's /twinkle/* observation API and the /model/{id}/twinkle/* training API both live under this prefix. */
function twinkleApiBase(baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, '');
  return base.endsWith('/api/v1') ? base : `${base}/api/v1`;
}

/** The dedicated machine credential for this exact configured gateway, never for a caller-chosen host. */
function machineServerKeyFor(baseUrl: string): string {
  const saved = loadTrainbenchSettings();
  const key = String(saved.serverApiKey ?? '').trim();
  const machineBase = String(saved.serverBaseUrl ?? '').trim() || serverBaseEnv() || twinkleDefaultBase();
  return key && key !== MASK && twinkleApiBase(baseUrl) === twinkleApiBase(machineBase) ? key : '';
}

/* Read-only twinkle-server listings, cached 1h per (listing, endpoint, token hash); failures never cached, concurrent same-key requests share one in-flight call.
   The LoRA listing is dropped whenever a remote training run ends, so a finished run is listed right away. */
const REMOTE_CALL_TTL_MS = 60 * 60 * 1000;
const remoteCallCache = new Map<string, { value: unknown; expires: number }>();
const remoteCallInflight = new Map<string, Promise<unknown>>();

async function cachedRemoteCall<T>(key: string, load: () => Promise<T>): Promise<T> {
  const hit = remoteCallCache.get(key);
  if (hit && hit.expires > Date.now()) return hit.value as T;
  const pending = remoteCallInflight.get(key);
  if (pending) return pending as Promise<T>;
  const task = load();
  remoteCallInflight.set(key, task);
  try {
    const value = await task;
    /* Prune expired entries on each write so the map stays bounded across many visitors */
    for (const [k, v] of remoteCallCache) if (v.expires <= Date.now()) remoteCallCache.delete(k);
    remoteCallCache.set(key, { value, expires: Date.now() + REMOTE_CALL_TTL_MS });
    return value;
  } finally {
    remoteCallInflight.delete(key);
  }
}
const remoteCallKey = (baseUrl: string, apiKey: string, listing: string) =>
  `${listing}\n${baseUrl}\n${createHash('sha256').update(apiKey).digest('hex')}`;

/** Models the remote twinkle-server can train (get_server_capabilities -> supported_models[].model_name) */
function fetchRemoteModels(baseUrl: string, apiKey: string): Promise<string[]> {
  return cachedRemoteCall(remoteCallKey(baseUrl, apiKey, 'models'), async () => {
    const data = await twinkleServerFetch({ baseUrl, apiKey }, '/twinkle/get_server_capabilities');
    const items = Array.isArray(data.supported_models) ? (data.supported_models as Array<Record<string, unknown>>) : [];
    return items.map((m) => String(m.model_name ?? '').trim()).filter(Boolean);
  });
}

/** One LoRA training run of this visitor on the remote server */
interface RemoteLora {
  runId: string;
  baseModel: string;
  /* Set once a checkpoint was pushed to ModelScope (swift recipe push or upload_to_hub) */
  hubModelId?: string;
  hubRevision?: string;
  checkpoints: Array<{ id: string; uri: string }>;
}

/** LoRA checkpoints of the visitor's remote runs: each run's checkpoints as twinkle:// uris, plus the hub id once pushed. The server lists runs per token, so a visitor only sees their own. */
function fetchRemoteLoras(baseUrl: string, apiKey: string): Promise<RemoteLora[]> {
  return cachedRemoteCall(remoteCallKey(baseUrl, apiKey, 'loras'), async () => {
    const endpoint = { baseUrl, apiKey };
    const data = await twinkleServerFetch(endpoint, '/twinkle/training_runs?limit=100');
    const runs = (Array.isArray(data.training_runs) ? data.training_runs : []) as Array<Record<string, unknown>>;
    const lists = await Promise.all(runs.map((r) => serverTrainingCheckpoints(endpoint, String(r.training_run_id ?? '')).catch(() => [])));
    return runs.flatMap((r, i) => {
      const metadata = (r.user_metadata ?? {}) as Record<string, unknown>;
      const hubModelId = String(metadata.hub_model_id ?? '').trim();
      return [{
        runId: String(r.training_run_id ?? ''),
        baseModel: String(r.base_model ?? ''),
        ...(hubModelId ? { hubModelId } : {}),
        ...(metadata.hub_revision ? { hubRevision: String(metadata.hub_revision) } : {}),
        checkpoints: lists[i].map((c) => ({ id: c.name, uri: c.path })),
      }];
    /* A run with no checkpoint left on the server but with a pushed hub id still lists (the chat page offers the hub id) */
    }).filter((run) => run.checkpoints.length > 0 || !!run.hubModelId);
  });
}

/** A remote run that just ended saved a checkpoint the LoRA listing does not hold yet: drop every visitor's copy (one cheap re-list per finished run beats a 1h blind spot). */
function invalidateRemoteLoras(): void {
  for (const key of remoteCallCache.keys()) if (key.startsWith('loras\n')) remoteCallCache.delete(key);
}

/** Server API call with endpoint auth; non-2xx responses put the status code and body into the thrown error (visible in logs) */
async function twinkleServerFetch(
  endpoint: { baseUrl: string; apiKey: string },
  path: string,
  init: RequestInit = {},
): Promise<Record<string, unknown>> {
  const res = await fetch(`${twinkleApiBase(endpoint.baseUrl)}${path}`, {
    ...init,
    headers: {
      /* Complete twinkle protocol headers: the server middleware requires x-request-id and reads the
         token from Twinkle-Authorization first (same pair twinkle_client sends). */
      'x-request-id': randomUUID(),
      ...(endpoint.apiKey
        ? {
            Authorization: `Bearer ${endpoint.apiKey}`,
            'Twinkle-Authorization': `Bearer ${endpoint.apiKey}`,
          }
        : {}),
      ...(init.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...(init.headers as Record<string, string> | undefined),
    },
    signal: AbortSignal.timeout(15_000),
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => '');
    throw new Error(`twinkle-server ${res.status} ${path}: ${detail.slice(0, 300)}`);
  }
  return (await res.json().catch(() => ({}))) as Record<string, unknown>;
}

/** Server-side checkpoint list (newest first), mapped to the TrainBench list shape {name, path, mtimeMs} */
async function serverTrainingCheckpoints(
  endpoint: { baseUrl: string; apiKey: string },
  runId: string,
): Promise<Array<{ name: string; path: string; mtimeMs: number }>> {
  const data = await twinkleServerFetch(
    endpoint, `/twinkle/training_runs/${encodeURIComponent(runId)}/checkpoints`);
  const items = Array.isArray(data.checkpoints) ? (data.checkpoints as Array<Record<string, unknown>>) : [];
  return items
    .map((c) => ({
      name: String(c.checkpoint_id ?? ''),
      path: String(c.twinkle_path ?? `twinkle://${runId}/${c.checkpoint_id ?? ''}`),
      mtimeMs: Date.parse(String(c.time ?? '')) || 0,
    }))
    .filter((c) => c.name)
    .sort((a, b) => b.mtimeMs - a.mtimeMs);
}

/** Model path segment as the twinkle client addresses it: any hub scheme (ms://, hf://) is stripped
 * and '/' stays a literal path separator (encoding it to %2F is rejected by gateways with 403/404). */
function remoteModelPath(model: string): string {
  const bare = model.includes('://') ? model.slice(model.indexOf('://') + 3) : model;
  return bare.split('/').filter(Boolean).map(encodeURIComponent).join('/');
}

/** Explicit stop of a server-side training (token auth + training id; does not need the driver's session) */
async function serverStopTraining(
  endpoint: { baseUrl: string; apiKey: string },
  model: string,
  runId: string,
): Promise<void> {
  const res = await twinkleServerFetch(
    endpoint, `/model/${remoteModelPath(model)}/twinkle/stop_training`, {
      method: 'POST',
      body: JSON.stringify({ training_id: runId, adapter_name: 'default' }),
    });
  /* stop_training answers a task envelope: a failed/cancelled release must not be reported as success */
  if (res.status === 'failed' || res.status === 'cancelled') {
    const error = (res.error ?? {}) as { error?: string; message?: string };
    throw new Error(`stop_training ${String(res.status)}: ${error.error ?? error.message ?? 'release failed'}`);
  }
}

/** Assembles task fields into full spawn args; trainArgs is the only source of args (called once at creation) */
function buildTrainArgs(task: Omit<TrainTask, 'args' | 'status' | 'startedAt' | 'log' | 'metrics'>): string[] {
  const nproc = task.gpus?.length ?? task.gpuCount ?? 0;
  /* The card count is the trainer's pure data-parallel layout (--parallel_spec dpN). A layout already named in params or extraArgs (the parallel planner writes it there) sizes the trainer itself and wins: passing both is a conflicting --parallel_spec. */
  const layoutNamed = Boolean(task.params.parallel_spec) || /(^|\s)--parallel_spec(\s|=)/.test(task.extraArgs ?? '');
  return [
    '-m', `swift.dev.cli.${task.taskType}`,
    '--model', task.model,
    '--dataset', ...task.datasets,
    ...(task.valDatasets?.length ? ['--val_dataset', ...task.valDatasets] : []),
    '--tuner', task.tuner,
    ...(task.plugins.length ? ['--external_plugins', ...task.plugins] : []),
    ...(nproc > 1 && !layoutNamed ? ['--parallel_spec', `dp${nproc}`] : []),
    /* params keys are CLI flag names; empty strings and explicit false produce no flag (the default is used). A value containing spaces means multiple values of a List[str] flag (e.g. --teacher_model A B; the frontend joins several teachers with spaces into one string) and is split into separate argv tokens for HfArgumentParser's nargs; scalar flag values must not contain spaces. The remote endpoint goes through its dedicated injection slot (task-level params first, global preference as fallback; see remoteEndpointArgs). Run-location fields are only meaningful for their own mode (ray_exp_name serves ray): leftover values of another mode would produce tolerated but misleading flags. Same source as the page's field display conditions. */
    ...remoteEndpointArgs(task),
    ...Object.entries(task.params).flatMap(([k, v]) => {
      if (v === '' || v === false) return [];
      if (k === 'server_base_url' || k === 'server_api_key') return [];
      if (k === 'ray_exp_name' && task.params.mode !== 'ray') return [];
      const parts = String(v).split(/\s+/).filter(Boolean);
      return ['--' + k, ...parts];
    }),
    ...splitExtraArgs(task.extraArgs ?? ''),
    '--output_dir', task.outputDir,
  ];
}

function runTrainTask(task: TrainTask): void {
  task.status = 'running';
  /* The first line carries a RAY_ADDRESS prefix (same style as the CUDA prefix in deploy pushLog) so the target cluster is visible */
  pushTrainLog(task, `${task.rayAddress ? `RAY_ADDRESS=${task.rayAddress} ` : ''}$ ${resolvePython()} ${maskTrainArgs(task.args).join(' ')}`);
  const proc = spawn(resolvePython(), task.args, {
    cwd: taskCwd(),
    env: {
      ...spawnEnv(),
      USE_SWIFT_V5: '1',
      /* ray mode with a cluster address: the training CLI has no --ray_address flag, so it is injected via RAY_ADDRESS */
      ...(task.rayAddress ? { RAY_ADDRESS: task.rayAddress } : {}),
      ...(task.gpus?.length ? { CUDA_VISIBLE_DEVICES: task.gpus.join(',') } : {}),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  task.proc = proc;
  /* tqdm progress frames are separated by \r (several frames in one 'line'): split on \r first, then \n; the log keeps all frames */
  const onChunk = (buf: Buffer) =>
    buf
      .toString('utf-8')
      .split('\n')
      .flatMap((l) => l.split('\r'))
      .filter(Boolean)
      .forEach((l) => pushTrainLog(task, l));
  proc.stdout?.on('data', onChunk);
  proc.stderr?.on('data', onChunk);
  proc.on('error', (e) => pushTrainLog(task, errMsg(`[TrainBench] train spawn 失败: ${e}`, `[TrainBench] train spawn failed: ${e}`)));
  proc.on('exit', (code) => {
    task.proc = undefined;
    /* The exit code is persisted before the status flip (same convention as script tasks): if TrainBench restarts between the two steps, adoption/liveness checks read exit_code for the terminal state without depending on this callback completing. */
    try {
      writeFileSync(join(dirname(task.outputDir), 'exit_code'), `${code ?? -1}\n`);
    } catch {
      /* Persist failure does not affect in-memory finalization */
    }
    /* Every exit path drops the remote LoRA listing: a stopped run may already have saved checkpoints the list does not hold yet (1h cache otherwise) */
    invalidateRemoteLoras();
    /* Exit caused by a stop (SIGTERM) is not a failure */
    if (task.status !== 'running') {
      writeTrainLineage(task);
      return;
    }
    if (code === 0) {
      task.status = 'done';
      pushTrainLog(task, errMsg('[TrainBench] 训练完成', '[TrainBench] Training completed'));
    } else {
      task.status = 'failed';
      pushTrainLog(task, errMsg(`[TrainBench] 训练失败 (exit ${code ?? -1})`, `[TrainBench] Training failed (exit ${code ?? -1})`));
    }
    /* On terminal state, appends the produced checkpoint list to the lineage (used for resume) */
    writeTrainLineage(task);
  });
}

/* Script task executor: runs python scripts in the workspace as background tasks. Preprocessing and data analysis are long jobs that exceed the shell tool's 30s synchronous timeout. Same shape as training tasks (ring log, SIGTERM stop, exit code decides the terminal state): the agent launches with run_script and polls output with read_script_log. Script paths are confined to the workspace: external data roots and the swift source root are read-only, and nothing is executed from there. */
interface ScriptTask {
  id: string;
  /** User display name (rename); when unset the list shows the script path */
  name?: string;
  /** Script path inside the workspace (relative to the root) */
  script: string;
  /** Command-line arguments (passed to spawn one by one, not joined through a shell, so there is no injection surface) */
  args: string[];
  status: 'running' | 'done' | 'failed' | 'stopped';
  startedAt: string;
  /** Last activity time (refreshed by logs/status changes/renames; same format as startedAt); the list is sorted by it descending, falling back to startedAt */
  updatedAt?: string;
  /** Ring log (keeps the last 500 lines) */
  log: string[];
  proc?: ChildProcess;
  /** Conversation that launched the task (for script wake-up ownership); tasks started directly from the page have none */
  conv?: string;
  /** Model column that launched the task (wake-up is pinned back to the same column) */
  modelId?: string;
  /** Research session that launched the task (run_script inside a session is matched through conv; the list display name is looked up live) */
  researchId?: string;
  /** Save flag ticked by the user in the research detail script panel: the script list shows only ticked tasks */
  saved?: boolean;
  /** Purpose stated by the AI when launching the script (run_script's purpose): primary summary text, kept as a reference */
  purpose?: string;
  /** Adopted tasks have no subprocess handle, only the recorded pid */
  pid?: number;
}

const scriptTasks = new Map<string, ScriptTask>();

/* On-disk layout of script tasks (~/.trainbench/scripts/<id>/): meta.json (written only by TrainBench) + output.log (appended line by line) + exit_code (written by the exit callback). Follows the train/deploy task directory convention so TrainBench can adopt tasks after a restart: live scripts are rebuilt into the list, and scripts that finished during the restart have their wake-up re-pushed to the originating conversation (wakeDelivered prevents duplicates). */
function scriptTaskDir(id: string): string {
  return join(swiftHome(), 'scripts', id);
}

/** Whether the wake-up has already been pushed (persisted in meta.wakeDelivered; the in-memory copy is for runtime updates) */
const scriptWakeDelivered = new Map<string, boolean>();

function writeScriptMeta(task: ScriptTask): void {
  const dir = scriptTaskDir(task.id);
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  const meta = {
    id: task.id,
    ...(task.name ? { name: task.name } : {}),
    script: task.script,
    args: task.args,
    status: task.status,
    startedAt: task.startedAt,
    ...(task.conv ? { conv: task.conv } : {}),
    ...(task.modelId ? { modelId: task.modelId } : {}),
    ...(task.researchId ? { researchId: task.researchId } : {}),
    ...(task.saved !== undefined ? { saved: task.saved } : {}),
    ...(task.purpose ? { purpose: task.purpose } : {}),
    ...(task.pid ? { pid: task.pid } : {}),
    wakeDelivered: scriptWakeDelivered.get(task.id) ?? false,
  };
  const tmp = join(dir, 'meta.json.tmp');
  writeFileSync(tmp, JSON.stringify(meta, null, 2));
  renameSync(tmp, join(dir, 'meta.json'));
}

/* ===== Long-running reliability shared mechanisms: single-instance lock / GPU slot guard / disk watermark / task history ===== */

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/* Single-instance lock (trainbench.lock stores pid + startup stamp): wakeup.json / research.json / history.json are single-writer files that two TrainBench instances would overwrite. Fails loudly when the holder is alive; the same pid means a vite in-process restart (configureServer rerun) and is allowed. */
function acquireTrainbenchLock(server: { httpServer?: { on: (ev: string, fn: () => void) => void } }): void {
  const lock = join(swiftHome(), 'trainbench.lock');
  /* The startup stamp distinguishes launch cycles: on hot restart the old httpServer's close callback fires after the new lock is written, so comparing pid alone would delete the new cycle's lock (losing mutual exclusion until the next cold start) */
  const bootToken = `${process.pid}-${Date.now()}`;
  try {
    const prev = Number(readFileSync(lock, 'utf-8').trim().split('-')[0]);
    if (Number.isInteger(prev) && prev !== process.pid && pidAlive(prev)) {
      throw new Error(
        `另一个 TrainBench 实例（pid ${prev}）正在运行。单写者文件（wakeup/research/history）不允许双实例——先停掉它，或换 TRAINBENCH_HOME。`,
      );
    }
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e;
  }
  mkdirSync(swiftHome(), { recursive: true });
  writeFileSync(lock, bootToken);
  server.httpServer?.on('close', () => {
    try {
      if (readFileSync(lock, 'utf-8').trim() === bootToken) rmSync(lock);
    } catch {
      /* Lock file already taken over by a newer holder: leave it */
    }
  });
}

/* Orchestration page resident session: one resident python -m swift.dev.webui.session subprocess per workflow key (stdin JSONL commands / stdout [workflow] {json} events). Model, datasets, sampler and iterator all stay in the session process; further clicks only send a run command, with no respawn or resource rebuild. DELETE only stops the current graph call (session and resident resources are kept); POST release terminates the source and closes resources. Browser disconnect does not release. */
interface WorkflowSession {
  id: string;
  /** Canvas workflow key (draft id): the same key reuses the same resident session */
  key: string;
  /** Session directory (under workspaceRoot): graph.json copy + log.txt */
  dir: string;
  /** State machine reported by the session process (STATES in session.py) */
  state: string;
  startedAt: string;
  /** Raw stdout lines (events + command replies), ring-bounded */
  log: string[];
  /** Parsed [workflow] JSON events, ring-bounded */
  events: any[];
  /** Node state advanced by node events (driven around real calls, not inferred from logs) */
  nodesDone: string[];
  nodesRunning: string[];
  nodesFailed: string[];
  activeNodes: string[];
  activeEdges: string[];
  usedEdges: string[];
  requestId?: string;
  /** The final state of this run is stored separately so the log ring cannot evict it */
  runEnd?: any;
  proc?: ChildProcess;
  /** Command sequence number: source of request_id dedup */
  seq: number;
  lastRun?: { target?: string; mode: string };
  /** Process spawn time (ms): timer origin for prewarm idle reclaim (WORKFLOW_PREWARM_IDLE_MS) */
  createdAtMs: number;
  /** Most recently committed resource declaration (local GPU picks / cluster address + GPU count): backfills the resource page when returning to the experiment */
  resource?: any;
  /** The graph.json copy still carries the remote api key: set by the write, cleared once the session process has loaded the declaration (scrubbed on its first protocol line) */
  secretOnDisk?: boolean;
}

/* The session registry is memory-only by design: a TrainBench restart terminates all orchestration runs, their child processes exit and GPUs are released (same semantics as stopping on the task page, user ruling). Browser refresh is not included: on page remount restoreSession reconnects in-flight runs by key. No disk-backed re-adoption. */
const workflowSessions = new Map<string, WorkflowSession>(); // id -> session
const workflowKeys = new Map<string, string>(); // key -> session id

/* Idle cap of a prewarmed workflow session: a session that never received a run is released after this long without one.
 * A session that has run keeps its resources until an explicit release (same-key reuse) and is never reaped. */
const WORKFLOW_PREWARM_IDLE_MS = 10 * 60 * 1000;
const WORKFLOW_REAP_INTERVAL_MS = 60 * 1000;

/* The cards a graph declares (`resource.cards`, see the resource keys in swift/dev/webui/graph.py). */
function declaredCards(resource: any): number[] | undefined {
  return Array.isArray(resource?.cards)
    ? (resource.cards as unknown[]).map((g) => Number(g)).filter((g) => Number.isInteger(g) && g >= 0)
    : undefined;
}

/* Process alive and neither released nor lost: the session still owns what it declared. */
function workflowSessionAlive(s: WorkflowSession): boolean {
  return Boolean(s.proc && s.proc.exitCode === null && !s.proc.killed && !['released', 'lost'].includes(s.state));
}

  const WORKFLOW_EVENT_LIMIT = 500;

  /* One stdout line: [workflow] {json} is an event/reply; anything else is noise and only enters the log ring */
  /** Scrub the remote api key from the session's graph.json copy. The python side reads the declaration once at startup, so once the session has answered (its first protocol line) the copy is rewritten without the credential; also run on process close, so a bootstrap that died before answering leaves no key behind. A visitor's credential must not rest on a shared machine. */
  function scrubSessionGraph(session: WorkflowSession): void {
    if (!session.secretOnDisk) return;
    session.secretOnDisk = false;
    try {
      const file = join(session.dir, 'graph.json');
      const graph = JSON.parse(readFileSync(file, 'utf-8')) as { resource?: { server_api_key?: string } };
      if (graph.resource?.server_api_key) {
        graph.resource.server_api_key = '';
        writeFileSync(file, JSON.stringify(graph, null, 2), 'utf-8');
      }
    } catch {
      /* Unreadable copy: nothing left to scrub */
    }
  }

  function handleSessionLine(session: WorkflowSession, line: string): void {
    session.log.push(line);
    if (session.log.length > 500) session.log.splice(0, session.log.length - 500);
    try {
      appendFileSync(join(session.dir, 'log.txt'), `${line}\n`, 'utf-8');
    } catch {
      /* On-disk copy is best effort; the in-memory ring buffer remains the primary path */
    }
    if (!line.startsWith('[workflow] ')) return;
    let ev: any;
    try {
      ev = JSON.parse(line.slice('[workflow] '.length));
    } catch {
      return;
    }
    session.events.push(ev);
    if (session.events.length > WORKFLOW_EVENT_LIMIT) {
      session.events.splice(0, session.events.length - WORKFLOW_EVENT_LIMIT);
    }
    const runEvent = ['run_begin', 'run_plan', 'node', 'edge', 'run_end'].includes(ev.event);
    if (runEvent && ev.request_id !== session.requestId) return;
    if (ev.event === 'run_begin') {
      session.nodesDone = [];
      session.nodesRunning = [];
      session.nodesFailed = [];
      session.activeNodes = [];
      session.activeEdges = [];
      session.usedEdges = [];
    } else if (ev.event === 'run_plan') {
      session.activeNodes = Array.isArray(ev.nodes) ? ev.nodes : [];
      session.activeEdges = Array.isArray(ev.edges) ? ev.edges : [];
    } else if (ev.event === 'edge' && ev.state === 'used' && ev.edge_id) {
      if (!session.usedEdges.includes(ev.edge_id)) session.usedEdges.push(ev.edge_id);
    } else if (ev.event === 'node' && ev.node_id) {
      const id = String(ev.node_id);
      session.nodesRunning = session.nodesRunning.filter((x) => x !== id);
      session.nodesDone = session.nodesDone.filter((x) => x !== id);
      session.nodesFailed = session.nodesFailed.filter((x) => x !== id);
      if (ev.state === 'running') session.nodesRunning.push(id);
      else if (ev.state === 'completed' || ev.state === 'cached') session.nodesDone.push(id);
      else if (ev.state === 'failed') session.nodesFailed.push(id);
    }
    if (ev.event === 'run_end') {
      session.runEnd = ev;
      session.nodesRunning = [];
    } else if (ev.event === 'reply' && ev.op === 'run'
               && ev.request_id === session.requestId && !ev.ok && !session.runEnd) {
      // A rejected run has no run_begin/run_end but still needs an observable final state.
      session.runEnd = { ...ev, event: 'run_end', state: 'failed' };
      session.nodesRunning = [];
      session.state = 'failed';
    }
    // Node/edge state is not session state; idle after a cold start must not end a queued request.
    if (['run_begin', 'run_end', 'stop', 'release_begin', 'release_end', 'session_exit',
         'pause', 'resume', 'paused', 'resumed'].includes(ev.event)
        || (ev.event === 'session' && session.state !== 'queued' && !session.requestId)) {
      if (typeof ev.state === 'string') session.state = ev.state;
    }
    /* The session's first protocol line means the python side has loaded graph.json into memory: drop the remote key from the disk copy */
    if (ev.event === 'session' && session.secretOnDisk) scrubSessionGraph(session);
  }

  /* Send one stdin command; request_id is derived from the sequence number and deduped by the session side */
  function sendSessionCommand(session: WorkflowSession, cmd: Record<string, unknown>): string | null {
    const proc = session.proc;
    if (!proc || !proc.stdin || proc.exitCode !== null || proc.killed) return null;
    session.seq += 1;
    const requestId = `${session.id}-${session.seq}`;
    const payload = { ...cmd, request_id: requestId };
    if (cmd.op === 'run') session.requestId = requestId;
    try {
      proc.stdin.write(JSON.stringify(payload) + '\n');
    } catch {
      return null;
    }
    return requestId;
  }

/** GPU slot occupancy registry: GPU picks of running/starting tasks -> occupant (id + type). */
function gpuOccupants(): Map<number, { id: string; kind: string }> {
  const occ = new Map<number, { id: string; kind: string }>();
  const add = (gpus: number[] | undefined, id: string, kind: string, busy: boolean) => {
    if (!busy || !gpus?.length) return;
    for (const g of gpus) if (!occ.has(g)) occ.set(g, { id, kind });
  };
  for (const t of trainTasks.values()) add(t.gpus, t.id, '训练', t.status === 'running');
  for (const t of deployTasks.values()) add(t.gpus, t.id, '部署', t.status === 'starting' || t.status === 'running');
  for (const t of evalTasks.values()) add(t.local?.gpus, t.id, '评测', t.status === 'starting' || t.status === 'running');
  for (const t of exportTasks.values()) add(t.gpus, t.id, '导出', t.status === 'running');
    /* Count prewarmed workflow sessions too: a prewarm only spawns, but its card list is already in the process's CUDA_VISIBLE_DEVICES
     and the next run reuses that process, so omitting them lets a training task collide on the same card. */
  for (const s of workflowSessions.values()) {
    const name = loadFlows().find((f) => f.id === s.key)?.name;
    add(declaredCards(s.resource), name ?? s.key, '编排', workflowSessionAlive(s));
  }
  return occ;
}

/* Sessions that were only spawned and never received a run hold nothing but their declared GPUs and can be released at any time. 'queued' = a run submission holds the session; 'releasing' = already exiting. Sessions that have run are not listed here (resident resources by design: same-key reuse, explicit release). */
function isIdlePrewarm(s: WorkflowSession): boolean {
  return workflowSessionAlive(s) && !s.lastRun && s.state !== 'queued' && s.state !== 'releasing';
}

/** Release a prewarmed session and log one line; clicking run again on the same key cold-starts via ensureSession. */
function releasePrewarm(s: WorkflowSession, reason: string): void {
  sendSessionCommand(s, { op: 'release' });
  s.state = 'released';
  handleSessionLine(s, errMsg(`[TrainBench] 预热会话 ${s.id} ${reason}，已释放`, `[TrainBench] Prewarm session ${s.id} ${reason}; released`));
}

/* Auto-yield: if a requested GPU hosts a prewarmed session that never ran, release it instead of returning 409 - prewarm only saves a cold start and must not block a real job on the same GPU. After release it no longer counts as occupied (workflowSessionAlive is false), so the conflict check below passes. */
function releaseIdlePrewarmsOn(gpus: number[]): void {
  for (const s of workflowSessions.values()) {
    if (!isIdlePrewarm(s)) continue;
    if (!declaredCards(s.resource)?.some((g) => gpus.includes(g))) continue;
    releasePrewarm(s, errMsg(`声明的卡被其他作业申请（卡 ${gpus.join('、')}）`, `declared cards taken by another job (cards ${gpus.join(', ')})`));
  }
}

/* GPU slot conflict guard: returns an actionable error message on conflict (the create route rejects with 409), null otherwise. Shared by training/eval/export/deploy/orchestration sessions - resource collisions are the most expensive self-healing burden for the model, so block them at submit time (the message lists all three exits: switch GPU / wait / stop the occupying task). */
function gpuConflictError(gpus: number[] | undefined): string | null {
  if (!gpus?.length) return null;
  releaseIdlePrewarmsOn(gpus);
  const occ = gpuOccupants();
  const hits = gpus
    .map((g) => {
      const o = occ.get(g);
      return o ? `卡 ${g}（${o.kind}任务 ${o.id} 占用中）` : null;
    })
    .filter((x): x is string => Boolean(x));
  return hits.length ? `所选显卡已被占用：${hits.join('、')}。换卡、等它结束，或先停止占用任务再提交。` : null;
}

/** Free space (GB) on the filesystem holding swiftHome; null when unprobeable (guard skipped, not blocking). */
function diskFreeGB(): number | null {
  try {
    const st = statfsSync(swiftHome());
    return (st.bavail * st.bsize) / 1e9;
  } catch {
    return null;
  }
}

/** Disk watermark guard: blocks jobs that write many checkpoints (training/export/orchestration) at submit time. */
function diskGuardError(minGB = 2): string | null {
  const free = diskFreeGB();
  return free !== null && free < minGB ? `磁盘可用空间仅 ${free.toFixed(1)}GB（要求 ≥ ${minGB}GB）——先清理旧 checkpoint（prune_checkpoints）再提交。` : null;
}

/* Task history index (history.json): the five task tables are in-memory Maps and adoption only revives live tasks; final-state snapshots go into this index so the history list is not empty after restart and eval/export tasks stay traceable. Single writer = TrainBench, capped at 300 entries. Snapshots omit log/metrics (train recovers them from the output.log tail and metrics.jsonl, script likewise); other fields are kept (eval report, export artifacts, deploy endpoint). */
interface HistoryEntry {
  kind: 'train' | 'eval' | 'export' | 'deploy' | 'script';
  endedAt: string;
  snapshot: Record<string, unknown>;
}

const HISTORY_CAP = 300;

function historyFile(): string {
  return join(swiftHome(), 'history.json');
}

function recordHistory(kind: HistoryEntry['kind'], snapshot: Record<string, unknown>): void {
  try {
    const entries: HistoryEntry[] = (() => {
      try {
        const raw = JSON.parse(readFileSync(historyFile(), 'utf-8')) as HistoryEntry[];
        return Array.isArray(raw) ? raw : [];
      } catch {
        return [];
      }
    })();
    /* Remove the old entry with the same task id and type first: the stop path (DELETE) and the exit callback each record once */
    const deduped = entries.filter((e) => !(e.kind === kind && e.snapshot.id === snapshot.id));
    deduped.unshift({ kind, endedAt: localStamp(), snapshot });
    const capped = deduped.slice(0, HISTORY_CAP);
    const tmp = `${historyFile()}.tmp`;
    writeFileSync(tmp, JSON.stringify(capped));
    renameSync(tmp, historyFile());
  } catch {
    /* History write failure does not affect the task itself */
  }
}

/** Remove one task's entry from the history index (list-record delete): read-modify-atomic-write, same shape as recordHistory. Unknown id = no-op (idempotent delete). */
function removeHistory(kind: HistoryEntry['kind'], id: string): void {
  try {
    const entries: HistoryEntry[] = (() => {
      try {
        const raw = JSON.parse(readFileSync(historyFile(), 'utf-8')) as HistoryEntry[];
        return Array.isArray(raw) ? raw : [];
      } catch {
        return [];
      }
    })();
    const filtered = entries.filter((e) => !(e.kind === kind && e.snapshot.id === id));
    if (filtered.length === entries.length) return;
    const tmp = `${historyFile()}.tmp`;
    writeFileSync(tmp, JSON.stringify(filtered));
    renameSync(tmp, historyFile());
  } catch {
    /* History write failure does not affect the in-memory state */
  }
}

/* Saved-flag toggle (script panel checkbox on the research detail page, and the row delete action on the list): write meta and the history snapshot together - restart recovery of final-state tasks replays history, so changing only memory + meta would lose the saved flag on restart. saved must round-trip all three values: true = kept (TTL exempt), undefined = never touched, false = explicitly deleted by the user — the list filter distinguishes undefined from false for manual (conv-less) tasks, so a delete that only left undefined would make the row reappear. */
function updateScriptSaved(id: string, saved: boolean): void {
  const task = scriptTasks.get(id);
  if (!task) return;
  task.saved = saved;
  writeScriptMeta(task);
  try {
    const entries: HistoryEntry[] = (() => {
      try {
        const raw = JSON.parse(readFileSync(historyFile(), 'utf-8')) as HistoryEntry[];
        return Array.isArray(raw) ? raw : [];
      } catch {
        return [];
      }
    })();
    const hit = entries.find((e) => e.kind === 'script' && e.snapshot.id === id);
    if (!hit) return;
    hit.snapshot = { ...hit.snapshot, saved };
    /* JSON.stringify drops undefined keys = removal from the snapshot; atomic write same as recordHistory */
    const tmp = `${historyFile()}.tmp`;
    writeFileSync(tmp, JSON.stringify(entries));
    renameSync(tmp, historyFile());
  } catch {
    /* History write failure does not affect the in-memory state */
  }
}

/* TTL cleanup of unsaved script entries (saved = exempt): script tasks still unsaved SCRIPT_TTL_DAYS after their final state are deleted together with their task directory (output.log and other run leftovers) and the workspace source file - one-off glue scripts are not worth keeping forever. Source files are judged per script path (one path may be referenced by several tasks; reruns create new tasks): delete only when every referencing task has expired unsaved and nothing references it anymore (neither retained history entries nor in-memory live tasks such as adopted running tasks that are not in history). The same guards as POST /api/scripts apply (confineWorkspace + physical path checks), so only real files inside the workspace can be removed. Saved tasks and their scripts are kept forever; running entries are exempt (the TTL refreshes when the final state is re-registered after adoption); non-savable forms such as sh expire naturally. endedAt comes from localStamp() (machine-local naive); parsing without a suffix interprets it in the same timezone. Missing fields or parse failures are conservatively skipped. */
const SCRIPT_TTL_DAYS = 7;
const SCRIPT_TTL_MS = SCRIPT_TTL_DAYS * 24 * 60 * 60 * 1000;

function pruneScriptHistory(): void {
  let entries: HistoryEntry[];
  try {
    const raw = JSON.parse(readFileSync(historyFile(), 'utf-8')) as HistoryEntry[];
    entries = Array.isArray(raw) ? raw : [];
  } catch {
    return;
  }
  const cutoff = Date.now() - SCRIPT_TTL_MS;
  const stale = new Map<string, string>(); // taskId -> referenced script relative path (may be null on bad data)
  const keptScripts = new Set<string>(); // Script paths still referenced by retained entries
  const kept = entries.filter((e) => {
    if (e.kind !== 'script') return true;
    const id = typeof e.snapshot.id === 'string' ? e.snapshot.id : '';
    if (!id) return true;
    const script = typeof e.snapshot.script === 'string' ? e.snapshot.script : '';
    if (e.snapshot.status === 'running' || e.snapshot.saved === true) {
      if (script) keptScripts.add(script);
      return true;
    }
    /* No 'Z': endedAt is a machine-local naive stamp (localStamp); suffixing would shift it 8h */
    const ended = Date.parse(String(e.endedAt ?? '').replace(' ', 'T'));
    if (!Number.isFinite(ended) || ended > cutoff) {
      if (script) keptScripts.add(script);
      return true;
    }
    stale.set(id, script);
    return false;
  });
  if (!stale.size) return;
  /* Include in-memory live tasks in the reference set: running/adopted tasks may have no history entry (recordHistory writes only at final state and adoption); missing them would delete a script still in use */
  for (const t of scriptTasks.values()) if (t.script) keptScripts.add(t.script);
  /* Script source files referenced only by expired tasks, with no live references left: deleted with the archive */
  for (const script of new Set(stale.values())) {
    if (!script || keptScripts.has(script)) continue;
    try {
      const abs = confineWorkspace(script);
      if (abs && withinRealRoots(abs, [workspaceRoot()]) && existsSync(abs)) {
        rmSync(abs, { force: true });
      }
    } catch {
      /* Source file deletion failure does not block archive cleanup */
    }
  }
  for (const id of stale.keys()) {
    try {
      rmSync(scriptTaskDir(id), { recursive: true, force: true });
    } catch {
      /* Directory cleanup failure does not block index cleanup */
    }
    scriptTasks.delete(id);
  }
  try {
    const tmp = `${historyFile()}.tmp`;
    writeFileSync(tmp, JSON.stringify(kept));
    renameSync(tmp, historyFile());
  } catch {
    /* History write failure does not affect directory cleanup */
  }
}

/* Script summary: one sentence from the leading comment block of the script file (# / // comments, first docstring line) - what the author (agent or user) wrote at the top is the best description of what the script does, shown in the research script panel to help decide whether to save. Deterministic extraction at zero cost; falls back to the parameter list, then undefined (frontend shows a placeholder). In-process cache: the header never changes across runs, so the polled GET list does not reread the file; recomputed on restart. */
const scriptSummaryCache = new Map<string, string | undefined>();
function scriptSummary(t: ScriptTask): string | undefined {
  const cached = scriptSummaryCache.get(t.id);
  if (scriptSummaryCache.has(t.id)) return cached;
  let out: string | undefined;
  const abs = confineWorkspace(t.script);
  if (abs) {
    try {
      const parts: string[] = [];
      const add = (text: string): void => {
        const v = text.trim();
        /* JSDoc skeleton lines (open marker, asterisks, close marker) carry no content and are skipped */
        if (v && !/^[*/]+$/.test(v) && !/coding[:=]/i.test(v) && parts.length < 5) parts.push(v);
      };
      for (const raw of readFileSync(abs, 'utf-8').split('\n').slice(0, 24)) {
        const l = raw.trim();
        if (!l || l.startsWith('#!') || l === '"""' || l === "'''" || l === '*/' || l === '*') continue;
        const m = l.match(/^(?:#+|\/\/+|\*+)\s*(.+?)\s*(?:\*\/)?$/);
        const d = l.match(/^['"]{3}\s*(.+?)\s*['"]{3}/);
        if (m) {
          add(m[1]);
          continue;
        }
        if (d) {
          add(d[1]);
          continue;
        }
        if (l.startsWith('"""') || l.startsWith("'''") || l.startsWith('/*')) {
          add(l.replace(/^['"]{3}\s*/, '').replace(/^(?:\/\*)\s*/, '').replace(/\*\/\s*$/, '').replace(/['"]{3}\s*$/, ''));
          continue;
        }
        break; /* First regular code line: end of the header comment block */
      }
      if (parts.length) out = parts.join('；').slice(0, 160);
    } catch {
      /* Unreadable (deleted/out of bounds): leave empty and fall back to params */
    }
  }
  if (!out && t.args.length) out = `参数：${t.args.join(' ')}`.slice(0, 160);
  scriptSummaryCache.set(t.id, out);
  return out;
}

/** Tail of output.log in the task directory (restores the log buffer after restart; empty when the file is missing) */
/** Read the tail of a file (bounded byte window) so restoring large logs on startup does not read whole files synchronously. */
function readTailText(file: string, maxBytes = 512 * 1024): string {
  const st = statSync(file);
  const length = Math.min(st.size, maxBytes);
  const fd = openSync(file, 'r');
  try {
    const buf = Buffer.alloc(length);
    readSync(fd, buf, 0, length, st.size - length);
    let text = buf.toString('utf-8');
    if (st.size > length) {
      /* The window may start mid-line/mid-UTF8 character: drop the first partial line. */
      const nl = text.indexOf('\n');
      if (nl >= 0) text = text.slice(nl + 1);
    }
    return text;
  } finally {
    closeSync(fd);
  }
}

function readTaskLogTail(dir: string, cap = 500): string[] {
  try {
    return readTailText(join(dir, 'output.log')).split('\n').filter(Boolean).slice(-cap);
  } catch {
    return [];
  }
}

function loadHistory(): void {
  let entries: HistoryEntry[];
  try {
    const raw = JSON.parse(readFileSync(historyFile(), 'utf-8')) as HistoryEntry[];
    entries = Array.isArray(raw) ? raw : [];
  } catch {
    return;
  }
  for (const { kind, snapshot } of entries) {
    const id = typeof snapshot.id === 'string' ? snapshot.id : '';
    if (!id) continue;
    const withLog = { ...snapshot, log: [] as string[] };
    if (kind === 'train') {
      if (trainTasks.has(id)) continue;
      const dir = typeof snapshot.outputDir === 'string' ? dirname(snapshot.outputDir) : '';
      if (dir) withLog.log = readTaskLogTail(dir);
      trainTasks.set(id, { ...(withLog as unknown as TrainTask), metrics: (withLog as unknown as TrainTask).metrics ?? [] });
    } else if (kind === 'eval') {
      if (evalTasks.has(id)) continue;
      evalTasks.set(id, withLog as unknown as EvalTask);
    } else if (kind === 'export') {
      if (exportTasks.has(id)) continue;
      exportTasks.set(id, withLog as unknown as ExportTask);
    } else if (kind === 'deploy') {
      if (deployTasks.has(id)) continue;
      deployTasks.set(id, withLog as unknown as DeployTask);
    } else if (kind === 'script') {
      if (scriptTasks.has(id)) continue;
      withLog.log = readTaskLogTail(scriptTaskDir(id));
      scriptTasks.set(id, withLog as unknown as ScriptTask);
    }
  }
}

/* swift/twinkle version detection (into lineage): one spawnSync probe, cached in-process. Remote tasks run on other machines, so only the local driver side is recorded - an honest record of who is driving. */
let stackVersionCache: { swift?: string; twinkle?: string } | undefined;

function probeStackVersions(): { swift?: string; twinkle?: string } {
  if (stackVersionCache) return stackVersionCache;
  const out: { swift?: string; twinkle?: string } = {};
  try {
    const r = spawnSync(
      resolvePython(),
      ['-c', "import importlib.metadata as m\nfor pkg, key in (('ms-swift', 'swift'), ('twinkle-kit', 'twinkle')):\n    try:\n        print(key, m.version(pkg))\n    except Exception:\n        pass"],
      { encoding: 'utf-8', timeout: 20000 },
    );
    for (const line of (r.stdout ?? '').split('\n')) {
      const m = line.match(/^(swift|twinkle)\s+(\S+)$/);
      if (m) out[m[1] as 'swift' | 'twinkle'] = m[2];
    }
  } catch {
    /* Probe failed: lineage has no version; does not affect the task */
  }
  stackVersionCache = out;
  return out;
}

/* ===== Conversation history server-side persistence (/api/convs; demo mode uses the in-memory store below, never written to the host machine) ===== */

/* In-memory conversation store for demo mode: turns run and refresh/reconnect reconciliation works as usual, but conversations live only in TrainBench process memory - cleared on restart, no host-side files. Conversations of multiple users are not mixed into one shared surface: the conversation list is still blocked by the 403 of GET /api/convs (mutually invisible), and a specific conv id is required to read back one's own bucket. Long-running demo machines are bounded by DELETE cleanup plus demo-scale conversation volume. */
const expoConvStore: { chats: unknown[]; turns: Record<string, Record<string, unknown>> } = {
  chats: [],
  turns: {},
};

function convsFile(): string {
  return join(swiftHome(), 'convs.json');
}

/** Returns null on read failure (distinct from an empty store): on a bad file, running appendTurn/PUT as if empty would replace the whole store with a single-turn bucket - callers must handle null explicitly (abandon the turn / reject the PUT). A missing file is not bad: a fresh environment has no conversations yet and starts empty (otherwise the first turn would always be abandoned and convs.json could never be created). */
function readConvs(): { chats: unknown[]; turns: Record<string, Record<string, unknown>> } | null {
  /* Demo mode: read the in-memory store (never null - the memory store has no bad-file form) */
  if (launchMode() === 'expo') return expoConvStore;
  try {
    const raw = JSON.parse(readFileSync(convsFile(), 'utf-8'));
    return {
      chats: Array.isArray((raw as { chats?: unknown }).chats) ? (raw as { chats: unknown[] }).chats : [],
      turns: (raw as { turns?: Record<string, Record<string, unknown>> }).turns ?? {},
    };
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code === 'ENOENT') return { chats: [], turns: {} };
    return null;
  }
}

function writeConvs(chats: unknown, turns: unknown): void {
  /* Demo mode: write the in-memory store (all turn engine/handler writes funnel here, zero file access) */
  if (launchMode() === 'expo') {
    expoConvStore.chats = Array.isArray(chats) ? chats : [];
    expoConvStore.turns = (turns ?? {}) as Record<string, Record<string, unknown>>;
    return;
  }
  const tmp = `${convsFile()}.tmp`;
  writeFileSync(tmp, JSON.stringify({ chats, turns }));
  renameSync(tmp, convsFile());
}

/* Session wakeup queue: script final-state events are pushed to the originating conversation (run_script registers the conv) and consumed by the conversation page every 2s (take=1, consumed = removed). Same semantics as the research events queue - consume = delete, no display history needed (the event text itself enters the conversation message stream and is auditable). The queue is persisted (wakeup.json): a TrainBench restart (including deploy restart) must not drop pending events, or every deploy would cut off in-flight research relays. Single writer = TrainBench, tmp+rename atomic write. */
const convEvents = new Map<string, { text: string; modelId?: string }[]>();

function wakeupFile(): string {
  return join(swiftHome(), 'wakeup.json');
}

function saveWakeup(): void {
  const home = swiftHome();
  if (!existsSync(home)) mkdirSync(home, { recursive: true });
  const tmp = `${wakeupFile()}.tmp`;
  writeFileSync(tmp, JSON.stringify([...convEvents.entries()]));
  renameSync(tmp, wakeupFile());
}

(function loadWakeup(): void {
  try {
    const raw = JSON.parse(readFileSync(wakeupFile(), 'utf-8')) as [string, { text: string; modelId?: string }[]][];
    for (const [conv, queue] of Array.isArray(raw) ? raw : []) convEvents.set(conv, queue);
  } catch {
    /* Missing or corrupt file: start from an empty queue */
  }
})();

function pushConvEvent(conv: string, ev: { text: string; modelId?: string }): void {
  const queue = convEvents.get(conv) ?? [];
  queue.push(ev);
  if (queue.length > 20) queue.splice(0, queue.length - 20);
  convEvents.set(conv, queue);
  saveWakeup();
}

/* Script reached a final state: push an event with the log tail to the originating conversation (details via the model's own read_script_log) */
function notifyScriptWake(task: ScriptTask, status: 'done' | 'failed' | 'lost'): void {
  if (!task.conv) return;
  /* Script output goes to output.log (written directly by the OS); the in-memory log only holds system lines - the last 5 lines come from the file */
  const tail = readScriptLogTail(task.id).slice(-5).join('\n');
  const outcome =
    status === 'done' ? '已完成' : status === 'failed' ? '失败（exit 非零）' : '在 TrainBench 重启期间结束（退出码未知）';
  pushConvEvent(task.conv, {
    text: `后台脚本 ${task.script}（${task.id}）${outcome}。日志尾 5 行：\n${tail}\n需要完整日志用 read_script_log。`,
    ...(task.modelId ? { modelId: task.modelId } : {}),
  });
  scriptWakeDelivered.set(task.id, true);
}

function pushScriptLog(task: ScriptTask, line: string): void {
  /* Persisted log: read_script_log still works after restart adoption */
  task.updatedAt = touchStamp();
  pushTaskLog(task, line, (l) => appendFileSync(join(scriptTaskDir(task.id), 'output.log'), `${l}\n`));
}

/* Dispatch the interpreter by extension: python with -u (unbuffered, real-time logs), shell/node each to their own, other suffixes executed directly - left to the shebang and the executable bit (failure reasons go to output.log). The command preview on the create page mirrors the same dispatch so both displays match. */
function scriptCommand(abs: string): { cmd: string; args: string[] } {
  const ext = extname(abs).toLowerCase();
  if (ext === '.sh' || ext === '.bash') return { cmd: 'bash', args: [abs] };
  if (ext === '.js' || ext === '.mjs' || ext === '.cjs') return { cmd: 'node', args: [abs] };
  if (ext !== '.py') return { cmd: abs, args: [] };
  return { cmd: resolvePython(), args: ['-u', abs] };
}

function runScriptTask(task: ScriptTask, abs: string): void {
  task.status = 'running';
  /* Write meta first to create the task directory: output.log and the first command-line log both depend on it existing */
  writeScriptMeta(task);
  /* stdout/stderr write directly to output.log (-u, real-time per line): the script is decoupled from the TrainBench process with no 'pipe reader must be alive' constraint - after a TrainBench restart/crash the script keeps running and output keeps landing on disk (the log keeps growing after adoption), eliminating both block-buffer stalls and EPIPE interruptions. */
  const out = openSync(join(scriptTaskDir(task.id), 'output.log'), 'a');
  const { cmd, args: interpreterArgs } = scriptCommand(abs);
  const proc = spawn(cmd, [...interpreterArgs, ...task.args], {
    cwd: taskCwd(),
    env: spawnEnv(),
    stdio: ['ignore', out, out],
  });
  closeSync(out); /* The child already holds the duplicated fd; the parent copy can be closed */
  task.proc = proc;
  task.pid = proc.pid;
  /* Second write adds pid (spawn had not returned at the directory-creating first write): adoption liveness checks and the wakeup pin column both depend on it */
  writeScriptMeta(task);
  pushScriptLog(task, `$ ${[cmd, ...interpreterArgs.filter((a) => a !== abs)].join(' ')} ${task.script}${task.args.length ? ` ${task.args.join(' ')}` : ''}`);
  proc.on('error', (e) => pushScriptLog(task, errMsg(`[TrainBench] script spawn 失败: ${e}`, `[TrainBench] script spawn failed: ${e}`)));
  proc.on('exit', (code) => {
    task.proc = undefined;
    /* An exit triggered by stop (SIGTERM) is not a failure */
    if (task.status !== 'running') {
      writeScriptMeta(task);
      const { proc: _p, ...earlySnapshot } = task;
      recordHistory('script', earlySnapshot as Record<string, unknown>);
      return;
    }
    if (code === 0) {
      task.status = 'done';
      pushScriptLog(task, errMsg('[TrainBench] 脚本执行完成', '[TrainBench] Script completed'));
    } else {
      task.status = 'failed';
      pushScriptLog(task, errMsg(`[TrainBench] 脚本失败 (exit ${code ?? -1})`, `[TrainBench] Script failed (exit ${code ?? -1})`));
    }
    /* Persist the exit code before pushing the wakeup: if a crash happens between the two steps, adoption re-pushes (wakeDelivered is still false) */
    try {
      writeFileSync(join(scriptTaskDir(task.id), 'exit_code'), String(code ?? -1));
    } catch {
      /* Unwritable: the wakeup is still pushed; after a restart it can only be attributed as lost */
    }
    notifyScriptWake(task, code === 0 ? 'done' : 'failed');
    writeScriptMeta(task);
    const { proc: _proc, ...scriptSnapshot } = task;
    recordHistory('script', scriptSnapshot as Record<string, unknown>);
  });
}

function publicScriptTask(t: ScriptTask) {
  return publicOf(t);
}

/* Script orphan adoption (aligned with training/deploy adoption): live scripts are rebuilt into the list from the pid in meta (log restored from the output.log tail); scripts that ended during the restart are finalized by exit_code (done/failed if present, failed-lost otherwise), and undelivered wakeups are re-pushed to the originating conversation. Tasks whose final state was already delivered are not rebuilt - they stay on disk as history so the list does not grow unboundedly. */
function readScriptLogTail(id: string): string[] {
  try {
    const lines = readTailText(join(scriptTaskDir(id), 'output.log'))
      .split('\n')
      /* Scripts may emit tqdm progress frames too (\r-separated); split them the same way as the in-memory log */
      .flatMap((l) => l.split('\r'))
      .filter(Boolean);
    return lines.slice(-500);
  } catch {
    return [];
  }
}

function adoptOrphanScriptTasks(): void {
  const root = join(swiftHome(), 'scripts');
  if (!existsSync(root)) return;
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    let meta: Record<string, unknown>;
    try {
      meta = JSON.parse(readFileSync(join(root, entry.name, 'meta.json'), 'utf-8')) as Record<string, unknown>;
    } catch {
      continue; /* Bad meta: owner cannot be identified, skip */
    }
    const id = typeof meta.id === 'string' ? meta.id : entry.name;
    if (scriptTasks.has(id)) continue;
    const status = typeof meta.status === 'string' ? meta.status : 'running';
    const wakeDelivered = meta.wakeDelivered === true;
    scriptWakeDelivered.set(id, wakeDelivered);
    const alive =
      typeof meta.pid === 'number' &&
      (() => {
        try {
          process.kill(meta.pid as number, 0);
          return true;
        } catch {
          return false;
        }
      })();
    let exitCode: number | undefined;
    try {
      exitCode = Number(readFileSync(join(root, entry.name, 'exit_code'), 'utf-8').trim());
      if (!Number.isFinite(exitCode)) exitCode = undefined;
    } catch {
      /* No exit_code file */
    }
    const task: ScriptTask = {
      id,
      ...(typeof meta.name === 'string' ? { name: meta.name } : {}),
      script: typeof meta.script === 'string' ? meta.script : '(未知)',
      args: Array.isArray(meta.args) ? meta.args.map((a) => String(a)) : [],
      status: 'running',
      startedAt: typeof meta.startedAt === 'string' ? meta.startedAt : 'TrainBench 重启前',
      log: readScriptLogTail(id),
      ...(typeof meta.conv === 'string' && meta.conv ? { conv: meta.conv } : {}),
      ...(typeof meta.modelId === 'string' && meta.modelId ? { modelId: meta.modelId } : {}),
      ...(typeof meta.researchId === 'string' && meta.researchId ? { researchId: meta.researchId } : {}),
      ...(meta.saved !== undefined ? { saved: meta.saved } : {}),
      ...(typeof meta.purpose === 'string' && meta.purpose ? { purpose: meta.purpose } : {}),
      ...(typeof meta.pid === 'number' ? { pid: meta.pid } : {}),
    };
    if (status === 'running' && alive) {
      const adopted = errMsg('[TrainBench] 脚本在 TrainBench 重启后仍在运行，已重新纳入管理', '[TrainBench] Script still running after the TrainBench restart; re-adopted');
      task.log.unshift(adopted);
      /* The hint line is also appended to the file: GET log reads the file (script output is written by the OS), so memory-only would be invisible */
      try {
        appendFileSync(join(root, entry.name, 'output.log'), `${adopted}\n`);
      } catch {
        /* Missing file does not affect the in-memory state */
      }
      /* Adoption is the latest TrainBench takeover (adopted tasks have no stdout handle; only a final state touches them again) */
      task.updatedAt = touchStamp();
      scriptTasks.set(id, task);
      continue;
    }
    /* running but no process: ended while TrainBench was down. Use exit_code if present, otherwise lost. */
    const finalStatus =
      status === 'running' ? (exitCode === 0 ? 'done' : 'failed') : (['done', 'failed', 'stopped'].includes(status) ? (status as ScriptTask['status']) : 'failed');
    task.status = finalStatus;
    task.updatedAt = touchStamp();
    const needWake = Boolean(task.conv) && !wakeDelivered && status === 'running';
    if (needWake) {
      notifyScriptWake(task, exitCode !== undefined ? (exitCode === 0 ? 'done' : 'failed') : 'lost');
    }
    if (status === 'running' || needWake) {
      writeScriptMeta(task);
      scriptTasks.set(id, task);
      const { proc: _p, ...adoptedSnapshot } = task;
      recordHistory('script', adoptedSnapshot as Record<string, unknown>);
    }
    /* Terminal and already delivered: do not rebuild (history stays on disk) */
  }
}

/* ============ Research: research sessions and supervision ============ A research session = an automated iteration loop after the main model converges on quantified pass criteria via the interview: while training runs the session is suspended and the watcher tracks task state transitions (training done -> automatic local direct eval of the checkpoint, failure -> wakeup with the log tail, lost -> resume hint); when the eval finishes the score is recorded in the iteration ledger and compared with the threshold, and all conclusions wait in the event queue for the conversation page to consume (taken = removed) - the main model, woken by the event, decides the next round of Challenger data or wraps up with a report. */

interface ResearchIteration {
  index: number;
  /** Data version used for this round of training (workspace path or identifier) */
  dataVersion?: string;
  trainTaskId?: string;
  evalTaskId?: string;
  /** Checkpoint names already evaluated in parallel mode (prevents duplicate evals) */
  evaluatedCkpt?: string;
  /** Latest evaluated step recorded in during mode (prevents duplicate events) */
  lastEvalStep?: number;
  score?: number;
  /** Model's note for this round: what changed and why */
  note?: string;
}

/** Training config snapshot reused by start_train (copied from the task object when the first round attaches training) */
interface ResearchTrainConfig {
  taskType: 'sft' | 'pt' | 'rl';
  tuner: 'full' | 'lora' | 'trainable_tokens';
  params: Record<string, string | number | boolean>;
  gpus?: number[];
  gpuCount?: number;
  /** Ray cluster address (effective when params.mode='ray'): empty = local cluster (auto) */
  rayAddress?: string;
  plugins?: string[];
}

interface ResearchSession {
  id: string;
  /** Which conversation wakeup events return to (basis for the conversation page polling events) */
  convId: string;
  /** Main model (chat-side config id) */
  modelId: string;
  /** Research short name (chosen by the AI at create_research; list title; falls back to goal) */
  name?: string;
  /** Short name origin: ai = initial name at create_research (display layer translates); user = renamed (UI double-click/pencil or AI update_research; explicit user naming, exempt from translation) */
  nameBy?: 'ai' | 'user';
  goal: string;
  baseModel: string;
  /** Data version root inside the workspace (relative path, e.g. research/<id>/data) */
  dataDir: string;
  evalPlan: {
    mode: 'during' | 'checkpoint' | 'parallel';
    metric: {
      kind: 'evalscope' | 'custom';
      dataset: string;
      metricName: string;
      limit?: number;
      judge?: string;
    };
    threshold: number;
    direction: 'higher' | 'lower';
  };
  budget: { maxIterations: number };
  trainConfig?: ResearchTrainConfig;
  status: 'preparing' | 'training' | 'evaluating' | 'deciding' | 'done' | 'escalated' | 'stopped';
  iterations: ResearchIteration[];
  /** Wakeup event queue (taken = removed; capped at 200 to prevent unbounded growth) */
  events: Array<{ at: string; kind: string; text: string }>;
  /** Event history (append-only; display source of the research page event stream; same cap of 200) */
  eventLog: Array<{ at: string; kind: string; text: string }>;
  /* Merge-window stamp: Date.now() when the queue went empty -> non-empty (set by pushResearchEvent, cleared by takeResearchEvents). Readers fall back with ?? now - old session files lack the field. */
  firstPendingAt?: number;
  /* Stall sentinel bookkeeping: stallSince = start of the continuous no-in-flight-tasks period (ms timestamp, reset to zero whenever anything is in flight); lastStallAt = time of the last stall event (1h cooldown to prevent event flooding). Old session files lack both fields - readers all fall back with ?? 0. */
  stallSince?: number;
  lastStallAt?: number;
  /** taskIds that already got a lost event (train:xxx / eval:xxx): a real loss is reported only once, to prevent re-pushing every tick before the model handles it */
  lostNotified?: string[];
  /* Flag that the final-state script-save reminder was already pushed: four injection points (watcher pass/budget events, PATCH budget fallback and final-state transition hook); this flag ensures one reminder per research final state - the watcher-path reminder lives in the event, and if the model's bookkeeping PATCH hits the hook again it re-reads the link from the receipt. */
  saveReminded?: boolean;
  createdAt: string;
  /** Last activity time (refreshed on event push / state bookkeeping and transitions / rebinding maintenance; not refreshed by taking events); lists sort by it descending, falling back to createdAt */
  updatedAt?: string;
  /** Credential fingerprint that owns the session (research/<owner>.json); 'machine' for normal mode */
  owner?: string;
}

/** Visitor credential of a request: the x-swift-api-key header (exhibition mode keeps the token in the browser); '' means machine-side credentials. The display mask is never a credential. */
function visitorKey(req: { headers: Record<string, string | string[] | undefined> }): string {
  const raw = String(req.headers['x-swift-api-key'] ?? '').trim();
  return raw === MASK ? '' : raw;
}

/* Research ledgers live in ~/.trainbench/research/<owner>.json, one file per credential fingerprint: a visitor's sessions are never written into another visitor's file, and the list endpoint serves one owner without touching the rest. 'machine' is the normal-mode owner (machine-side credentials). The token itself is never stored - only its fingerprint. */
function researchOwnerOf(key: string): string {
  const k = key.trim();
  return k ? createHash('sha256').update(k).digest('hex').slice(0, 16) : 'machine';
}

function researchDir(): string {
  return join(swiftHome(), 'research');
}

function researchFile(owner: string): string {
  return join(researchDir(), `${owner}.json`);
}

function loadResearch(): ResearchSession[] {
  const dir = researchDir();
  let files: string[] = [];
  try {
    files = readdirSync(dir).filter((f) => f.endsWith('.json'));
  } catch {
    /* No directory yet: no sessions */
    return [];
  }
  const out: ResearchSession[] = [];
  for (const f of files) {
    try {
      const raw = JSON.parse(readFileSync(join(dir, f), 'utf-8')) as unknown;
      for (const s of Array.isArray(raw) ? raw : []) {
        if (!s || typeof (s as ResearchSession).id !== 'string') continue;
        /* Older entries have no eventLog (field added later): default to an empty array so readers need no null check. The file name is the authority for ownership. */
        out.push({ eventLog: [] as ResearchSession['eventLog'], ...(s as ResearchSession), owner: f.replace(/\.json$/, '') });
      }
    } catch {
      /* One unreadable file must not hide the others: a lost research ledger must not crash TrainBench */
    }
  }
  return out;
}

function saveResearch(sessions: ResearchSession[], owner = 'machine'): void {
  const dir = researchDir();
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  const file = researchFile(owner);
  if (!sessions.length) {
    try {
      rmSync(file, { force: true });
    } catch {
      /* Nothing to clean */
    }
    return;
  }
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, JSON.stringify(sessions, null, 2));
  renameSync(tmp, file);
}

/** One-time move of the single-file ledger (~/.trainbench/research.json) into the per-owner directory under 'machine'. */
function migrateLegacyResearch(): void {
  const legacy = join(swiftHome(), 'research.json');
  if (!existsSync(legacy)) return;
  try {
    const raw = JSON.parse(readFileSync(legacy, 'utf-8')) as unknown;
    const sessions = (Array.isArray(raw) ? raw : []).filter(
      (s): s is ResearchSession => Boolean(s) && typeof (s as ResearchSession).id === 'string',
    );
    if (sessions.length) saveResearch(sessions, 'machine');
    rmSync(legacy, { force: true });
  } catch {
    /* Unreadable legacy file: leave it in place; the directory store starts empty */
  }
}

/** Research sessions this request may see: exhibition mode shows only the visitor's own (a foreign id answers 404, so ids cannot be probed); normal mode shows all. */
function researchVisible(req: { headers: Record<string, string | string[] | undefined> }): (s: ResearchSession) => boolean {
  if (launchMode() !== 'expo') return () => true;
  const owner = researchOwnerOf(visitorKey(req));
  return (s) => (s.owner ?? 'machine') === owner;
}

/** Whether this request may see a train/eval task with that owner: exhibition mode shows only the visitor's own (a foreign id answers 404, so ids cannot be probed); normal mode shows all. */
function taskOwnedBy(req: { headers: Record<string, string | string[] | undefined> }, owner?: string): boolean {
  if (launchMode() !== 'expo') return true;
  return (owner ?? 'machine') === researchOwnerOf(visitorKey(req));
}

/** A dataset reference that resolves on this machine (absolute or relative path, ~, or an existing file under the task cwd) rather than a hub id. */
function isLocalDatasetRef(name: string): boolean {
  if (!name || name.includes('://')) return false;
  if (isAbsolute(name) || name.startsWith('.') || name.startsWith('~') || name.startsWith('/')) return true;
  try {
    return existsSync(join(taskCwd(), name));
  } catch {
    return false;
  }
}

/* Serialized read-modify-write: the watcher (every 2s) and PATCH share one promise chain to avoid interleaved overwrites; every step rereads the file before writing. */
let researchWriteChain: Promise<unknown> = Promise.resolve();

function mutateResearch(
  id: string,
  fn: (s: ResearchSession) => void,
  /* touch=false for pure consumers (taking events): an empty queue is still written back; stamping would distort 'recently updated' */
  options: { touch?: boolean } = {},
): Promise<ResearchSession | null> {
  const run = async (): Promise<ResearchSession | null> => {
    const sessions = loadResearch();
    const s = sessions.find((x) => x.id === id);
    if (!s) return null;
    fn(s);
    if (options.touch !== false) s.updatedAt = researchNow();
    /* Only the owner's file is rewritten: another visitor's ledger is never touched */
    const owner = s.owner ?? 'machine';
    saveResearch(sessions.filter((x) => (x.owner ?? 'machine') === owner), owner);
    return s;
  };
  const next = researchWriteChain.then(run, run);
  researchWriteChain = next.then(
    () => undefined,
    () => undefined,
  );
  return next;
}

/* Script-save reminder for research final-state summaries (pass / budget exhausted), included only if this research actually ran scripts: the model reminds the user at the end of the summary to tick save in the research detail 'Scripts' tab, with a direct anchor link (#scripts scrolls the detail page to the script panel). It is a turn instruction to the model (delivered once at final state), not a UI-only notification. Four injection points: the watcher's pass/budget events (the channel before summary generation), and PATCH's budget fallback and final-state transition hook - the latter two cover model-driven research with custom scoring + run_script (which bypasses the watcher and sets the final state directly via update_research), where the reminder can only be delivered via the tool receipt. The saveReminded flag prevents duplicate reminders for the same final state. */
function scriptSaveReminder(sessionId: string): string {
  const has = [...scriptTasks.values()].some((t) => t.researchId === sessionId);
  if (!has) return '';
  return `如果总结里提到用脚本（run_script）完成的工作，在末尾提醒用户：值得长期保留的脚本可以去研究详情的「脚本」页签勾选保存（未保存的条目 7 天后自动清理），并用 markdown 链接给出入口：[研究详情 · 脚本](/research/${sessionId}/scripts#scripts)。`;
}

function researchNow(): string {
  return localStamp();
}

/* Merge window of the wakeup queue: a burst landing within the window (train-done + script event, several transitions in one watcher tick) is delivered as ONE synthetic user message instead of one wakeup turn each - the turn, not the event text, is the dominant token cost. Both consumers (turnTimer tick and the chat page's consume=1 poll) share the guard via takeResearchEvents; the stamp is lost on restart / pre-existing sessions lack it, and the ?? 0 fallback ("arrived long ago") drains immediately. */
const RESEARCH_MERGE_WINDOW_MS = 30_000;
/* Isolation window: a lone event (serial chains - the typical custom loop fires one event per ~90s) releases after this much silence instead of waiting out the full merge window; a burst keeps refreshing lastPendingAt, so the merge window still batches it. The turnTimer ticks every 5s, so the effective first-response latency of a lone event is one tick (5-10s) instead of one merge window (30-35s). */
const RESEARCH_ISOLATION_WINDOW_MS = 5_000;

function pushResearchEvent(
  id: string,
  kind: string,
  text: string,
  opts: { notifyOnly?: boolean } = {},
): Promise<void> {
  return mutateResearch(id, (s) => {
    const e = { at: researchNow(), kind, text };
    /* notifyOnly: display history only - informational events (during-eval trend, parallel interim notice) must not wake a turn the model can do nothing with */
    if (!opts.notifyOnly) {
      if (!s.events.length) s.firstPendingAt = Date.now();
      s.lastPendingAt = Date.now();
      s.events.push(e);
      if (s.events.length > 200) s.events.splice(0, s.events.length - 200);
    }
    s.eventLog.push(e);
    if (s.eventLog.length > 200) s.eventLog.splice(0, s.eventLog.length - 200);
  }).then(() => undefined);
}

/** Take the research session's pending events (consume = delete). Consumers: the turnTimer (starts engine wakeup turns) and the chat page's consume=1 poll - both go through here, so the merge windows gate them uniformly. Two-window release: take nothing while the backlog is younger than the merge window AND the newest event is inside the isolation window (a burst mid-stream); a lone event goes silent past the isolation window and drains immediately, while a sustained burst hits the merge-window ceiling and drains as one batch. Within the window nothing is taken (the caller sees an empty queue and retries next tick/poll); taken stamps clear on drain. A lost stamp (restart / pre-existing session) falls back to "arrived long ago" and drains immediately. */
async function takeResearchEvents(id: string): Promise<ResearchSession['events']> {
  let taken: ResearchSession['events'] = [];
  await mutateResearch(id, (x) => {
    if (
      x.events.length &&
      Date.now() - (x.firstPendingAt ?? 0) < RESEARCH_MERGE_WINDOW_MS &&
      Date.now() - (x.lastPendingAt ?? 0) < RESEARCH_ISOLATION_WINDOW_MS
    )
      return;
    taken = x.events;
    x.events = [];
    x.firstPendingAt = undefined;
    x.lastPendingAt = undefined;
  }, { touch: false });
  return taken;
}

/** Take that conversation's pending script events (consume = delete + persisted in sync); the only consumer is turnTimer. Merge discipline: a single pending event releases immediately (a script completion usually demands an action, and the serial chain would otherwise pay a full window of pure latency), and only a pile-up is held for one window so parallel-eval bursts merge into one wakeup turn. Research-channel windows live in takeResearchEvents - the two queues are independent. */
const CONV_EVENT_MERGE_WINDOW_MS = 10_000;
/* Stamp per conv, set on first sight of a pile-up (in-memory only; a restored queue re-stamps on the next tick, which just adds one window of delay - the safe direction) */
const convPendingAt = new Map<string, number>();
function takeConvEvents(conv: string): { text: string; modelId?: string }[] {
  const queue = convEvents.get(conv) ?? [];
  if (!queue.length) {
    convPendingAt.delete(conv);
    return [];
  }
  if (queue.length > 1) {
    const stamped = convPendingAt.get(conv);
    if (stamped === undefined) {
      convPendingAt.set(conv, Date.now());
      return [];
    }
    if (Date.now() - stamped < CONV_EVENT_MERGE_WINDOW_MS) return [];
  }
  convEvents.delete(conv);
  convPendingAt.delete(conv);
  saveWakeup();
  return queue;
}

/* Turn engine handle (created in configureServer): a module-level variable so middleware (turn submit, SSE subscribe, approval API) and the watcher (stall in-flight check) can reference it. */
let engine: TurnEngineHandle | null = null;

/** List omits events / eventLog / firstPendingAt / lastPendingAt (server-internal bookkeeping; fetched separately for payload size) */
function publicResearchSession(s: ResearchSession) {
  const { events: _events, eventLog: _log, firstPendingAt: _pending, lastPendingAt: _pendingLatest, ...rest } = s;
  return rest;
}

/** Compare with the threshold: direction decides whether higher or lower is better */
function researchScorePasses(score: number, plan: ResearchSession['evalPlan']): boolean {
  return plan.direction === 'higher' ? score >= plan.threshold : score <= plan.threshold;
}

/** Checkpoints under the training output directory (v5 form v<N>-<timestamp>; checkpoint- prefix tolerated). Sorted by mtime descending; first = latest. */
function listTrainCheckpoints(outputDir: string): Array<{ name: string; mtimeMs: number }> {
  try {
    return readdirSync(outputDir, { withFileTypes: true })
      .filter((d) => d.isDirectory() && (/^v\d+(-|$)/.test(d.name) || d.name.startsWith('checkpoint')))
      .map((d) => ({ name: d.name, mtimeMs: statSync(join(outputDir, d.name)).mtimeMs }))
      .sort((a, b) => b.mtimeMs - a.mtimeMs);
  } catch {
    return [];
  }
}

/* Local training checkpoint list (one candidate source of the create-page model dropdown). Scanned live per request, not cached: ckpts appear and disappear with training and cleanup, so deleted ones drop from the dropdown without a refresh or invalidation; the scan is pure fs (hundreds of stats for dozens of tasks), millisecond-level. baseModel/tuner come from the task's lineage.json - a LoRA checkpoint needs its base model to be usable, and the page uses this to auto-fill the form. Remote tasks have no local ckpts to enumerate. */
interface CkptEntry {
  path: string;
  taskId: string;
  name: string;
  mtimeMs: number;
  kind: 'lora' | 'full';
  baseModel?: string;
  tuner?: string;
}

function scanLocalCheckpoints(): CkptEntry[] {
  const out: CkptEntry[] = [];
  const trainRoot = join(swiftHome(), 'train');
  let taskIds: string[];
  try {
    taskIds = readdirSync(trainRoot, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name);
  } catch {
    return out;
  }
  for (const taskId of taskIds) {
    let lineage: { model?: unknown; tuner?: unknown } = {};
    try {
      lineage = JSON.parse(readFileSync(join(trainRoot, taskId, 'lineage.json'), 'utf-8'));
    } catch {
      /* Lineage missing (old tasks / write failure): the entry has no base and the dropdown label falls back to the task name */
    }
    const baseModel = typeof lineage.model === 'string' && lineage.model ? lineage.model : undefined;
    const tuner = typeof lineage.tuner === 'string' && lineage.tuner ? lineage.tuner : undefined;
    const outputDir = join(trainRoot, taskId, 'output');
    for (const run of listTrainCheckpoints(outputDir)) {
      const runDir = join(outputDir, run.name);
      /* Legacy form: the run directory itself is the checkpoint; v5 form: list checkpoint-* inside the run */
      const ckpts = run.name.startsWith('checkpoint')
        ? [{ name: run.name, mtimeMs: run.mtimeMs, dir: runDir }]
        : listTrainCheckpoints(runDir).map((c) => ({ ...c, dir: join(runDir, c.name) }));
      for (const c of ckpts) {
        let kind: 'lora' | 'full' | null = null;
        try {
          if (existsSync(join(c.dir, 'adapter_model.safetensors'))) kind = 'lora';
          else if (existsSync(join(c.dir, 'config.json'))) kind = 'full';
        } catch {
          kind = null;
        }
        /* Neither present (mid-write / broken artifact): excluded from the dropdown */
        if (!kind) continue;
        out.push({
          path: c.dir,
          taskId,
          name: c.name,
          mtimeMs: c.mtimeMs,
          kind,
          ...(baseModel ? { baseModel } : {}),
          ...(tuner ? { tuner } : {}),
        });
      }
    }
  }
  return out.sort((a, b) => b.mtimeMs - a.mtimeMs);
}

/** Normalize the eval identity from interview free text: 'live_code_bench (release_v6)' -> registered name + subset */
function parseEvalDataset(raw: string): { name: string; subset?: string } {
  const m = raw.trim().match(/^(.+?)\s*[(（]([^()（）]+)[)）]\s*$/);
  if (m && m[1].trim()) return { name: m[1].trim(), subset: m[2].trim() };
  return { name: raw.trim() };
}

/** Extract the score from an eval report: within the dataset row, look up by metric name first, falling back to the row-level score */
function extractEvalScore(
  report: { dataset: string; rows: unknown[] }[] | undefined,
  dataset: string,
  metricName: string,
): number | null {
  for (const r of report ?? []) {
    if (r.dataset !== dataset) continue;
    for (const row of r.rows) {
      const rec = row as { name?: unknown; score?: unknown; metrics?: Array<{ name?: unknown; score?: unknown }> };
      for (const m of rec.metrics ?? []) {
        if (String(m.name ?? '') === metricName && Number.isFinite(Number(m.score))) return Number(m.score);
      }
      if (
        (metricName === 'score' || String(rec.name ?? '') === metricName) &&
        Number.isFinite(Number(rec.score))
      ) {
        return Number(rec.score);
      }
    }
  }
  return null;
}

/** during-mode trend line for actionable events (replaces the retired during-eval per-step wakeups): last 5 points, empty when the log carries no eval lines */
function duringTrend(log: string[], metricName: string): string {
  const scores = parseDuringEvalScores(log, metricName);
  if (!scores.length) return '';
  return `训练中评测轨迹：${scores.slice(-5).map((x) => `step ${x.step}=${x.score}`).join(' → ')}`;
}

/** during mode: parse `step N  eval: {'metric': v, ...}` lines from the training log */
function parseDuringEvalScores(log: string[], metricName: string): Array<{ step: number; score: number }> {
  const key = metricName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(`['"]${key}['"]\\s*:\\s*([\\d.eE+-]+)`);
  const out: Array<{ step: number; score: number }> = [];
  for (const line of log) {
    if (!line.includes('eval:')) continue;
    const m = line.match(/step (\d+)\s+eval: \{(.+)\}/);
    const kv = m && m[2].match(re);
    if (m && kv) out.push({ step: Number(m[1]), score: Number(kv[1]) });
  }
  return out;
}

/* Research evaluation launch. Local form: base + adapter spawn swift eval directly (no server, no port). Gateway form (remote set): the checkpoint is a twinkle:// URI on the server, scored through the same gateway with adapter_uri. */
function startResearchEval(
  session: ResearchSession,
  adapters: string,
  gpus?: number[],
  remote?: { baseUrl: string; apiKey: string; model: string; adapterUri: string },
): string {
  const id = `eval-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const dir = join(swiftHome(), 'eval', id);
  mkdirSync(dir, { recursive: true });
  /* Structured dataset identity: the 'name (subset)' annotation from interview free text is split into the registered name + subset_list passed through (--eval_dataset_args) - stripping the annotation loses semantics (stripping release_v6 from live_code_bench evaluates the frozen lite default) and score extraction would not match the original name. Launch and score extraction share parseEvalDataset for one normalization. */
  const parsed = parseEvalDataset(session.evalPlan.metric.dataset);
  const datasetArgs = parsed.subset ? { [parsed.name]: { subset_list: [parsed.subset] } } : undefined;
  const task: EvalTask = {
    id,
    modelId: `research:${session.id}`,
    name: `研究 ${session.id.slice(-6)} · ${parsed.name}${parsed.subset ? ` (${parsed.subset})` : ''}`,
    model: remote?.model || session.baseModel,
    baseUrl: remote ? twinkleOpenAiBase(remote.baseUrl) : '',
    items: [
      {
        dataset: parsed.name,
        ...(session.evalPlan.metric.limit ? { limit: session.evalPlan.metric.limit } : {}),
        ...(datasetArgs ? { datasetArgs } : {}),
      },
    ],
    current: 0,
    status: 'starting',
    startedAt: researchNow(),
    log: [],
    outputDir: join(dir, 'output'),
    resultJsonl: join(dir, 'results.jsonl'),
    ...(remote
      ? { remote: { baseUrl: remote.baseUrl.replace(/\/+$/, ''), apiKey: remote.apiKey, model: remote.model, adapterUri: remote.adapterUri } }
      : { local: { model: session.baseModel, adapters: [adapters], ...(gpus?.length ? { gpus } : {}) } }),
    ...(session.owner ? { owner: session.owner } : {}),
  };
  evalTasks.set(id, task);
  void runEvalChain(task);
  return id;
}

/* watcher: ticks every 2s, touches only sessions in training / evaluating state. All writes go through mutateResearch (serialized chain) and do not interleave with PATCH; once the state transitions the condition no longer holds, naturally preventing duplicate events. */
async function researchTick(): Promise<void> {
  for (const session of loadResearch()) {
    try {
      if (session.status === 'training') await watchResearchTrain(session);
      else if (session.status === 'evaluating') await watchResearchEval(session);
      /* The stall sentinel applies to all non-final states: preparing/deciding have no dedicated watcher and stall most easily */
      if (session.status !== 'done' && session.status !== 'escalated' && session.status !== 'stopped') {
        await watchResearchStall(session);
      }
    } catch {
      /* One failed session does not sink the whole tick */
    }
  }
}

/* Stall sentinel: a non-final session with no in-flight tasks for 30 consecutive minutes (no training/eval/scripts, no pending approval) gets one stall wakeup. Event-driven handling only covers the 'task final state' revival exit - interrupted continuation turns, page closure swallowing wakeups, or a model turn dying mid-way all leave the session in a no-task, no-approval, non-final limbo with nobody to wake it. The sentinel mechanizes this discipline: 1h cooldown against flooding; the timer resets as soon as a task is in flight. */
async function watchResearchStall(session: ResearchSession): Promise<void> {
  const busy =
    /* The ledger's latest training/eval task is still running */
    [...session.iterations].reverse().some((it) => {
      const t = it.trainTaskId ? trainTasks.get(it.trainTaskId) : undefined;
      const e = it.evalTaskId ? evalTasks.get(it.evalTaskId) : undefined;
      return (t && t.status === 'running') || (e && (e.status === 'running' || e.status === 'starting'));
    }) ||
    /* A background script of this session's conversation is still running */
    [...scriptTasks.values()].some((s) => s.conv === session.convId && s.status === 'running') ||
    /* An engine turn is in flight (including suspended on approval): events consumed, model deciding or waiting for the user */
    (session.convId ? engine?.busyConv(session.convId) : false) === true;
  if (busy) {
    if (session.stallSince) await mutateResearch(session.id, (s) => { s.stallSince = undefined; });
    return;
  }
  const now = Date.now();
  const since = session.stallSince ?? now;
  if (!session.stallSince) {
    await mutateResearch(session.id, (s) => { s.stallSince = since; });
  }
  const STALL_AFTER_MS = 30 * 60_000;
  const STALL_COOLDOWN_MS = 60 * 60_000;
  if (now - since < STALL_AFTER_MS) return;
  if (now - (session.lastStallAt ?? 0) < STALL_COOLDOWN_MS) return;
  await pushResearchEvent(
    session.id,
    'stall',
    `研究会话已 30 分钟无在飞任务（无训练/评测/脚本在跑、无审批等待），停在 ${session.status}。上一动作可能中断（失败的脚本、断掉的回合）：先读最新事件与账本定位断点，修复后继续推进（数据就绪就 start_train）；无法推进就总结现状并上报用户，不要停在原地。`,
  );
  await mutateResearch(session.id, (s) => {
    s.lastStallAt = now;
  });
}

async function watchResearchTrain(session: ResearchSession): Promise<void> {
  const it = [...session.iterations].reverse().find((x) => x.trainTaskId);
  if (!it?.trainTaskId) return;
  /* Task form guard: trainTaskId is not necessarily a start_train task. PENDING* are placeholders for tasks not actually started while the model does bookkeeping (a real stall is covered by the stall sentinel); script-* are training run via run_script - scripts have their own event surface (exit callback pushes a script event; restart adoption goes through adoptOrphanScriptTasks from on-disk meta.json) and are never found in trainTasks, so every tick would falsely report 'lost' and bounce the session back to deciding idle. Lookup, failure attribution and automatic eval transition only apply to the start_train form. */
  if (it.trainTaskId.startsWith('PENDING') || it.trainTaskId.startsWith('script-')) return;
  const task = trainTasks.get(it.trainTaskId);
  if (!task) {
    /* Report a lost task only once: every tick before the model handles it would hit here, and re-pushing only repeats the flood */
    const lostKey = `train:${it.trainTaskId}`;
    if (session.lostNotified?.includes(lostKey)) return;
    await pushResearchEvent(
      session.id,
      'train-lost',
      `训练任务 ${it.trainTaskId} 失联（TrainBench 可能重启过）。先用 list_checkpoints 看已产出的 checkpoint，倾向 --resume_from_checkpoint 续跑；确认进程已死且无断点再考虑重跑或上报用户。`,
    );
    await mutateResearch(session.id, (s) => {
      (s.lostNotified ??= []).push(lostKey);
      s.status = 'deciding';
    });
    return;
  }
  /* First attach: snapshot the training config into the session for later start_train iterations to reuse */
  if (!session.trainConfig) {
    await mutateResearch(session.id, (s) => {
      if (s.trainConfig) return;
      s.trainConfig = {
        taskType: task.taskType,
        tuner: task.tuner,
        /* Location keys (output_dir etc.) stay out of the snapshot - the executor rebuilds them on start_train reuse */
        params: snapshotTrainParams(Object.fromEntries(Object.entries(task.params).filter(([k]) => !TRAIN_OWNED_KEYS.has(k)))),
        ...(task.gpus?.length ? { gpus: task.gpus } : {}),
        ...(task.gpuCount ? { gpuCount: task.gpuCount } : {}),
        ...(task.rayAddress ? { rayAddress: task.rayAddress } : {}),
        ...(task.plugins.length ? { plugins: task.plugins } : {}),
      };
    });
  }
  if (task.status === 'failed') {
    const tail = task.log.slice(-8).join('\n');
    /* Remote-form failures are attributed to the server side first (ckpt reclaim / resources), prompted separately from local attribution */
    const remoteHint =
      task.params.mode === 'remote'
        ? '\n远端形态：先考虑 server 侧因素（旧 checkpoint 被回收、服务资源），list_checkpoints 的返回里带远端提示。'
        : '';
    await pushResearchEvent(
      session.id,
      'train-failed',
      `迭代 ${it.index} 训练失败：\n${tail}\n\n嵌的是日志尾 8 行，不够用 read_task_log 深读；先 list_checkpoints 查断点，倾向 --resume_from_checkpoint 续跑；连续失败或无断点时停止并上报用户。${remoteHint}`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'deciding';
    });
    return;
  }
  if (task.status === 'stopped') {
    await pushResearchEvent(
      session.id,
      'train-stopped',
      `迭代 ${it.index} 的训练被停止。确认是否预期，再决定 resume / 重跑 / 上报用户。`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'deciding';
    });
    return;
  }
  if (task.status === 'running' && session.evalPlan.mode === 'during') {
    /* during: parse newly appeared eval lines; each new step records one score + one trend event */
    const scores = parseDuringEvalScores(task.log, session.evalPlan.metric.metricName);
    const fresh = scores.filter((x) => x.step > (it.lastEvalStep ?? 0));
    if (fresh.length) {
      const last = fresh[fresh.length - 1];
      await mutateResearch(session.id, (s) => {
        const target = s.iterations.find((x) => x.index === it.index);
        if (target) {
          target.lastEvalStep = last.step;
          target.score = last.score;
        }
      });
      await pushResearchEvent(
        session.id,
        'during-eval',
        `训练中评测（step ${last.step}）：${session.evalPlan.metric.metricName} = ${last.score}。训练仍在进行，无需行动，仅供掌握趋势。`,
        { notifyOnly: true },
      );
    }
    return;
  }
  /* parallel needs a local card and locally enumerated checkpoints: a remote run has neither */
  if (task.status === 'running' && session.evalPlan.mode === 'parallel' && task.params.mode !== 'remote') {
    /* parallel: start an eval in parallel when there is a new checkpoint and a free GPU (interim info; the decision still comes from the final eval) */
    const ckpts = listTrainCheckpoints(task.outputDir);
    const latest = ckpts[0];
    if (latest && latest.name !== it.evaluatedCkpt) {
      const gpus = await queryGpus();
      const busy = new Set(task.gpus ?? []);
      const free = gpus.find((g) => !busy.has(g.index) && g.used < 1000);
      if (free) {
        const evalId = startResearchEval(session, join(task.outputDir, latest.name), [free.index]);
        await mutateResearch(session.id, (s) => {
          const target = s.iterations.find((x) => x.index === it.index);
          if (target) {
            target.evaluatedCkpt = latest.name;
            target.evalTaskId = evalId;
          }
        });
        await pushResearchEvent(
          session.id,
          'parallel-eval',
          `检测到新 checkpoint ${latest.name}，已并行启动中期评测（卡 ${free.index}），结果可在评测任务页查看。训练继续，收口以训练完成后的最终评测为准。`,
          { notifyOnly: true },
        );
      }
    }
    return;
  }
  if (task.status !== 'done') return;
  /* custom metric: scoring is on the model side (custom judge script / run_script) and swift eval cannot run it (the dataset is a custom identifier, not a benchmark name). On training completion push a train-done event instead and hand evaluation back to the model: it runs its own scoring script against the latest checkpoint (script completion wakes the conv separately), records the score via update_research, and compares it with the threshold itself. Set evaluating (watchResearchEval quietly skips without evalTaskId) to prevent duplicate pushes this tick. */
  if (session.evalPlan.metric.kind === 'custom') {
    const trend = duringTrend(task.log, session.evalPlan.metric.metricName);
    await pushResearchEvent(
      session.id,
      'train-done',
      `迭代 ${it.index} 训练完成。metric 是自定义判分（${session.evalPlan.metric.metricName}，阈值 ${session.evalPlan.threshold}${session.evalPlan.direction === 'lower' ? ' 以下' : ' 以上'}）：用自己的评测脚本对最新 checkpoint 打分（run_script 后台跑，完成后会自动通知），分数经 update_research 写进该迭代的 score；达标→总结成果并置 done，未达标且预算内→调整方案后 start_train 下一迭代。${trend ? `\n${trend}` : ''}`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'evaluating';
    });
    return;
  }
  /* Training done: during uses the last in-training score directly; checkpoint/parallel start an eval on the latest ckpt */
  if (session.evalPlan.mode === 'during') {
    const scores = parseDuringEvalScores(task.log, session.evalPlan.metric.metricName);
    const score = scores.length ? scores[scores.length - 1].score : null;
    await finalizeResearchIteration(session, it.index, score, '训练完成（训练中评测口径）', duringTrend(task.log, session.evalPlan.metric.metricName));
    return;
  }
  /* Remote form: the checkpoint lives on the server (twinkle:// URI) and is scored through the same gateway with adapter_uri - no local card, no local checkpoint directory */
  if (task.params.mode === 'remote') {
    const endpoint = taskRemoteEndpoint(task);
    const block = async (text: string): Promise<void> => {
      await pushResearchEvent(session.id, 'eval-blocked', text);
      await mutateResearch(session.id, (s) => {
        s.status = 'deciding';
      });
    };
    if (!endpoint?.apiKey) {
      await block(
        `迭代 ${it.index} 训练完成，但远端评测缺少凭据（访客令牌只存在于浏览器，TrainBench 重启后即失效）。` +
          '请让用户在该会话里再发一条消息以恢复凭据，然后手动重评或重跑本轮。',
      );
      return;
    }
    if (!task.remoteRunId) {
      await block(
        `迭代 ${it.index} 训练完成，但日志里没有回显 server run id，无法枚举远端 checkpoint。读任务日志确认训练是否真的产出 adapter，再决定重评或重跑。`,
      );
      return;
    }
    let remoteCkpts: Array<{ name: string; path: string; mtimeMs: number }> = [];
    try {
      remoteCkpts = await serverTrainingCheckpoints(endpoint, task.remoteRunId);
    } catch (e) {
      await block(`迭代 ${it.index} 训练完成，但 server 侧 checkpoint 枚举失败：${String(e)}。确认凭据与服务地址后重试。`);
      return;
    }
    const remoteLatest = remoteCkpts[0];
    if (!remoteLatest) {
      await block(`迭代 ${it.index} 训练完成，但 server 侧 run ${task.remoteRunId} 没有 checkpoint。检查 save 配置后决定重跑或上报用户。`);
      return;
    }
    const remoteEvalId = startResearchEval(session, '', undefined, {
      baseUrl: endpoint.baseUrl,
      apiKey: endpoint.apiKey,
      /* The gateway routes on the resident base model and applies the adapter from adapter_uri */
      model: task.model || session.baseModel,
      adapterUri: remoteLatest.path,
    });
    await mutateResearch(session.id, (s) => {
      const target = s.iterations.find((x) => x.index === it.index);
      if (target) target.evalTaskId = remoteEvalId;
      s.status = 'evaluating';
    });
    await pushResearchEvent(
      session.id,
      'eval-started',
      `迭代 ${it.index} 训练完成，已通过远端网关对 checkpoint ${remoteLatest.name}（${remoteLatest.path}）启动评测（${session.evalPlan.metric.dataset} · ${session.evalPlan.metric.metricName}）。评测完成会另行事件通知。`,
    );
    return;
  }
  const ckpts = listTrainCheckpoints(task.outputDir);
  const latest = ckpts[0];
  if (!latest) {
    await pushResearchEvent(
      session.id,
      'no-checkpoint',
      `训练完成但 output 下没有 checkpoint 目录（${task.outputDir}），无法自动评测。检查 save 配置后决定重跑或上报用户。`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'deciding';
    });
    return;
  }
  const evalId = startResearchEval(session, join(task.outputDir, latest.name));
  await mutateResearch(session.id, (s) => {
    const target = s.iterations.find((x) => x.index === it.index);
    if (target) target.evalTaskId = evalId;
    s.status = 'evaluating';
  });
  await pushResearchEvent(
    session.id,
    'eval-started',
    `迭代 ${it.index} 训练完成，已对 checkpoint ${latest.name} 自动启动评测（${session.evalPlan.metric.dataset} · ${session.evalPlan.metric.metricName}）。评测完成会另行事件通知。`,
  );
}

async function watchResearchEval(session: ResearchSession): Promise<void> {
  const it = [...session.iterations].reverse().find((x) => x.evalTaskId);
  if (!it?.evalTaskId) return;
  /* Form guard same as watchResearchTrain: PENDING* placeholders and script-* script forms are not the lookup watcher's job */
  if (it.evalTaskId.startsWith('PENDING') || it.evalTaskId.startsWith('script-')) return;
  const task = evalTasks.get(it.evalTaskId);
  if (!task) {
    const lostKey = `eval:${it.evalTaskId}`;
    if (session.lostNotified?.includes(lostKey)) return;
    await pushResearchEvent(
      session.id,
      'eval-lost',
      `评测任务 ${it.evalTaskId} 失联（TrainBench 可能重启过）。重跑评测或上报用户。`,
    );
    await mutateResearch(session.id, (s) => {
      (s.lostNotified ??= []).push(lostKey);
      s.status = 'deciding';
    });
    return;
  }
  if (task.status === 'failed') {
    const tail = task.log.slice(-8).join('\n');
    await pushResearchEvent(
      session.id,
      'eval-failed',
      `迭代 ${it.index} 评测失败：\n${tail}\n\n嵌的是日志尾 8 行，不够用 read_task_log 深读；分析失败原因（样本量？数据格式？）后决定重评或调整方案。`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'deciding';
    });
    return;
  }
  if (task.status !== 'done') return;
  const score = extractEvalScore(task.report, parseEvalDataset(session.evalPlan.metric.dataset).name, session.evalPlan.metric.metricName);
  await finalizeResearchIteration(session, it.index, score, '评测完成');
}

/** Closing one iteration: record the score, compare with the threshold, decide the outcome (pass / iterate / report budget exhausted) */
async function finalizeResearchIteration(
  session: ResearchSession,
  index: number,
  score: number | null,
  label: string,
  /* Optional during-mode trajectory line: the trend info the retired per-step wakeups used to carry, now folded into the actionable event */
  trend?: string,
): Promise<void> {
  if (score === null || !Number.isFinite(score)) {
    await pushResearchEvent(
      session.id,
      'score-miss',
      `${label}，但报告里解析不到 ${session.evalPlan.metric.metricName}（数据集 ${session.evalPlan.metric.dataset}）。核对 metric 名（可读评测任务日志与报告），修正后重评或换指标。`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'deciding';
    });
    return;
  }
  const prev = [...session.iterations].reverse().slice(1).find((x) => x.score !== undefined)?.score;
  const delta =
    prev !== undefined ? `（较上一有分迭代 ${Number((score - prev).toPrecision(4)) >= 0 ? '+' : ''}${Number((score - prev).toPrecision(4))}）` : '';
  await mutateResearch(session.id, (s) => {
    const target = s.iterations.find((x) => x.index === index);
    if (target) target.score = score;
  });
  if (researchScorePasses(score, session.evalPlan)) {
    const saveReminder = scriptSaveReminder(session.id);
    await pushResearchEvent(
      session.id,
      'pass',
      `${label}：${session.evalPlan.metric.metricName} = ${score}${delta}，达到阈值 ${session.evalPlan.threshold}。研究达标——总结成果（最终 checkpoint 路径、各轮分数、数据版本谱系）给用户；可用 deploy_checkpoint 把最佳 checkpoint 直接部署成可对话服务（LoRA 免合并）或 export_checkpoint 固化/推 Hub，并用 update_research 置 done。${trend ? `\n${trend}` : ''}${saveReminder}`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'done';
      if (saveReminder) s.saveReminded = true;
    });
    return;
  }
  const usedIter = session.iterations.length;
  if (usedIter >= session.budget.maxIterations) {
    const saveReminder = scriptSaveReminder(session.id);
    await pushResearchEvent(
      session.id,
      'budget',
      `${label}：${session.evalPlan.metric.metricName} = ${score}${delta}，未达阈值 ${session.evalPlan.threshold}，且预算（${usedIter}/${session.budget.maxIterations} 轮）已用尽。停止迭代，向用户汇报各轮分数与判断（是数据问题还是方案上限），并用 update_research 置 escalated。${trend ? `\n${trend}` : ''}${saveReminder}`,
    );
    await mutateResearch(session.id, (s) => {
      s.status = 'escalated';
      if (saveReminder) s.saveReminded = true;
    });
    return;
  }
  await pushResearchEvent(
    session.id,
    'fail',
    `${label}：${session.evalPlan.metric.metricName} = ${score}${delta}，未达阈值 ${session.evalPlan.threshold}（预算 ${usedIter}/${session.budget.maxIterations}）。分析失败案例、用 Challenger 组件生成下一版数据（评测集不可读），然后 start_train 下一轮，并用 update_research 记录迭代 note。`,
  );
  await mutateResearch(session.id, (s) => {
    s.status = 'deciding';
  });
}

/* Training task orphan adoption (aligned with deploy adoption): task tables are cleared on vite restart while training subprocesses keep running as independent processes. pgrep restores live tasks (torchrun ranks share the command line; dedup by --output_dir; only TrainBench-launched tasks under ~/.trainbench/train are adopted); dead tasks are not rebuilt - the research watcher reports them as 'lost' events for the model to decide on resume. */
function pgrepTrainLines(pattern: string): Promise<Array<{ pid: number; cmdline: string }>> {
  return new Promise((resolvePromise) => {
    const proc = spawn('pgrep', ['-af', pattern], { stdio: ['ignore', 'pipe', 'ignore'] });
    let out = '';
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    proc.on('error', () => resolvePromise([]));
    proc.on('close', () => {
      resolvePromise(
        out
          .split('\n')
          .filter(Boolean)
          .map((l) => {
            const sp = l.indexOf(' ');
            return { pid: Number(l.slice(0, sp)), cmdline: l.slice(sp + 1) };
          })
          .filter((x) => Number.isInteger(x.pid)),
      );
    });
  });
}

async function adoptOrphanTrainTasks(): Promise<void> {
  const lines = await pgrepTrainLines('swift\\.dev\\.cli\\.(sft|pt|rl)');
  const trainRoot = join(swiftHome(), 'train') + sep;
  const byOutput = new Map<string, { pid: number; argv: string[] }>();
  for (const { pid, cmdline } of lines) {
    const argv = cmdline.split(/\s+/);
    const outIdx = argv.indexOf('--output_dir');
    const outputDir = outIdx >= 0 ? argv[outIdx + 1] : '';
    /* Only adopt TrainBench-launched tasks: user-run swift training is not taken over */
    if (!outputDir || !outputDir.startsWith(trainRoot)) continue;
    if (!byOutput.has(outputDir)) byOutput.set(outputDir, { pid, argv });
  }
  for (const [outputDir, { pid, argv }] of byOutput) {
    const segs = outputDir.split(sep).filter(Boolean);
    const id = segs.length >= 2 && segs[segs.length - 1] === 'output' ? segs[segs.length - 2] : `adopted-${pid}`;
    /* History loads synchronously before this async adoption, so a terminal history entry with the
       same id may already be in the map: a live process is newer truth and replaces it. Only an
       in-memory running task (already handled) is skipped. */
    if (trainTasks.get(id)?.status === 'running') continue;
    const joined = argv.join(' ');
    const taskType = (joined.match(/swift\.dev\.cli\.(sft|pt|rl)/)?.[1] ?? 'sft') as TrainTask['taskType'];
    const pick = (flag: string): string | undefined => {
      const i = argv.indexOf(flag);
      return i >= 0 ? argv[i + 1] : undefined;
    };
    const dsIdx = argv.indexOf('--dataset');
    const datasets: string[] = [];
    if (dsIdx >= 0) {
      for (let i = dsIdx + 1; i < argv.length && !argv[i].startsWith('--'); i++) datasets.push(argv[i]);
    }
    /* Remote-form adoption: --mode/--server_base_url/--server_api_key from argv are restored into params (ckpt forwarding / stop / endpoint resolution all read them, not depending on global preferences still being set); the run id is scanned back from already-persisted log lines (the driver echoed it long ago). */
    const params: Record<string, string | number | boolean> = {};
    const mode = pick('--mode');
    if (mode) params.mode = mode;
    const baseUrl = pick('--server_base_url');
    if (baseUrl) params.server_base_url = baseUrl;
    const apiKey = pick('--server_api_key');
    if (apiKey) params.server_api_key = apiKey;
    const log = [
      ...readTaskLogTail(dirname(outputDir)),
      errMsg(
        '[TrainBench] 训练进程在 TrainBench 重启后仍在运行，已重新纳入管理（参数从其命令行还原）',
        '[TrainBench] Training process still running after the TrainBench restart; re-adopted (args restored from its command line)',
      ),
    ];
    const task: TrainTask = {
      id,
      taskType,
      model: pick('--model') ?? '',
      datasets: datasets.length ? datasets : ['(未知)'],
      tuner: (pick('--tuner') as TrainTask['tuner']) ?? 'lora',
      plugins: [],
      params,
      outputDir,
      /* For display: adopted tasks are rebuilt from the real command line (same shape as the spawn-time argv, minus the interpreter) */
      args: argv.slice(1),
      status: 'running',
      startedAt: 'TrainBench 重启前',
      /* Adoption is the latest TrainBench takeover: without a stamp, sorting would fall back to this non-timestamp text */
      updatedAt: touchStamp(),
      /* Log restored from the tail of the persisted output.log (metrics restored in sync from metrics.jsonl) */
      log,
      metrics: [],
      pid,
    };
    if (params.mode === 'remote') {
      const rid = log.map(remoteRunIdFromLine).find(Boolean);
      if (rid) task.remoteRunId = rid;
    }
    trainTasks.set(id, task);
  }
}

/* Runtime liveness probes for adopted tasks: orphans have no child-process handle and natural exits fire no exit callback - without probes status stays running forever, the research watcher never sees the final state, and the stall sentinel's in-flight check is fooled, deadlocking the research session until the next TrainBench restart. Every 5s: if alive, sync metrics (curve updates no longer depend on someone having the training page open); if dead, determine the final state from exit_code (written first by the exit callback) and backfill lineage - the regular research watcher then pushes the event within 2s. Spawned tasks have a proc handle and the exit callback flips state itself; this only touches the adopted form (running, no handle, pid recorded). */
function adoptTrainTick(): void {
  for (const task of trainTasks.values()) {
    if (task.status !== 'running' || task.proc || !task.pid) continue;
    let alive: boolean;
    try {
      process.kill(task.pid, 0);
      alive = true;
    } catch {
      alive = false;
    }
    if (alive) {
      syncTrainMetricsFile(task);
      continue;
    }
    let exitCode: number | undefined;
    try {
      exitCode = Number(readFileSync(join(dirname(task.outputDir), 'exit_code'), 'utf-8').trim());
      if (!Number.isFinite(exitCode)) exitCode = undefined;
    } catch {
      /* No exit_code file: exited during a TrainBench shutdown window before the callback could run */
    }
    task.pid = undefined;
    invalidateRemoteLoras();
    if (exitCode === 0) {
      task.status = 'done';
      pushTrainLog(task, errMsg('[TrainBench] 训练完成', '[TrainBench] Training completed'));
    } else {
      task.status = 'failed';
      pushTrainLog(task, errMsg(`[TrainBench] 训练失败 (exit ${exitCode !== undefined ? exitCode : '未知（TrainBench 重启期间退出）'})`, `[TrainBench] Training failed (exit ${exitCode !== undefined ? exitCode : 'unknown - exited during the TrainBench restart'})`));
    }
    writeTrainLineage(task);
  }
}

/* Challenger component template library (TrainBench root challenger-templates/, shipped with the npm package): templates are the read-only source of truth; install copies them into workspace/challenger/ where the model can read, modify and extend them. Each template's first docstring self-describes with four lines: name/desc/usage/guards. */
function challengerDir(): string {
  return join(dirname(fileURLToPath(import.meta.url)), 'challenger-templates');
}

function listChallengerTemplates(): Array<{ name: string; desc: string; usage: string; guards: string }> {
  let files: string[];
  try {
    files = readdirSync(challengerDir()).filter((f) => f.endsWith('.py'));
  } catch {
    return [];
  }
  const out: Array<{ name: string; desc: string; usage: string; guards: string }> = [];
  for (const f of files) {
    try {
      const src = readFileSync(join(challengerDir(), f), 'utf-8');
      const doc = src.match(/^"""([\s\S]*?)"""/m)?.[1] ?? '';
      const field = (k: string): string => doc.match(new RegExp(`^${k}:\\s*(.+)$`, 'm'))?.[1]?.trim() ?? '';
      out.push({ name: f.replace(/\.py$/, ''), desc: field('desc') || field('name'), usage: field('usage'), guards: field('guards') });
    } catch {
      /* One corrupt file does not affect the whole */
    }
  }
  return out;
}

/** GPU list probed via nvidia-smi: data source for GPU selection on the create deploy page. Returns an empty array on probe failure (no driver / no GPU) - the page degrades an empty list to 'enter GPU ids manually'. */
function queryGpus(): Promise<Array<{ index: number; name: string; used: number; total: number }>> {
  return new Promise((resolvePromise) => {
    const proc = spawn(
      'nvidia-smi',
      ['--query-gpu=index,name,memory.used,memory.total', '--format=csv,noheader,nounits'],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let out = '';
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    proc.on('error', () => resolvePromise([]));
    proc.on('close', () => {
      const gpus = out
        .split('\n')
        .map((l) => l.trim())
        .filter(Boolean)
        .map((l) => {
          const [index, name, used, total] = l.split(',').map((s) => s.trim());
          return { index: Number(index), name: name ?? '', used: Number(used), total: Number(total) };
        })
        .filter((g) => Number.isInteger(g.index) && Number.isFinite(g.total));
      resolvePromise(gpus);
    });
  });
}

/* swift environment probe (backend of the agent's env_info tool): version + install path + interpreter. The first import swift takes over ten seconds, so the Promise is cached in-process and probed once; failure returns null (swift not installed etc.) without blocking the GPU part. */
let swiftEnvCache: Promise<{ version: string; path: string } | null> | null = null;
function probeSwiftEnv(): Promise<{ version: string; path: string } | null> {
  if (!swiftEnvCache) {
    swiftEnvCache = new Promise((resolvePromise) => {
      const py = resolvePython();
      const proc = spawn(
        py,
        ['-c', 'import swift, importlib.metadata as m; print(m.version("ms-swift")); print(swift.__file__)'],
        { stdio: ['ignore', 'pipe', 'pipe'] },
      );
      let out = '';
      const timer = setTimeout(() => proc.kill('SIGKILL'), 90_000);
      proc.stdout?.on('data', (b: Buffer) => {
        out += b.toString('utf-8');
      });
      proc.on('error', () => {
        clearTimeout(timer);
        resolvePromise(null);
      });
      proc.on('close', () => {
        clearTimeout(timer);
        const lines = out.split('\n').map((s) => s.trim()).filter(Boolean);
        resolvePromise(lines.length >= 2 ? { version: lines[0], path: lines[1] } : null);
      });
    });
  }
  return swiftEnvCache;
}

/* evalscope availability probe: before the model builds an eval chain it is often bitten by a split environment (registry module not found, version mismatch); rather than letting it write probe scripts in a chain, env_info reports it all at once. Failure returns null (not installed), likewise cached in-process and probed once. */
let evalscopeCache: Promise<{ version: string } | null> | null = null;
function probeEvalscope(): Promise<{ version: string } | null> {
  if (!evalscopeCache) {
    evalscopeCache = new Promise((resolvePromise) => {
      const proc = spawn(
        resolvePython(),
        ['-c', 'import importlib.metadata as m; print(m.version("evalscope"))'],
        { stdio: ['ignore', 'pipe', 'pipe'] },
      );
      let out = '';
      const timer = setTimeout(() => proc.kill('SIGKILL'), 30_000);
      proc.stdout?.on('data', (b: Buffer) => {
        out += b.toString('utf-8');
      });
      proc.on('error', () => {
        clearTimeout(timer);
        resolvePromise(null);
      });
      proc.on('close', () => {
        clearTimeout(timer);
        const v = out.split('\n').map((s) => s.trim()).filter(Boolean)[0];
        resolvePromise(v ? { version: v } : null);
      });
    });
  }
  return evalscopeCache;
}

/* evalscope benchmark registry (name -> subset domain): --eval_dataset accepts exact names only, and version annotations go through subset_list in --eval_dataset_args (the live_code_bench (release_v6) incident). The first import evalscope takes a few seconds; successes cached per interpreter (re-probed when python changes), failures not cached - null only means unreachable right now, not freezing a transient blip into permanent failure. */
let benchmarksCache: Record<string, string[]> | null = null;
let benchmarksCachePython: string | null = null;
let benchmarksInflight: Promise<Record<string, string[]> | null> | null = null;
function probeBenchmarks(): Promise<Record<string, string[]> | null> {
  if (benchmarksCache !== null && benchmarksCachePython === resolvePython()) return Promise.resolve(benchmarksCache);
  if (benchmarksInflight) return benchmarksInflight;
  let resolveInflight: (v: Record<string, string[]> | null) => void = () => undefined;
  const finish = (v: Record<string, string[]> | null): void => {
    benchmarksInflight = null;
    if (v !== null) {
      benchmarksCache = v;
      benchmarksCachePython = resolvePython();
    }
    resolveInflight(v);
  };
  benchmarksInflight = new Promise((r) => {
    resolveInflight = r;
    const proc = spawn(
      resolvePython(),
      [
        '-c',
        'import json\nfrom evalscope.api.registry import BENCHMARK_REGISTRY\nprint(json.dumps({k: sorted(getattr(m, "subset_list", None) or []) for k, m in BENCHMARK_REGISTRY.items()}))',
      ],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let out = '';
    const timer = setTimeout(() => proc.kill('SIGKILL'), 90_000);
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    proc.on('error', () => {
      clearTimeout(timer);
      finish(null);
    });
    proc.on('close', (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        finish(null);
        return;
      }
      try {
        const parsed = JSON.parse(out.trim()) as Record<string, string[]>;
        finish(parsed && typeof parsed === 'object' ? parsed : null);
      } catch {
        finish(null);
      }
    });
  });
  return benchmarksInflight;
}

/* Model cache root: weights land here when swift / the eval chain uses hub ids (MODELSCOPE_CACHE can change the default location); a custom eval starting vllm needs a disk path - reporting it saves the model from probing with find layer by layer. */
function modelCacheRoot(): string {
  return process.env.MODELSCOPE_CACHE || join(homedir(), '.cache', 'modelscope');
}

/** Find the deploy driver process listening on a port (pid + full command line); null if not found */
function findDeployCmdline(port: number): Promise<{ pid: number; cmdline: string } | null> {
  return new Promise((resolvePromise) => {
    const proc = spawn('pgrep', ['-af', `swift.dev.cli.deploy.*--port ${port}`], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    proc.stdout?.on('data', (b: Buffer) => {
      out += b.toString('utf-8');
    });
    proc.on('error', () => resolvePromise(null));
    proc.on('close', () => {
      const line = out.split('\n').map((l) => l.trim()).find(Boolean);
      if (!line) {
        resolvePromise(null);
        return;
      }
      const pid = Number(line.split(/\s+/)[0]);
      resolvePromise(Number.isInteger(pid) && pid > 0 ? { pid, cmdline: line } : null);
    });
  });
}

/** Restart adoption: task tables are memory-only, so after a TrainBench restart the list is empty, but attached deploy subprocesses survive vite (pkill only kills node) and become orphaned - still holding GPUs, still registered in models.json, yet invisible on the deploy page. At startup, probe registered entries and bring orphans back under management: creation params restored from the driver's real command line, stop relies on the recorded pid; registrations that fail the probe are stale and removed. */
async function adoptOrphanDeploys(): Promise<void> {
  const registered = loadModels().filter((m) => m.note === 'swift 部署');
  for (const m of registered) {
    const portMatch = m.baseUrl.match(/:(\d+)\/v1/);
    const port = portMatch ? Number(portMatch[1]) : NaN;
    if (!Number.isInteger(port) || port <= 0) continue;
    try {
      const res = await fetch(`http://127.0.0.1:${port}/v1/models`, {
        signal: AbortSignal.timeout(2000),
      });
      if (!res.ok) throw new Error('endpoint not ready');
    } catch {
      /* Probe failed = process dead but registration still present (orphan from an abnormal exit); remove it */
      saveModels(loadModels().filter((x) => x.id !== m.id));
      continue;
    }
    const found = await findDeployCmdline(port);
    const argv = found?.cmdline ?? '';
    const pick = (flag: string): string | undefined => argv.match(new RegExp(`${flag} (\\S+)`))?.[1];
    /* adapters is a multi-value flag: take all tokens up to the next flag (adopted tasks only need display and stop, not exact per-item restoration) */
    const adapters = (argv.match(/--adapters ((?:\S+\s*)*\S+)(?=\s+--|$)/)?.[1] ?? '')
      .split(/\s+/)
      .filter(Boolean);
    const task: DeployTask = {
      id: `adopted-${port}`,
      servedName: m.id,
      model: pick('--model') ?? m.model,
      engine: pick('--infer_backend') === 'sglang' ? 'sglang' : 'vllm',
      port,
      status: 'running',
      startedAt: 'TrainBench 重启前',
      log: [
        errMsg(
          '[TrainBench] 部署进程在 TrainBench 重启后仍在运行，已重新纳入管理（参数从其命令行还原）',
          '[TrainBench] Deploy process still running after the TrainBench restart; re-adopted (args restored from its command line)',
        ),
      ],
      registered: true,
      ...(adapters.length ? { adapters } : {}),
      ...(found ? { pid: found.pid } : {}),
    };
    deployTasks.set(task.id, task);
  }
}

function startDeployTask(body: {
  model: string;
  servedName?: string;
  engine?: string;
  port?: number;
  adapters?: unknown;
  mergeLora?: unknown;
}) {
  const model = String(body.model ?? '').trim();
  if (!model) throw new Error('model is required');
  const engine = body.engine === 'sglang' ? 'sglang' : 'vllm';
  const servedName =
    String(body.servedName ?? '').trim() || model.split('/').pop() || model;
  /* The frontend passes an array to avoid space-splitting ambiguity (paths with spaces do not break) */
  const rawAdapters = (Array.isArray(body.adapters) ? body.adapters : [])
    .map((a: unknown) => String(a ?? '').trim())
    .filter(Boolean);
  const mergeLora = body.mergeLora === true;
  /* When a single unnamed adapter is attached directly, give it the served name: in the main scenario of picking a ckpt on the deploy page, a request using the served name (same source as the conversation-page dropdown) should route to the LoRA - unnamed, the CLI default adapter-1 is unknown to anyone and the served name silently lands on the bare base entry. Multiple adapters or a user-filled name=path are left as is; with merge_lora the adapter name is meaningless (merged into the weights, no request-time routing) and untouched too. */
  const adapters =
    !mergeLora && rawAdapters.length === 1 && !rawAdapters[0].includes('=')
      ? [`${servedName}=${rawAdapters[0]}`]
      : rawAdapters;
  const id = `deploy-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  return { id, model, engine, servedName, adapters, mergeLora };
}

/** An injectable skill: the frontmatter description (the only resident content in index-style injection) + the full SKILL.md + a list of relative paths of other markdown files in the same directory. */
interface SkillEntry {
  group: 'swift' | 'modelscope' | 'huggingface';
  name: string;
  description: string;
  content: string;
  files: string[];
}

/* Skill sources injected into the model context on the home page. swift group: this repo's skills/ first (edits take effect immediately when developing inside the swift repo), otherwise the copy fetch-skills placed in public/ (published artifact form); the modelscope group reads only the public/ copy (placed by `npm run fetch:skills`, empty if not run). */
/** The SKILL.md frontmatter description (single-line value or >- folded block): in index-style injection, the only content of each skill that stays resident in the context; when missing the frontend falls back to a body summary. */
function parseSkillDescription(content: string): string {
  const m = content.match(/^---\n([\s\S]*?)\n---\n/);
  if (!m) return '';
  const fm = m[1];
  const dm = fm.match(/^description:\s*(.*)$/m);
  if (!dm) return '';
  const inline = dm[1].trim();
  if (
    inline &&
    inline !== '>-' &&
    inline !== '>' &&
    inline !== '|-' &&
    inline !== '|' &&
    !inline.startsWith('>-') &&
    !inline.startsWith('|-')
  ) {
    return (inline.startsWith('"') && inline.endsWith('"')) || (inline.startsWith("'") && inline.endsWith("'"))
      ? inline.slice(1, -1)
      : inline;
  }
  /* Folded block: deeper-indented lines after description: are joined until a blank line or a return to column 0 */
  const after = fm.slice(fm.indexOf(dm[0]) + dm[0].length).split('\n');
  const folded: string[] = [];
  for (const l of after) {
    if (!l.trim()) {
      if (folded.length) break;
      continue;
    }
    if (!/^\s+\S/.test(l)) break;
    folded.push(l.trim());
  }
  return folded.join(' ');
}

function scanSkills(root: string, group: SkillEntry['group']): SkillEntry[] {
  if (!existsSync(root)) return [];
  const entries: SkillEntry[] = [];
  for (const d of readdirSync(root, { withFileTypes: true })) {
    if (!d.isDirectory()) continue;
    const dir = join(root, d.name);
    const skillMd = join(dir, 'SKILL.md');
    if (!isFile(skillMd)) continue;
    const files: string[] = [];
    const walk = (sub: string) => {
      for (const f of readdirSync(sub, { withFileTypes: true })) {
        const p = join(sub, f.name);
        if (f.isDirectory()) walk(p);
        else if (f.name.endsWith('.md') && f.name !== 'SKILL.md') files.push(relative(dir, p));
      }
    };
    walk(dir);
    entries.push({
      group,
      name: d.name,
      description: parseSkillDescription(readFileSync(skillMd, 'utf-8')),
      content: readFileSync(skillMd, 'utf-8'),
      files: files.sort(),
    });
  }
  return entries;
}

/** Narrowing wrapper around isFileSync (used here for file-existence checks outside readdirSync withFileTypes) */
function isFile(p: string): boolean {
  try {
    return statSync(p).isFile();
  } catch {
    return false;
  }
}

/* Hub-group skill root: follows hubMode() to switch groups - ms reads the modelscope copy (placed by `npm run fetch:skills`, empty if not run), hf reads the huggingface copy (same mechanism). The swift group holds swift usage skills, unrelated to the hub and always present. The group name is the directory name under public/. */
function hubSkillGroup(): 'modelscope' | 'huggingface' {
  return hubMode() === 'hf' ? 'huggingface' : 'modelscope';
}

function listSkills(): SkillEntry[] {
  const root = dirname(fileURLToPath(import.meta.url));
  const hubGroup = hubSkillGroup();
  return [
    ...scanSkills(swiftSkillsRoot(), 'swift'),
    ...scanSkills(join(root, 'public', 'skills', hubGroup), hubGroup),
  ];
}

/** swift-group skill root: this repo's skills/ first (edits take effect immediately), otherwise the public/ copy */
function swiftSkillsRoot(): string {
  const root = dirname(fileURLToPath(import.meta.url));
  const localSwift = resolve(root, '../../skills');
  return isFile(join(localSwift, 'swift-usage', 'SKILL.md'))
    ? localSwift
    : join(root, 'public', 'skills', 'swift');
}

/** Read one skill's document (backend of the agent's read_skill tool): the SKILL.md main document or an attached .md. Looked up by skill name in both group roots (the model only sees skill names, not groups); the path is confined to the skill directory and only .md is allowed. offset/limit is a line window (same semantics as fs read): first 200 lines by default, 2000 max - the main document can reach tens of thousands of characters and reading it whole would blow the context in one go. */
function readSkillDocFile(
  skill: string,
  file: string,
  offset?: number,
  limit?: number,
): { content: string; offset: number; lines: number; reachedEnd: boolean } | null {
  if (!skill || !/^[A-Za-z0-9_-]+$/.test(skill) || !file || !file.endsWith('.md')) return null;
  const root = dirname(fileURLToPath(import.meta.url));
  const bases = [swiftSkillsRoot(), join(root, 'public', 'skills', hubSkillGroup())];
  for (const base of bases) {
    const dir = join(base, skill);
    if (!isFile(join(dir, 'SKILL.md'))) continue;
    const abs = resolve(dir, file);
    if (abs !== dir && !abs.startsWith(dir + sep)) return null;
    if (!isFile(abs)) continue;
    const all = readFileSync(abs, 'utf-8').split('\n');
    const start = offset !== undefined ? Math.min(offset, all.length) : 1;
    const take = Math.min(limit !== undefined ? limit : 200, 2000);
    const slice = all.slice(start - 1, start - 1 + take);
    return {
      content: slice.join('\n'),
      offset: start,
      lines: slice.length,
      reachedEnd: start - 1 + take >= all.length,
    };
  }
  return null;
}

function swiftApiPlugin(): Plugin {
  return {
    name: 'swift-api',
    configureServer(server) {
      /* The single-instance lock comes before everything: the single-writer file surface must not let two TrainBench instances step on each other */
      acquireTrainbenchLock(server);
      /* Client allowlist: refuse requests from addresses outside TRAINBENCH_ALLOWED_HOSTS */
      server.middlewares.use((req: IncomingMessage, res: ServerResponse, next: () => void) => {
        if (clientMayConnect(req)) return next();
        res.statusCode = 403;
        res.end('TrainBench: this client is not in TRAINBENCH_ALLOWED_HOSTS.');
      });
      const listenHost = server.config.server.host;
      if (!isLoopbackListen(listenHost) && !(allowedClients.length > 0 && !anyoneMayConnect)) {
        console.warn(
          `[trainbench] listening on ${listenHost === true ? 'all interfaces' : listenHost}: anyone who can reach this port can use ` +
            'TrainBench (there is no login). Set TRAINBENCH_ALLOWED_HOSTS to the client IPs that may connect.',
        );
      }
      /* One-time move of the single-file research ledger into the per-owner directory */
      migrateLegacyResearch();
      /* Loopback calls made by agent tools carry the token of the turn that is running: the fetch wrapper reads the AsyncLocalStorage store and attaches it to requests aimed at this server only (a visitor's token never reaches a third-party endpoint). Installed once per process - a vite config restart reruns configureServer. */
      const globals = globalThis as { __TRAINBENCH_FETCH_WRAPPED__?: boolean; __TRAINBENCH_PORT__?: number };
      if (!globals.__TRAINBENCH_FETCH_WRAPPED__) {
        globals.__TRAINBENCH_FETCH_WRAPPED__ = true;
        const inner = globalThis.fetch;
        globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
          const key = currentVisitorKey();
          const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
          const port = globals.__TRAINBENCH_PORT__ ?? 5180;
          const loopback = url.startsWith(`http://127.0.0.1:${port}`) || url.startsWith(`http://localhost:${port}`);
          /* Non-ASCII tokens cannot travel in a header (fetch throws before the request leaves) */
          if (!key || !/^[\x21-\x7e]+$/.test(key)) return inner(input, init);
          if (!loopback) {
            return inner(input, init);
          }
          const headers = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined));
          /* An explicit header (the turn's own token) wins: the wrapper only fills the gap */
          if (headers.has('x-swift-api-key')) return inner(input, init);
          headers.set('x-swift-api-key', key);
          return input instanceof Request ? inner(new Request(input, { headers })) : inner(input, { ...init, headers });
        }) as typeof fetch;
      }
      /* Turn engine (single writer): the executor of conversation turns - both page submissions and event wakeups run through it, and only it writes the turns bucket in convs.json. Tool executors self-call the local HTTP via apiBase() (port injected into globalThis), the same execution surface as the browser. */
      const port = server.config.server.port;
      (globalThis as { __TRAINBENCH_PORT__?: number }).__TRAINBENCH_PORT__ = typeof port === 'number' ? port : 5180;
      engine = createTurnEngine({
        readTurns: (conv, model) => {
          const c = readConvs();
          if (c === null) return null;
          return (c.turns[conv]?.[model] as ChatMessage[] | undefined) ?? [];
        },
        appendTurn: (conv, model, msg) => {
          const c = readConvs();
          /* Throw on a bad file (turn fails, nothing persisted); replacing the whole store with a single-turn bucket as if empty is forbidden */
          if (c === null) throw new Error('convs.json unreadable');
          const buckets = { ...(c.turns[conv] ?? {}) } as Record<string, unknown[]>;
          buckets[model] = [...(buckets[model] ?? []), msg as unknown];
          writeConvs(c.chats, { ...c.turns, [conv]: buckets });
        },
        upsertChat: (conv, title) => {
          const c = readConvs();
          if (c === null) return; /* Bad file: no profile created - the turn still runs, metadata is filled in next time */
          const chats = [...c.chats] as Array<{ id?: unknown; title?: unknown; updatedAt?: unknown }>;
          const hit = chats.find((x) => x?.id === conv);
          if (hit) {
            hit.updatedAt = Date.now();
            if (title) hit.title = title;
          } else {
            chats.push({ id: conv, ...(title ? { title } : {}), updatedAt: Date.now() });
          }
          writeConvs(chats, c.turns);
        },
        loadModel: (modelId) => resolveModel(modelId, currentVisitorKey()),
        /* Sampling defaults only: the reply-length cap left the settings page, and a maxTokens left in an old settings file must not keep capping the turns that no longer send the field */
        chatDefaults: () => {
          const d = (loadTrainbenchSettings() as { chatDefaults?: { temperature?: number; topP?: number } }).chatDefaults;
          return { temperature: d?.temperature, topP: d?.topP };
        },
        /* Exhibition mode: the engine leaves out the machine-side write tools (shell, file writes, scripts) */
        isExpo: () => launchMode() === 'expo',
        /* Context window for turns the page did not hand one (wakeup turns): the context-length setting, 100k class when unset */
        contextTokens: () => {
          const n = (loadTrainbenchSettings() as { chatDefaults?: { contextLength?: unknown } }).chatDefaults?.contextLength;
          return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : 100_000;
        },
        uiLocale: () => ((loadTrainbenchSettings() as { locale?: string }).locale === 'zh' ? 'zh' : 'en'),
        readExperimentsHead: () => {
          try {
            return readFileSync(join(workspaceRoot(), 'EXPERIMENTS.md'), 'utf-8').split('\n').slice(0, 60).join('\n');
          } catch {
            return '';
          }
        },
        summariesFile: () => join(swiftHome(), 'summaries.json'),
        dataDir: () => swiftHome(),
        onSeveredTurn: (conv, model) => {
          /* Compensation for abnormally dead turns (generation cut mid-way / upstream stream break): the wakeup event was consumed and lost with the turn, so without this it waits for the 30-minute stall sentinel. Goes through the conv event queue (with modelId; consumed by turnTick within the next 5s tick to start a continuation turn) - it does not depend on the research archive existing, so research run from a plain conversation via self-run scripts is covered too. */
          pushConvEvent(conv, {
            text: `回合异常中断（流式断开）。本回合消费的唤醒事件在此补偿：读最新对话尾部与工作区文件定位断点，继续推进；无法推进就总结现状并上报用户，不要停在原地。`,
            modelId: model,
          });
        },
      });
      /* Restart recovery: synchronous history + script adoption/cleanup must complete during
         configureServer so the very first /api/train poll already sees historical tasks (async
         process probes below used to run first, leaving early polls empty until pgrep/deploy probes
         finished). Loaded history entries skip ids already restored (live adopted scripts); async
         training/deploy adoption later overwrites any stale terminal entry with the live process. */
      adoptOrphanScriptTasks();
      pruneScriptHistory();
      loadHistory();
      void (async () => {
        await adoptOrphanDeploys();
        await adoptOrphanTrainTasks();
      })();
      /* Research watcher: ticks every 2s watching training/eval state transitions; conclusions go to the event queue. Clear the timer on server shutdown - a vite config restart reruns configureServer in the same process and without cleanup watchers would stack. */
      const researchTimer = setInterval(() => void researchTick(), 2000);
      server.httpServer?.on('close', () => clearInterval(researchTimer));
      /* Runtime liveness probes for adopted training: every 5s (final-state flips do not need 2s agility), likewise preventing stacking */
      const trainAdoptTimer = setInterval(() => adoptTrainTick(), 5000);
      server.httpServer?.on('close', () => clearInterval(trainAdoptTimer));
      /* TTL fallback for unsaved script entries: every 6h (already run once at startup), likewise preventing stacking */
      const scriptPruneTimer = setInterval(pruneScriptHistory, 6 * 60 * 60 * 1000);
      server.httpServer?.on('close', () => clearInterval(scriptPruneTimer));
      /* Event wakeup tick: every 5s, consume pending events (research + script events) and hand them to the turn engine for a continuation turn. Turn execution lives entirely on the server - there is no longer a 'yield while the browser is present' branch; closing/refreshing the browser only affects watching (SSE), not execution. Exception: MS login token models cannot run headless without a key in models.json, so their events stay queued until the browser submits a turn. */
      const turnTimer = setInterval(() => {
        void (async () => {
          if (!engine) return;
          const handledConvs = new Set<string>();
          for (const session of loadResearch()) {
            if (!session.convId || !session.modelId) continue;
            if (!session.events?.length && !convEvents.get(session.convId)?.length) continue;
            if (engine.busyConv(session.convId)) continue;
            const sessionKey = convKeys.get(session.convId);
            /* Exhibition mode: the model may exist only as an MS default id behind the visitor's token (no models.json entry) or as a connection the visitor registered themselves, so that token is enough to run the turn */
            const m = resolveModel(session.modelId, sessionKey);
            if (!sessionKey && (!m?.baseUrl || !m?.apiKey)) continue; /* MS token models without a token: events stay queued */
            /* Taking events moves into prepare after the engine lock is acquired: in the race window between tick and page submit, events cannot be 'taken then dropped' (runWakeupTurn returning false = not taken, not run; events stay queued and retry next tick). */
            const accepted = engine.runWakeupTurn(session.convId, session.modelId, async () => {
              const researchEvents = session.events?.length ? await takeResearchEvents(session.id) : [];
              const scriptEvents = takeConvEvents(session.convId);
              if (!researchEvents.length && !scriptEvents.length) return '';
              console.log(`[turn] 唤醒 ${session.id}（${researchEvents.length} 研究事件 + ${scriptEvents.length} 脚本事件）`);
              return [
                ...(researchEvents.length ? [composeWakeupMessage(session, researchEvents)] : []),
                ...(scriptEvents.length ? [composeScriptWakeupMessage(scriptEvents)] : []),
              ].join('\n\n');
            }, sessionKey || undefined);
            if (accepted) handledConvs.add(session.convId);
          }
          /* Pending script events of non-research conversations (background scripts run by the model itself in a plain conversation): an event needs modelId to know which conversation to wake; old events without modelId stay queued. */
          for (const conv of [...convEvents.keys()]) {
            if (handledConvs.has(conv)) continue; /* Research loop already consumed them */
            const queue = convEvents.get(conv) ?? [];
            const model = queue.find((e) => e.modelId)?.modelId;
            if (!model) continue;
            if (engine.busy(conv, model)) continue;
            const convKey = convKeys.get(conv);
            const m = resolveModel(model, convKey);
            if (!convKey && (!m?.baseUrl || !m?.apiKey)) continue;
            /* Events are taken inside the engine lock (same as above: failing to acquire the lock = events not taken, zero loss) */
            engine.runWakeupTurn(conv, model, () => {
              const scriptEvents = takeConvEvents(conv);
              console.log(`[turn] 唤醒 ${conv}（${scriptEvents.length} 脚本事件）`);
              return Promise.resolve(composeScriptWakeupMessage(scriptEvents));
            }, convKey || undefined);
          }
        })();
      }, 5000);
      server.httpServer?.on('close', () => clearInterval(turnTimer));
      /* Troubleshooting discriminator (frontmost): every incoming /api request leaves one line - any request reaching the container is recorded, to adjudicate whether 'error reported but no server trace' failures belong to the browser/gateway layer (never arrived) or the middleware routing layer (arrived but handled elsewhere). */
      /* ModelScope Studio's FC ingress rejects DELETE/PATCH with 403 ("unauthorized method") before requests reach this server. The browser sends POST + x-http-method-override instead; restore the real method before logging/routing so every route stays unchanged. */
      server.middlewares.use((req, _res, next) => {
        const override = String(req.headers['x-http-method-override'] ?? '').trim().toUpperCase();
        if (req.method === 'POST' && (override === 'DELETE' || override === 'PATCH') && req.url?.startsWith('/api/')) {
          req.method = override;
        }
        next();
      });
      server.middlewares.use((req, _res, next) => {
        if (req.url?.startsWith('/api/')) {
          console.log(`[api-req] ${req.method} ${req.url}`);
        }
        next();
      });
      server.middlewares.use('/api/models', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          if (req.method === 'GET') {
            /* Probe each local deploy entry (GET baseUrl/models, 1.5s timeout, concurrent): registrations do not disappear right after a deploy stops/dies, so this turns 'registered but dead' into a visible state on the page. User-configured remote APIs are not probed - those services are the user's own responsibility and probing would misreport on network jitter. Failed probes do not delete the config: deletion rights stay with the delete button on the model page; dead deploys have startup adoption to clean up registrations. */
            const raw = loadModels();
            const models = await Promise.all(
              raw.map(async (m) => {
                if (m.note !== 'swift 部署') return mask(m);
                let alive = false;
                try {
                  const probe = await fetch(`${m.baseUrl.replace(/\/+$/, '')}/models`, {
                    signal: AbortSignal.timeout(1500),
                  });
                  alive = probe.ok;
                } catch {
                  /* Timeout / connection refused = unreachable */
                }
                return { ...mask(m), alive };
              }),
            );
            /* Exhibition mode: the visitor's own connections follow the machine-side ones, marked so the page can tell which are editable */
            const own = launchMode() === 'expo'
              ? (visitorModels.get(researchOwnerOf(visitorKey(req))) ?? []).map((m) => ({ ...mask(m), own: true }))
              : [];
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ models: [...models, ...own] }));
            return;
          }
          /* Exhibition mode: a visitor creates/edits/deletes their own connections (process memory, per credential); the machine-side file stays read-only, so writing or deleting a machine entry is still refused. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            const key = visitorKey(req);
            if (!key) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoTokenRequired') }));
              return;
            }
            const owner = researchOwnerOf(key);
            const mine = visitorModels.get(owner) ?? [];
            const machine = loadModels();
            if (req.method === 'POST') {
              const body = (await readJsonBody(req)) as StoredModel;
              const id = String(body.id ?? '').trim();
              if (!id || !body.baseUrl || !body.model) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvModelConnRequired') }));
                return;
              }
              if (machine.some((m) => m.id === id)) {
                res.statusCode = 409;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvModelIdTaken', { id }) }));
                return;
              }
              const prev = mine.find((m) => m.id === id);
              /* An empty or masked key keeps the stored value (no need to retype the key when editing); only known fields are stored, so UI flags from the page never reach the registry */
              const apiKey = body.apiKey && body.apiKey !== MASK ? body.apiKey : prev?.apiKey ?? '';
              const next: StoredModel = {
                id,
                baseUrl: String(body.baseUrl).trim(),
                model: String(body.model).trim(),
                apiKey,
                ...(body.adapterUri ? { adapterUri: String(body.adapterUri) } : {}),
                ...(body.note ? { note: String(body.note) } : {}),
              };
              visitorModels.set(owner, prev ? mine.map((m) => (m.id === id ? next : m)) : [...mine, next]);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ ok: true }));
              return;
            }
            const id = url.searchParams.get('id') ?? '';
            if (machine.some((m) => m.id === id)) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoNoModelConfigChange') }));
              return;
            }
            if (!mine.some((m) => m.id === id)) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown model' }));
              return;
            }
            visitorModels.set(owner, mine.filter((m) => m.id !== id));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'POST') {
            const body = (await readJsonBody(req)) as StoredModel;
            if (!body.id || !body.baseUrl || !body.model) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: tStatic('api.srvModelConnRequired') }));
              return;
            }
            const models = loadModels();
            const prev = models.find((m) => m.id === body.id);
            // An empty or masked key keeps the stored value (no need to retype the key when editing)
            const apiKey =
              body.apiKey && body.apiKey !== MASK ? body.apiKey : prev?.apiKey ?? '';
            const next: StoredModel = { ...body, apiKey };
            const idx = models.findIndex((m) => m.id === body.id);
            if (idx >= 0) models[idx] = next;
            else models.push(next);
            saveModels(models);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE') {
            const id = url.searchParams.get('id');
            /* Deleting a live deploy registration is forbidden: restart adoption (adoptOrphanDeploys) finds orphan processes only via deploy registrations in models.json - deleting the registration while the process is alive makes the deploy invisible on both the model and deploy pages after restart, holding a GPU forever. starting counts as alive (process already spawned). If the task table has no match, probe once more (same consequence for adoption misses / manual registrations); dead deploys that fail the probe are allowed to be deleted - that is exactly the cleanup path for stale registrations. */
            const entry = loadModels().find((m) => m.id === id);
            if (entry?.note === 'swift 部署') {
              let alive = [...deployTasks.values()].some(
                (t) => t.servedName === id && (t.status === 'running' || t.status === 'starting'),
              );
              if (!alive) {
                try {
                  const probe = await fetch(`${entry.baseUrl.replace(/\/+$/, '')}/models`, {
                    signal: AbortSignal.timeout(1500),
                  });
                  alive = probe.ok;
                } catch {
                  /* Timeout / connection refused = dead deployment, let it through */
                }
              }
              if (alive) {
                res.statusCode = 409;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({
                  error: tStatic('api.srvLiveDeployDelete'),
                }));
                return;
              }
            }
            saveModels(loadModels().filter((m) => m.id !== id));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** GPU list: GET /api/gpus (nvidia-smi probe; empty array when there is no driver / no GPU) */
      server.middlewares.use('/api/gpus', async (req, res) => {
        if (req.method !== 'GET') {
          res.statusCode = 405;
          res.end();
          return;
        }
        try {
          const gpus = await queryGpus();
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ gpus }));
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Runtime environment: GET /api/env (the agent's env_info tool). GPU list + swift version/install path + python interpreter - everything needed to plan GPU usage and sharding for training/deployment in one call, so the model does not probe one command at a time with nvidia-smi / python -c (each requiring approval). */
      server.middlewares.use('/api/env', async (req, res) => {
        if (req.method !== 'GET') {
          res.statusCode = 405;
          res.end();
          return;
        }
        try {
          const [gpus, swift, evalscope, benchmarks] = await Promise.all([
            queryGpus(),
            probeSwiftEnv(),
            probeEvalscope(),
            probeBenchmarks(),
          ]);
          res.setHeader('Content-Type', 'application/json');
          res.end(
            JSON.stringify({
              gpus,
              python: resolvePython(),
              swift,
              evalscope,
              /* evalscope benchmark registry: name -> subset domain (valid --eval_dataset names + optional subset_list values; null = probe unreachable) */
              benchmarks,
            }),
          );
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** External data directory registry: GET list / POST add (body: { path })/ DELETE ?path=. Registered directories live on the host machine; agent file tools have read-only access to them (for exploring raw data before writing preprocessing scripts). In demo mode host-side files are a shared surface: reads return empty, writes return 403. */
      server.middlewares.use('/api/data-roots', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          if (req.method === 'GET') {
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ roots: launchMode() === 'expo' ? [] : loadDataRoots() }));
            return;
          }
          if (req.method === 'POST') {
            if (launchMode() === 'expo') {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveConfig') }));
              return;
            }
            const body = (await readJsonBody(req)) as { path?: string };
            const raw = String(body.path ?? '').trim();
            if (!raw) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPathRequired') }));
              return;
            }
            const abs = resolve(raw);
            if (abs === sep) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvRootIsFsRoot') }));
              return;
            }
            if (!existsSync(abs) || !statSync(abs).isDirectory()) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPathNotFound', { path: abs }) }));
              return;
            }
            const roots = loadDataRoots();
            if (!roots.includes(abs)) saveDataRoots([...roots, abs]);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ roots: loadDataRoots() }));
            return;
          }
          if (req.method === 'DELETE') {
            const target = url.searchParams.get('path') ?? '';
            saveDataRoots(loadDataRoots().filter((r) => r !== target));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Deploy tasks: GET list / POST create / :id/log log / DELETE stop */
      server.middlewares.use('/api/deploy', async (req, res) => {
        try {

          /* Demo mode forbids execution: multiple users share the host machine; this feature spawns processes (GPU/interpreter) on the demo machine, and direct calls bypassing the frontend should not land either. Read-only list as usual. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoLocalTask') }));
            return;
          }
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const taskId = segs[0];

          if (req.method === 'GET' && !taskId) {
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first (same rule as the training list); falls back to startedAt */
            const tasks = [...deployTasks.values()].sort((a, b) =>
              (b.updatedAt ?? b.startedAt).localeCompare(a.updatedAt ?? a.startedAt),
            );
            res.end(JSON.stringify({ tasks: tasks.map(publicTask) }));
            return;
          }
          if (req.method === 'GET' && taskId && segs[1] === 'log') {
            const task = deployTasks.get(taskId);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown deploy task' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ lines: task.log }));
            return;
          }
          if (req.method === 'POST' && !taskId) {
            const body = await readJsonBody(req);
            const { id, model, engine, servedName, adapters, mergeLora } = startDeployTask(body);
            const port = Number(body.port) > 0 ? Number(body.port) : await pickFreePort(8100);
            /* Two GPU allocation modes: local GPU picks go into CUDA_VISIBLE_DEVICES; cluster mode only declares a GPU count (remote resources are scheduled by the cluster, no local CUDA restriction). The authoritative entry for the card count is --parallel_spec (the sampler DeviceGroup's ranks: dp replicas x tp x pp must equal the cards): Ray assigns that many GPUs to the sampler actor accordingly, and the engine's tensor parallelism is the tp axis of the same spec. Passing only --vllm_tensor_parallel_size does not work - it is merely an engine-level declaration and does not make Ray assign more GPUs; if the actor still gets one GPU, TP>1 is guaranteed to fail the assertion (visible devices 1 < local_world_size N). */
            const gpus = Array.isArray(body.gpus)
              ? [...new Set(body.gpus.map(Number).filter((n) => Number.isInteger(n) && n >= 0))].sort(
                  (a, b) => a - b,
                )
              : undefined;
            const gpuCount =
              !gpus?.length && Number.isInteger(body.gpuCount) && body.gpuCount > 0
                ? body.gpuCount
                : undefined;
            /* Ray cluster address (--ray_address): empty = per-task isolated cluster (RAY_TMPDIR isolation) */
            const rayAddress = String(body.rayAddress ?? '').trim() || undefined;
            /* Parallelism (abstract fields, mapped to real flags per engine; effective only when TP/PP > 1 or EP is true) */
            const parallelTp = Number.isInteger(body.tp) && body.tp > 1 ? body.tp : undefined;
            const parallelPp = Number.isInteger(body.pp) && body.pp > 1 ? body.pp : undefined;
            const parallelEp = body.ep === true;
            const nproc = gpus?.length ?? gpuCount ?? 0;
            /* GPU slot and disk guards: conflicts / low watermark are rejected at submit time (409), not left for post-mortem OOM debugging */
            const gpuConflict = gpuConflictError(gpus);
            if (gpuConflict) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: gpuConflict }));
              return;
            }
            const diskShort = diskGuardError();
            if (diskShort) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: diskShort }));
              return;
            }
            /* Extra arguments typed into 'will execute' (quoted values with spaces supported) */
            const extraArgs = splitExtraArgs(String(body.extraArgs ?? ''));
            const plugins = (Array.isArray(body.plugins) ? body.plugins : [])
              .map((p: unknown) => String(p ?? '').trim())
              .filter(Boolean);
            const task: DeployTask & { proc?: ChildProcess } = {
              id,
              servedName,
              model,
              engine,
              port,
              status: 'starting',
              startedAt: localStamp(),
              log: [],
              registered: false,
              ...(gpus?.length ? { gpus } : {}),
              ...(gpuCount ? { gpuCount } : {}),
              ...(rayAddress ? { rayAddress } : {}),
              ...(parallelTp ? { tp: parallelTp } : {}),
              ...(parallelPp ? { pp: parallelPp } : {}),
              ...(parallelEp ? { ep: true } : {}),
              ...(plugins.length ? { plugins } : {}),
              ...(adapters.length ? { adapters } : {}),
              ...(mergeLora ? { mergeLora: true } : {}),
              ...(extraArgs.length ? { extraArgs: String(body.extraArgs).trim() } : {}),
            };
            deployTasks.set(id, task);
            /* ms-swift names the public model after --served_model_name (or the model basename
               when absent) and rejects an adapter whose key equals that name ("Adapter names
               conflict with base models"). With adapter routing the public name therefore falls
               back to the base model's basename, while the served name stays on the adapter key;
               the gateway routes both ({model_name: adapter, base_model: public_name}), which is
               what the chat/compare flow expects. Merged deployments have no routing entries, so
               the served name keeps applying to the merged weights. */
            const publicName = adapters.length && !mergeLora ? model.split('/').filter(Boolean).pop()! : servedName;
            const spawnArgs = [
              '-m', 'swift.dev.cli.deploy',
              '--model', model,
              '--infer_backend', engine,
              '--served_model_name', publicName,
              /* Multiple adapters produce multiple values (HfArgumentParser nargs); name=path syntax is parsed uniformly by the config layer */
              ...(adapters.length ? ['--adapters', ...adapters] : []),
              /* Merge a single adapter into the weights: merged at startup, requests skip adapter routing */
              ...(mergeLora ? ['--merge_lora', 'true'] : []),
              '--port', String(port),
              /* Card count and engine width form one layout (same rule as deploySpecFlags in src/api/deploy.ts): dp is the replica count, tp/pp the width of one engine worker, replicas x width = cards */
              ...(nproc > 1
                ? [
                    '--parallel_spec',
                    `dp${nproc / ((parallelTp ?? 1) * (parallelPp ?? 1))}${parallelTp ? `tp${parallelTp}` : ''}${parallelPp ? `pp${parallelPp}` : ''}`,
                  ]
                : []),
              /* An explicit address connects to an existing cluster; empty isolates a per-task cluster via RAY_TMPDIR */
              ...(rayAddress ? ['--ray_address', rayAddress] : []),
              /* Parallelism mapped per engine (same source as the frontend parallelFlags): emitted only when TP/PP > 1 or EP is enabled */
              ...(parallelTp ? [engine === 'vllm' ? '--vllm_tensor_parallel_size' : '--sglang_tp_size', String(parallelTp)] : []),
              ...(parallelPp ? [engine === 'vllm' ? '--vllm_pipeline_parallel_size' : '--sglang_pp_size', String(parallelPp)] : []),
              ...(parallelEp ? [engine === 'vllm' ? '--vllm_enable_expert_parallel' : '--sglang_enable_ep_moe', 'true'] : []),
              ...(plugins.length ? ['--external_plugins', ...plugins] : []),
              ...extraArgs,
            ];
            const proc = spawn(resolvePython(), spawnArgs, {
              cwd: taskCwd(),
              env: {
                ...spawnEnv(),
                USE_SWIFT_V5: '1',
                /* Real-time logs: Python fully buffers pipe output; without this the deploy log is only visible all at once after the process exits */
                PYTHONUNBUFFERED: '1',
                /* Isolated Ray cluster (see rayTmpDir); not set when an address is explicit - ray.init(address=...) attaches to the target cluster directly (including auto connecting to the local default cluster; RAY_TMPDIR isolation makes auto miss /tmp/ray's current_cluster); only an empty value isolates a per-task cluster. */
                ...(rayAddress ? {} : { RAY_TMPDIR: rayTmpDir(id) }),
                ...(gpus?.length ? { CUDA_VISIBLE_DEVICES: gpus.join(',') } : {}),
              },
              stdio: ['ignore', 'pipe', 'pipe'],
            });
            task.proc = proc;
            task.pid = proc.pid;
            pushLog(
              task,
              `$ ${gpus?.length ? `CUDA_VISIBLE_DEVICES=${gpus.join(',')} ` : ''}${resolvePython()} ${spawnArgs.join(' ')}`,
            );
            const onChunk = (buf: Buffer) => buf.toString('utf-8').split('\n').filter(Boolean).forEach((l) => pushLog(task, l));
            proc.stdout?.on('data', onChunk);
            proc.stderr?.on('data', onChunk);
            /* A spawn failure (e.g. a stale interpreter path) emits only error + close, not exit - the other four executors have this; without it on deploy the error becomes an uncaught exception that crashes the dev server and kills supervision of all running tasks with it. */
            proc.on('error', (e) => {
              pushLog(task, errMsg(`[TrainBench] deploy spawn 失败: ${e}`, `[TrainBench] deploy spawn failed: ${e}`));
              task.status = 'failed';
              const { proc: _p, log: _l, ...snap } = task;
              recordHistory('deploy', snap as Record<string, unknown>);
            });
            proc.on('exit', (code) => {
              if (task.status === 'starting' || task.status === 'running') {
                /* Success/failure depends only on the exit code: a deploy that was ready once and exited with failure is a failure, not 'stopped'; user-initiated stops go through DELETE, which sets the state to stopped first and never reaches this branch */
                task.status = code === 0 ? 'stopped' : 'failed';
                task.updatedAt = touchStamp();
                if (code !== 0) pushLog(task, `[TrainBench] deploy process exited with code ${code}`);
              }
              unregisterDeployedModel(task);
              /* Process dead: its in-process Ray cluster (RAY_TMPDIR) dies with it; clean up the session leftovers (small /tmp disk, accumulates across deploys and can fill up) */
              try {
                rmSync(rayTmpDir(task.id), { recursive: true, force: true });
              } catch {
                /* best effort */
              }
              const { proc: _proc, log: _log, ...deploySnapshot } = task;
              recordHistory('deploy', deploySnapshot as Record<string, unknown>);
            });
            void waitUntilReady(task);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id }));
            return;
          }
          /* Rename: only changes the display name in TrainBench, never touches the task itself or the registration */
          if (req.method === 'PATCH' && taskId) {
            const task = deployTasks.get(taskId);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown deploy task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { name?: string };
            const name = String(body.name ?? '').trim();
            if (!name) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'name is required' }));
              return;
            }
            task.name = name;
            task.updatedAt = touchStamp();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && taskId) {
            /* purge=1: really remove the record — task table entry + history index entry (list page delete button; plain DELETE stays the stop operation). Idempotent on unknown ids; refused while starting/running (stop first, otherwise the record would outlive its process supervision). A deployment leaves no artifact directory: stopping already removed the models.json registration, so removing the record cleans up everything there is. */
            if (new URL(req.url, 'http://local').searchParams.get('purge') === '1') {
              const task = deployTasks.get(taskId);
              if (task && (task.status === 'starting' || task.status === 'running')) {
                res.statusCode = 409;
                res.end(JSON.stringify({ error: errMsg('任务仍在运行，请先停止再删除记录', 'Task is still running - stop it before deleting the record') }));
                return;
              }
              if (task) deployTasks.delete(taskId);
              removeHistory('deploy', taskId);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ ok: true }));
              return;
            }
            const task = deployTasks.get(taskId);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown deploy task' }));
              return;
            }
            if (task.status === 'starting' || task.status === 'running') {
              /* Mark stopped BEFORE kill: the exit callback judges a task whose state is still live by exit code (non-zero = failed), so the flip must land first -- same convention as the train/script stop paths. A normal task has a child-process handle; a restart-adopted orphan has no handle, only the recorded pid - finish it up actively after kill. */
              task.status = 'stopped';
              task.updatedAt = touchStamp();
              pushLog(task, errMsg('[TrainBench] 用户停止部署', '[TrainBench] Deploy stopped by user'));
              if (task.proc) {
                task.proc.kill('SIGTERM');
              } else if (task.pid) {
                try {
                  process.kill(task.pid, 'SIGTERM');
                } catch {
                  /* Process already gone: finalized above */
                }
              }
              unregisterDeployedModel(task);
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Eval tasks: GET list / GET datasets dataset registry / :id/log log / POST create (body: { modelId, items: [{dataset, limit?}] })/ DELETE :id stop. 'datasets' goes through segs[0] and does not conflict with task ids (eval-* prefix). */
      server.middlewares.use('/api/eval', async (req, res) => {
        try {

          /* Eval allowed in demo mode: api mode (--eval_url pointing to a deploy instance) only sends requests from a local process to compute metrics - no model loading, no GPU usage, in line with the demo machine's light-load principle; candidate models under test are only swift deploy entries in models.json (pre-deployed by the admin). */
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'GET' && seg0 === 'datasets') {
            const datasets = await listEvalDatasets();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ datasets }));
            return;
          }
          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first (same rule as the training list); falls back to startedAt */
            const tasks = [...evalTasks.values()]
              .filter((t) => taskOwnedBy(req, t.owner))
              .sort((a, b) => (b.updatedAt ?? b.startedAt).localeCompare(a.updatedAt ?? a.startedAt));
            res.end(JSON.stringify({ tasks: tasks.map(publicEvalTask) }));
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'log') {
            const task = evalTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ lines: task.log }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            /* Two mutually exclusive forms: api mode (modelId from models.json) or local direct eval (local: { model, adapters?, gpus? } - base + checkpoint evaluated directly). The local form is for the Research watcher and the agent, and is also allowed when manually filled on the eval page. */
            /* Gateway form: the caller names the OpenAI-compatible endpoint and optionally a twinkle:// LoRA adapter; the credential comes from the body or the visitor's header. No models.json entry is involved, so a visitor can score their own remote checkpoint with their own token. */
            const remoteBody =
              body.remote && typeof body.remote === 'object' && !Array.isArray(body.remote) ? body.remote : null;
            const localBody =
              body.local && typeof body.local === 'object' && !Array.isArray(body.local) ? body.local : null;
            const local = localBody
              ? {
                  model: String(localBody.model ?? '').trim(),
                  adapters: (Array.isArray(localBody.adapters) ? localBody.adapters : [])
                    .map((a: unknown) => String(a ?? '').trim())
                    .filter(Boolean),
                  gpus: (Array.isArray(localBody.gpus) ? localBody.gpus : [])
                    .map((g: unknown) => Number(g))
                    .filter((g: number) => Number.isInteger(g) && g >= 0),
                }
              : undefined;
            if (local && !local.model) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvLocalEvalNeedsBase') }));
              return;
            }
            /* Exhibition mode: a local direct eval would occupy this machine's GPUs */
            if (launchMode() === 'expo' && local) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoNoLocalEval') }));
              return;
            }
            const remote = remoteBody
              ? {
                  baseUrl: String(remoteBody.baseUrl ?? '').trim().replace(/\/+$/, ''),
                  apiKey: String(remoteBody.apiKey ?? '').trim() || visitorKey(req),
                  model: String(remoteBody.model ?? '').trim(),
                  adapterUri: String(remoteBody.adapterUri ?? '').trim(),
                }
              : undefined;
            if (remote && (!remote.baseUrl || !remote.model)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvRemoteEvalNeedsTarget') }));
              return;
            }
            const config = local || remote ? undefined : resolveModel(String(body.modelId), visitorKey(req));
            if (!local && !remote && !config) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvModelNotRegistered', { id: body.modelId }) }));
              return;
            }
            const items = (Array.isArray(body.items) ? body.items : [])
              .map((it: { dataset?: unknown; limit?: unknown }) => ({
                dataset: String(it?.dataset ?? ''),
                limit: Number.isInteger(it?.limit) && (it?.limit as number) > 0 ? (it?.limit as number) : undefined,
              }))
              .filter((it: EvalItem) => it.dataset);
            const extraArgs = String(body.extraArgs ?? '').trim() || undefined;
            const plugins = (Array.isArray(body.plugins) ? body.plugins : [])
              .map((p: unknown) => String(p ?? '').trim())
              .filter(Boolean);
            if (!items.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNoDatasetSelected') }));
              return;
            }
                        /* Local direct eval is a GPU-occupying job (api mode hits a remote endpoint): it goes through the same GPU slot/disk guard as training/export/deploy, so manual submits cannot collide with a running training. */
            const evalGuardErr = gpuConflictError(local?.gpus) ?? diskGuardError();
            if (evalGuardErr) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: evalGuardErr }));
              return;
            }
            const id = `eval-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
            const dir = join(swiftHome(), 'eval', id);
            mkdirSync(dir, { recursive: true });
            const task: EvalTask = {
              id,
              modelId: local ? `local:${local.model}` : remote ? `remote:${remote.model}` : config!.id,
              model: local ? local.model : remote ? remote.model : config!.model,
              baseUrl: local ? '' : remote ? twinkleOpenAiBase(remote.baseUrl) : config!.baseUrl.replace(/\/+$/, ''),
              items,
              current: 0,
              status: 'starting',
              startedAt: localStamp(),
              log: [],
              outputDir: join(dir, 'output'),
              resultJsonl: join(dir, 'results.jsonl'),
              ...(local ? { local } : {}),
              ...(remote
                ? {
                    remote: {
                      baseUrl: remote.baseUrl,
                      apiKey: remote.apiKey,
                      model: remote.model,
                      ...(remote.adapterUri ? { adapterUri: remote.adapterUri } : {}),
                    },
                  }
                : {}),
              owner: researchOwnerOf(visitorKey(req)),
              ...(plugins.length ? { plugins } : {}),
              ...(extraArgs ? { extraArgs } : {}),
            };
            evalTasks.set(id, task);
            void runEvalChain(task);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id }));
            return;
          }
          /* Rename: only changes the display name in TrainBench, never touches the task itself or the result files */
          if (req.method === 'PATCH' && seg0) {
            const task = evalTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { name?: string };
            const name = String(body.name ?? '').trim();
            if (!name) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'name is required' }));
              return;
            }
            task.name = name;
            task.updatedAt = touchStamp();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            /* purge=1: really remove the record — task table entry + history index entry (list page delete button; plain DELETE stays the stop operation). Idempotent on unknown ids; refused while starting/running (stop first, otherwise the record would outlive its supervision). Result files under the run directory stay on disk: deleting the record is not deleting the artifacts. */
            if (new URL(req.url, 'http://local').searchParams.get('purge') === '1') {
              const task = evalTasks.get(seg0);
              /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
              if (task && !taskOwnedBy(req, task.owner)) {
                res.statusCode = 404;
                res.end(JSON.stringify({ error: 'unknown eval task' }));
                return;
              }
              if (task && (task.status === 'starting' || task.status === 'running')) {
                res.statusCode = 409;
                res.end(JSON.stringify({ error: errMsg('任务仍在运行，请先停止再删除记录', 'Task is still running - stop it before deleting the record') }));
                return;
              }
              if (task) evalTasks.delete(seg0);
              removeHistory('eval', seg0);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ ok: true }));
              return;
            }
            const task = evalTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown eval task' }));
              return;
            }
            /* A task already in a final state has no process to stop; do not rewrite the final state (otherwise done would become stopped) */
            if (task.status === 'starting' || task.status === 'running') {
              task.status = 'stopped';
              task.proc?.kill('SIGTERM');
              pushEvalLog(task, errMsg('[TrainBench] 用户停止评测', '[TrainBench] Eval stopped by user'));
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Export tasks: GET list / :id/log log / POST create (body: see startExport params)/ PATCH :id rename / DELETE :id stop. Export is a bounded job with no starting state. */
      server.middlewares.use('/api/export', async (req, res) => {
        try {

          /* Demo mode forbids execution: multiple users share the host machine; this feature spawns processes (GPU/interpreter) on the demo machine, and direct calls bypassing the frontend should not land either. Read-only list as usual. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoLocalTask') }));
            return;
          }
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first (same rule as the training list); falls back to startedAt */
            const tasks = [...exportTasks.values()].sort((a, b) =>
              (b.updatedAt ?? b.startedAt).localeCompare(a.updatedAt ?? a.startedAt),
            );
            res.end(JSON.stringify({ tasks: tasks.map(publicExportTask) }));
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'log') {
            const task = exportTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown export task' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ lines: task.log }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            const model = String(body.model ?? '').trim();
            const adapters = String(body.adapters ?? '').trim() || undefined;
            const mergeLora = Boolean(body.mergeLora);
            const quantMethod =
              body.quantMethod === 'awq' || body.quantMethod === 'gptq' || body.quantMethod === 'bnb'
                ? body.quantMethod
                : undefined;
            const calibDataset = String(body.calibDataset ?? '').trim() || undefined;
            const pushToHub = Boolean(body.pushToHub);
            const hubModelId = String(body.hubModelId ?? '').trim() || undefined;
            const gpus = (Array.isArray(body.gpus) ? body.gpus : [])
              .map((g: unknown) => Number(g))
              .filter((g: number) => Number.isInteger(g) && g >= 0);
            const plugins = (Array.isArray(body.plugins) ? body.plugins : [])
              .map((p: unknown) => String(p ?? '').trim())
              .filter(Boolean);
            const extraArgs = String(body.extraArgs ?? '').trim() || undefined;
            /* GPU slot and disk guards: export loads a model and is a heavy job like training */
            const guardErr = gpuConflictError(gpus) ?? diskGuardError();
            if (guardErr) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: guardErr }));
              return;
            }
            /* Same early failures as the CLI's _validate_export, keeping errors at submit time */
            if (!model) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvBaseModelRequired') }));
              return;
            }
            if (!mergeLora && !quantMethod && !pushToHub) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNoExportOpSelected') }));
              return;
            }
            if (mergeLora && !adapters) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvMergeNeedsAdapter') }));
              return;
            }
            if ((quantMethod === 'awq' || quantMethod === 'gptq') && !calibDataset) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvQuantNeedsDataset', { method: quantMethod }) }));
              return;
            }
            if (pushToHub && !hubModelId) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPushNeedsHubId') }));
              return;
            }
            const id = `export-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
            const task: ExportTask = {
              id,
              model,
              ...(adapters ? { adapters } : {}),
              mergeLora,
              ...(quantMethod ? { quantMethod, ...(calibDataset ? { calibDataset } : {}) } : {}),
              pushToHub,
              ...(hubModelId ? { hubModelId } : {}),
              ...(gpus.length ? { gpus } : {}),
              ...(plugins.length ? { plugins } : {}),
              ...(extraArgs ? { extraArgs } : {}),
              outputDir: join(swiftHome(), 'export', id, 'output'),
              status: 'running',
              startedAt: localStamp(),
              log: [],
            };
            exportTasks.set(id, task);
            runExportTask(task);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id }));
            return;
          }
          /* Rename: only changes the display name in TrainBench, never touches the task itself or the artifacts */
          if (req.method === 'PATCH' && seg0) {
            const task = exportTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown export task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { name?: string };
            const name = String(body.name ?? '').trim();
            if (!name) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'name is required' }));
              return;
            }
            task.name = name;
            task.updatedAt = touchStamp();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            /* purge=1: really remove the record — task table entry + history index entry (list page delete button; plain DELETE stays the stop operation). Idempotent on unknown ids; refused while running (stop first). Exported weight directories stay on disk: deleting the record is not deleting the artifacts. */
            if (new URL(req.url, 'http://local').searchParams.get('purge') === '1') {
              const task = exportTasks.get(seg0);
              if (task && task.status === 'running') {
                res.statusCode = 409;
                res.end(JSON.stringify({ error: errMsg('任务仍在运行，请先停止再删除记录', 'Task is still running - stop it before deleting the record') }));
                return;
              }
              if (task) exportTasks.delete(seg0);
              removeHistory('export', seg0);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ ok: true }));
              return;
            }
            const task = exportTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown export task' }));
              return;
            }
            if (task.status === 'running') {
              task.status = 'stopped';
              task.proc?.kill('SIGTERM');
              pushExportLog(task, errMsg('[TrainBench] 用户停止导出', '[TrainBench] Export stopped by user'));
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Candidate list: data source of the searchable dropdown on the create page. Source of truth is swift's model/dataset registries (MODEL_MAPPING / DATASET_MAPPING), probed once then cached - new swift models appear automatically after a TrainBench restart, no frontend changes needed. */
      server.middlewares.use('/api/catalog', async (_req, res) => {
        try {
          const catalog = await listCatalog();
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify(catalog));
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Local training ckpt list (extra source of create-page model dropdown candidates): scanned live, not cached - ckpts appear and disappear with training and cleanup, so deleted ones drop from the dropdown. See scanLocalCheckpoints. */
      server.middlewares.use('/api/ckpt-catalog', (_req, res) => {
        try {
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ checkpoints: scanLocalCheckpoints() }));
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Skill list: GET /api/skills list / GET /api/skills/doc?skill=&file= attached document body. The home page injects each skill's SKILL.md into the system context (attached files are only listed, not injected - a skill is itself a progressively-disclosed structure); the model fetches deep docs on demand with the read_skill tool, otherwise the listing would dangle physically unreachable and the model would rummage through the workspace with read_file/shell. No path prefix collisions; the registration location is not a security boundary. */
      server.middlewares.use('/api/skills', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          if (req.method === 'GET' && segs[0] === 'doc') {
            const offset = Number(url.searchParams.get('offset'));
            const limit = Number(url.searchParams.get('limit'));
            const doc = readSkillDocFile(
              url.searchParams.get('skill') ?? '',
              url.searchParams.get('file') ?? '',
              Number.isInteger(offset) && offset > 0 ? offset : undefined,
              Number.isInteger(limit) && limit > 0 ? limit : undefined,
            );
            if (doc === null) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvSkillDocMissing') }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(doc));
            return;
          }
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ skills: listSkills() }));
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Launch mode: GET /api/mode -> { mode, serverBaseUrl, locale }. The frontend reads it once at boot to decide the demo form,
         to prefill the settings page's twinkle-server address with the deployment default (TRAINBENCH_SERVER_BASE_URL, '' when unset), and to seed the UI language default (TRAINBENCH_LANGUAGE). Note the mount path is a string prefix of /api/models ('mode' + 'ls'), so it must be registered after /api/models - all branches there terminate the response, so the ordering here does not intercept. */
      server.middlewares.use('/api/mode', (_req, res) => {
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify({ mode: launchMode(), serverBaseUrl: serverBaseEnv(), locale: launchLocale() }));
      });

      /* Hub source and lock state: GET /api/hub -> { hub, locked }. locked = TRAINBENCH_HUB was set at startup - integrated deployments pin the hub in the environment, and the settings page disables the toggle accordingly (changes would be overridden by env; better to state it than let the user edit in vain). */
      server.middlewares.use('/api/hub', (_req, res) => {
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify({ hub: hubMode(), locked: hubEnvLocked() }));
      });

      /* Remote listings: LoRAs are visitor-scoped, so they always use the visitor's x-swift-api-key header when present. Model capabilities are server-wide: if a visitor token is rejected by the machine-configured endpoint, retry with the machine-side server key. A visitor-selected endpoint only ever receives the visitor's token. Endpoint: query base (honored only with a header token) > settings serverBaseUrl > TRAINBENCH_SERVER_BASE_URL > hub default. 400 without a credential, 502 on an upstream error. */
      const remoteListing = (
        load: (endpoint: { baseUrl: string; apiKey: string }) => Promise<Record<string, unknown>>,
        opts: { fallbackMachineServerKey?: boolean } = {},
      ) =>
        async (req: { headers: Record<string, string | string[] | undefined>; url?: string }, res: ServerResponse) => {
          res.setHeader('Content-Type', 'application/json');
          try {
            /* '***' is the display mask, never a credential */
            const headerKey = String(req.headers['x-swift-api-key'] ?? '').trim();
            const visitorKey = headerKey === MASK ? '' : headerKey;
            const callerBase = visitorKey ? (new URL(req.url ?? '', 'http://localhost').searchParams.get('base') ?? '').trim() : '';
            const saved = loadTrainbenchSettings();
            const machineServerKey = String(saved.serverApiKey ?? '').trim();
            const machineBase = String(saved.serverBaseUrl ?? '').trim() || serverBaseEnv() || twinkleDefaultBase();
            const machineEndpoint = launchMode() === 'expo' || !callerBase || twinkleApiBase(callerBase) === twinkleApiBase(machineBase);
            /* Capabilities are read-only and not visitor-scoped. Keep visitor auth first; only an
               auth failure on the machine endpoint may retry with the dedicated server key. Never send
               that key to a caller-chosen host. LoRA listings never take this fallback. */
            const canFallback = opts.fallbackMachineServerKey && !!visitorKey && !!machineServerKey
              && machineServerKey !== MASK && machineEndpoint;
            const endpoint = effectiveRemoteEndpoint({ params: { mode: 'remote', server_base_url: callerBase, server_api_key: visitorKey } });
            if (!endpoint?.apiKey) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'no credential: send x-swift-api-key or configure an MS token' }));
              return;
            }
            let value: Record<string, unknown>;
            try {
              value = await load(endpoint);
            } catch (e) {
              if (!canFallback || !/\b(401|403)\b/.test(String(e))) throw e;
              value = await load({ ...endpoint, apiKey: machineServerKey });
            }
            res.end(JSON.stringify({ baseUrl: endpoint.baseUrl, ...value }));
          } catch (e) {
            res.statusCode = 502;
            res.end(JSON.stringify({ error: String(e instanceof Error ? e.message : e) }));
          }
        };

      /* Trainable models: GET /api/remote-models -> { models, baseUrl } */
      server.middlewares.use('/api/remote-models', remoteListing(async (ep) => ({
        models: await fetchRemoteModels(ep.baseUrl, ep.apiKey),
      }), { fallbackMachineServerKey: true }));

      /* LoRA checkpoints of the visitor's remote runs: GET /api/remote-loras -> { loras, baseUrl } */
      server.middlewares.use('/api/remote-loras', remoteListing(async (ep) => ({
        loras: await fetchRemoteLoras(ep.baseUrl, ep.apiKey),
      })));

      /* Home page default models: GET /api/ms-models -> { models, default }. Only the candidates that answer a real chat request are listed; that probe needs a token - the visitor's x-swift-api-key header (expo), else the machine-side one (normal mode). Returns an empty list when dolphin is unreachable. */
      server.middlewares.use('/api/ms-models', async (req, res) => {
        try {
          res.setHeader('Content-Type', 'application/json');
          /* '***' is the display mask, never a credential */
          const headerKey = String(req.headers['x-swift-api-key'] ?? '').trim();
          const apiKey = (headerKey !== MASK ? headerKey : '') || String(loadTrainbenchSettings().msToken ?? '').trim();
          res.end(JSON.stringify(await listMsDefaultModels(apiKey)));
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });


      /* Global preferences: GET reads all / POST writes all (~/.trainbench/trainbench-settings.json). Whole-object semantics is simplest - the frontend holds the entire state and POSTs it all even for one field; no concurrent writers, no partial updates needed. No path prefix collisions (no other /api/settings* endpoints). */
      server.middlewares.use('/api/settings', async (req, res) => {
        try {
          if (req.method === 'GET') {
            res.setHeader('Content-Type', 'application/json');
            /* Demo mode returns an empty object (= frontend all defaults): trainbench-settings.json is a shared host-side file; reading it would bring other users'/historical configs into demo sessions, and writing it would overwrite others. In demo mode the frontend keeps all changes in browser session memory. */
            /* Credentials never echo back: GET masks them (MASK when set), so the real value
               never reaches the browser, DOM or any recording surface. */
            const s = loadTrainbenchSettings();
            res.end(JSON.stringify(launchMode() === 'expo' ? {} : {
              ...s,
              msToken: s.msToken ? MASK : '',
              hfToken: s.hfToken ? MASK : '',
              serverApiKey: s.serverApiKey ? MASK : (s.serverApiKey ?? null),
            }));
            return;
          }
          if (req.method === 'POST') {
            if (launchMode() === 'expo') {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveConfig') }));
              return;
            }
            const body = await readJsonBody(req);
            if (!body || typeof body !== 'object' || Array.isArray(body)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'settings body must be an object' }));
              return;
            }
            /* Empty or masked credential fields keep the stored file value (same convention
               as models.json keys); env-injected values are never persisted. */
            const next = { ...(body as Record<string, unknown>) };
            const stored = readSettingsFile();
            for (const k of ['msToken', 'hfToken', 'serverApiKey']) {
              /* false = the user cleared the field on purpose */
              if (next[k] === false) {
                delete next[k];
                continue;
              }
              const v = String(next[k] ?? '').trim();
              if (v === '' || v === MASK) {
                const old = String(stored[k] ?? '').trim();
                if (old) next[k] = old; else delete next[k];
              }
            }
            saveTrainbenchSettings(next);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Plugin registry: GET list / POST upsert (body: { id?, source, tags?, note? })/ DELETE :id. Dispatched by remaining segments inside a single middleware (aligned with eval/export, avoiding prefix collisions). */
      server.middlewares.use('/api/plugins', async (req, res) => {
        try {

          /* Demo mode forbids writes: this host-side file is a shared surface for multiple users; any write would leak into someone else's session. The list is still readable (read-only display); create/update return 403. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveConfig') }));
            return;
          }
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            /* Registered entries + workspace plugins/ scan (agent output); same-name entries are not overwritten */
            res.end(JSON.stringify({ plugins: [...loadPlugins(), ...workspacePlugins()] }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            const source = String(body.source ?? '').trim();
            if (!source) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'source is required' }));
              return;
            }
            const id = String(body.id ?? '').trim() || source;
            const tags = (Array.isArray(body.tags) ? body.tags : []).map((t: unknown) => String(t).trim()).filter(Boolean);
            const note = String(body.note ?? '').trim() || undefined;
            savePlugins([...loadPlugins().filter((p) => p.id !== id), { id, source, tags, ...(note ? { note } : {}) }]);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            savePlugins(loadPlugins().filter((p) => p.id !== seg0));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Hot-restart lifecycle: a vite config restart restarts in the same process (node does not exit, child stdin never EOFs); the two registries are module-level and cleared by the close hook below - old session processes, if not cleaned up, are forgotten by the emptied registries and keep holding GPUs while prewarm starts another copy (multiple GPU-holding copies of one experiment). On server close (hot restart / full exit) send release to every session in the registries so the processes wind down themselves; SIGKILL fallback after 10s (ray actors share the driver's fate - when the driver dies the raylet reclaims them). Full-process kills do not rely on this hook: stdin EOF makes session.py exit on its own via _release + twinkle.shutdown. */
      server.httpServer?.on('close', () => {
        for (const s of workflowSessions.values()) {
          const proc = s.proc;
          if (!proc || proc.exitCode !== null || proc.killed) continue;
          sendSessionCommand(s, { op: 'release' });
          const timer = setTimeout(() => {
            if (proc.exitCode === null && !proc.killed) proc.kill('SIGKILL');
          }, 10_000);
          proc.on('close', () => clearTimeout(timer));
        }
        workflowSessions.clear();
        workflowKeys.clear();
      });

      /* Idle cap of prewarmed sessions (WORKFLOW_PREWARM_IDLE_MS): sessions that were only spawned and never received a run hold nothing but their declared GPUs and are released on idle timeout - glancing at the experiment page no longer leaves resident processes. Sessions that have run keep resident resources by design (same-key reuse, explicit release) and are not reclaimed. 'queued' = a run submission holds the session; 'releasing' = already exiting. After release, clicking run on the same key cold-starts again via ensureSession. */
      const workflowReapTimer = setInterval(() => {
        const now = Date.now();
        for (const s of workflowSessions.values()) {
          if (!isIdlePrewarm(s)) continue;
          if (now - s.createdAtMs < WORKFLOW_PREWARM_IDLE_MS) continue;
          releasePrewarm(s, errMsg(`空闲超过 ${Math.round(WORKFLOW_PREWARM_IDLE_MS / 60000)} 分钟未运行`, `idle for over ${Math.round(WORKFLOW_PREWARM_IDLE_MS / 60000)} minutes without a run`));
        }
      }, WORKFLOW_REAP_INTERVAL_MS);
      server.httpServer?.on('close', () => clearInterval(workflowReapTimer));

      /* Prepare auth before session reuse as well as cold start: run submits an update declaration,
         so a machine-endpoint graph must keep the key empty even when prewarm already booted the child. */
      function prepareWorkflowRemoteAuth(graph: { resource?: any }): Record<string, string> {
        if (graph.resource?.mode !== 'remote') return {};
        const rawDeclKey = String(graph.resource?.server_api_key ?? '').trim();
        const declKey = rawDeclKey === MASK ? '' : rawDeclKey;
        const pref = remoteEndpointPref();
        const prefKey = pref.apiKey.trim();
        const configuredBase = pref.baseUrl || twinkleDefaultBase();
        const endpoint = String(graph.resource?.server_url ?? '').trim() || configuredBase;
        const machineKey = machineServerKeyFor(endpoint);
        const msToken = String(loadTrainbenchSettings().msToken ?? '').trim();
        const useMachineKey = !!machineKey
          && (launchMode() === 'expo' || !declKey || declKey === msToken);
        /* Expo declarations carry the visitor token, and normal-mode forms may auto-inject the MS
           token. Neither authenticates to a machine-configured private gateway. Substitute the
           dedicated machine key only for that exact endpoint, pass it through the child environment,
           and keep it out of graph.json. A visitor-selected host never receives that key. */
        if ((useMachineKey || rawDeclKey === MASK) && graph.resource) graph.resource.server_api_key = '';
        const configuredEndpoint = twinkleApiBase(endpoint) === twinkleApiBase(configuredBase);
        const authKey = useMachineKey ? machineKey : declKey || (configuredEndpoint ? prefKey : '');
        /* An explicit declaration key is read from graph.json. Otherwise set the child token
           explicitly, including an empty value, so a custom endpoint cannot inherit a machine token
           from the parent environment. */
        return useMachineKey || !declKey ? { TWINKLE_SERVER_TOKEN: authKey } : {};
      }

      /* Only start/reuse the process; the call site acquires the busy lock before sending update/run. GPU allocation is part of the declared resource section: the session reads it from graph.json itself (CUDA_VISIBLE_DEVICES set inside the child for local GPU picks; ray.init(address) in cluster mode); the middleware sets up no separate GPU-pick channel. */
      function ensureSession(
        key: string,
        graph: { nodes: any[]; edges: any[]; resource?: any },
        remoteAuthEnv: Record<string, string> = prepareWorkflowRemoteAuth(graph),
      ): WorkflowSession {
        const existing = workflowKeys.get(key);
        const live = existing ? workflowSessions.get(existing) : undefined;
        if (live && workflowSessionAlive(live)) {
          return live;
        }
        /* Orchestration session reuse task guard: when the graph's resource section declares local GPU picks (resource.cards, an array of numbers; see the resource declaration keys in swift/dev/webui/graph.py), check GPU slot conflicts; a new session that will run training/export nodes also needs the disk watermark check. Errors are returned to the submitter by the outer route's catch (fail loudly with actionable text). */
        const declaredGpus = declaredCards(graph?.resource);
        const guardErr = gpuConflictError(declaredGpus) ?? diskGuardError();
        if (guardErr) throw new Error(guardErr);
        const id = `wf-s-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
        const dir = join(workspaceRoot(), 'workflow-sessions', key || id);
        mkdirSync(dir, { recursive: true });
        writeFileSync(join(dir, 'graph.json'), JSON.stringify(graph, null, 2), 'utf-8');
        const session: WorkflowSession = {
          id, key, dir, state: 'idle',
          startedAt: localStamp(),
          createdAtMs: Date.now(),
          log: [], events: [], nodesDone: [], nodesRunning: [], nodesFailed: [],
          activeNodes: [], activeEdges: [], usedEdges: [], seq: 0,
          resource: graph.resource,
          secretOnDisk: !!graph.resource?.server_api_key,
        };
        const proc = spawn(resolvePython(), ['-m', 'swift.dev.webui.session', join(dir, 'graph.json')], {
          cwd: dir,
          env: {
            /* Same environment source as the other executors: the chosen interpreter's bin goes first on PATH (spawnEnv) */
            ...spawnEnv(),
            USE_SWIFT_V5: '1',
            ...remoteAuthEnv,
          },
          stdio: ['pipe', 'pipe', 'pipe'],
        });
        session.proc = proc;
        workflowSessions.set(id, session);
        if (key) workflowKeys.set(key, id);
        /* The decoders preserve UTF-8 bytes across chunks; the two streams buffer incomplete lines separately. */
        for (const stream of [proc.stdout, proc.stderr]) {
          const decoder = new StringDecoder('utf8');
          let pending = '';
          const consume = (text: string) => {
            pending += text;
            const lines = pending.split('\n');
            pending = lines.pop() ?? '';
            lines.forEach((line) => line && handleSessionLine(session, line));
          };
          stream?.on('data', (buf: Buffer) => consume(decoder.write(buf)));
          stream?.on('end', () => {
            consume(decoder.end());
            if (pending) handleSessionLine(session, pending);
            pending = '';
          });
        }
        proc.stdin?.on('error', (error) => {
          session.state = 'lost';
          handleSessionLine(session, errMsg(`[TrainBench] 会话命令管道异常：${error.message}`, `[TrainBench] Session command pipe error: ${error.message}`));
        });
        proc.on('error', (error) => {
          session.state = 'lost';
          handleSessionLine(session, errMsg(`[TrainBench] 会话进程异常：${error.message}`, `[TrainBench] Session process error: ${error.message}`));
        });
        // close fires after stdout/stderr drain, so a trailing run_end is not overwritten by the exit event.
        proc.on('close', (code) => {
          /* A bootstrap that died before its first protocol line: scrub here too */
          scrubSessionGraph(session);
          handleSessionLine(session, `[workflow] ${JSON.stringify({
            event: 'session_exit', state: code === 0 ? 'released' : 'lost', exit: code,
          })}`);
        });
        return session;
      }

      /* Session lookup: memory hit; process dead with state not released -> lost (a lost process is shown explicitly; it must not be auto-resent as training based on the exit code). */
      function resolveWorkflowSession(id: string): WorkflowSession | null {
        const session = workflowSessions.get(id);
        if (!session) return null;
        if ((!session.proc || session.proc.exitCode !== null)
            && !['released', 'lost'].includes(session.state)) {
          session.state = 'lost';
        }
        return session;
      }

      /* Public form of a session (field mirror returned to the frontend by GET) */
      function publicSession(session: WorkflowSession): Record<string, any> {
        return {
          id: session.id, key: session.key, state: session.state,
          startedAt: session.startedAt, nodesDone: [...session.nodesDone],
          nodesRunning: [...session.nodesRunning], nodesFailed: [...session.nodesFailed],
          activeNodes: [...session.activeNodes], activeEdges: [...session.activeEdges],
          usedEdges: [...session.usedEdges], request_id: session.requestId,
          runEnd: session.runEnd, command_seq: session.seq,
          lastRun: session.lastRun, eventCount: session.events.length,
          /* Expo mode: the session key is a visitor's credential and the session table is machine-wide, so the public form carries the display mask. Normal mode echoes it back: the single user refills the resource page from it after a restart */
          resource: launchMode() === 'expo' && session.resource?.server_api_key ? { ...session.resource, server_api_key: MASK } : session.resource,
        };
      }

      /* Extract the real failure reason from the session log: tracebacks from bootstrap / runtime crashes go into the log ring via stderr; if the HTTP layer only returned a generic message, users would not see self-fixable issues like 'not enough GPUs selected'. Take the exception line of the last Traceback block; if the ring buffer cut off the head, fall back to scanning the tail for the most recent exception-shaped line. */
      function lastSessionError(session: WorkflowSession): string | null {
        const lines = session.log;
        const tb = lines.lastIndexOf('Traceback (most recent call last):');
        if (tb >= 0) {
          for (let i = lines.length - 1; i > tb; i--) {
            const line = lines[i];
            if (!/^\s/.test(line) && /\w+(Error|Exception)\b/.test(line)) {
              return line.trim();
            }
          }
        }
        for (let i = lines.length - 1; i >= Math.max(0, lines.length - 60) && i >= 0; i--) {
          const line = lines[i];
          if (/\S*(Error|Exception)\S*:/.test(line)) return line.trim();
        }
        return null;
      }

      /* Normalize the two canvas declaration forms: params as array (label/value) or dict; edge fields from/to both accepted. Dict-form param values keep their original type (not stringified); frames/edge id/slot passed through as is; the resource section (local GPU picks / cluster address + GPU count) is placement-planning input for the session, which the middleware has no right to drop or rewrite - the session plans the DeviceGroup from it, and losing it means 'no GPU allocation'. */
      function normalizeGraph(graph: any): {
        version: number; workflow_id: string; nodes: any[]; edges: any[]; frames?: any[];
        resource?: any;
      } {
        const nodes = (Array.isArray(graph?.nodes) ? graph.nodes : [])
          .map((n: any) => {
            const params: Record<string, unknown> = {};
            const raw = n?.params;
            if (Array.isArray(raw)) {
              raw.forEach((p: any) => {
                if (p?.label != null) params[String(p.label)] = String(p.value ?? '');
              });
            } else if (raw && typeof raw === 'object') {
              Object.entries(raw).forEach(([k, v]) => {
                params[k] = v ?? '';
              });
            }
            const node: Record<string, unknown> = {
              id: String(n?.id ?? ''), type: String(n?.type ?? ''), params,
            };
            if (n?.code) node.code = String(n.code);
            return node;
          })
          .filter((n: any) => n.id && n.type);
        const edges = (Array.isArray(graph?.edges) ? graph.edges : [])
          .map((e: any) => {
            const edge: Record<string, unknown> = {
              id: String(e?.id ?? `${e?.source}:${e?.source_port ?? ''}->${e?.target}:${e?.target_port ?? ''}`),
              source: String(e?.source ?? e?.from ?? ''),
              source_port: String(e?.source_port ?? e?.fromPort ?? ''),
              target: String(e?.target ?? e?.to ?? ''),
              target_port: String(e?.target_port ?? e?.toPort ?? ''),
            };
            if (e?.slot) edge.slot = String(e.slot);
            return edge;
          })
          .filter((e: any) => e.source && e.target);
        const frames = Array.isArray(graph?.frames) ? graph.frames : undefined;
        /* version/workflow_id passed through: the session only accepts the declared version and requires a non-empty identity; stripping them would turn every valid graph into a 'legacy graph must be upgraded explicitly' rejection - the middleware has no right to rewrite the declaration. */
        const version = Number.isInteger(graph?.version) ? graph.version : 3;
        const workflowId = String(graph?.workflow_id ?? '').trim();
        const resource = graph?.resource && typeof graph.resource === 'object'
          ? graph.resource : undefined;
        return {
          version, workflow_id: workflowId,
          ...(frames ? { frames } : {}), ...(resource ? { resource } : {}),
          nodes, edges,
        };
      }

      /* Wait for one command reply: the session's stdout writes the reply with request_id/op back into the event stream */
      async function waitForReply(session: WorkflowSession, requestId: string,
                                  timeoutMs: number): Promise<any> {
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline) {
          for (let i = session.events.length - 1; i >= 0; i--) {
            const ev = session.events[i];
            if (ev && ev.event === 'reply' && ev.request_id === requestId) return ev;
          }
          if (['lost', 'released'].includes(session.state)) return null;
          await new Promise((r) => setTimeout(r, 100));
        }
        return null;
      }

      interface PendingInspection {
        resolve: (value: any) => void;
        reject: (error: Error) => void;
        timer: NodeJS.Timeout;
      }

      let inspectionProc: ChildProcess | undefined;
      let inspectionReady = false;
      let inspectionSeq = 0;
      /* Failure backoff: repeatedly spawning a torch-importing interpreter at the user's click cadence when the process cannot start would hang the dev server. */
      let inspectionFailedAt = 0;
      let inspectionFailure = '';
      const inspectionPending = new Map<string, PendingInspection>();

      function noteInspectionFailure(message: string): void {
        inspectionFailedAt = Date.now();
        inspectionFailure = message;
        inspectionReady = false;
        failInspections(message);
      }

      function failInspections(message: string): void {
        for (const pending of inspectionPending.values()) {
          clearTimeout(pending.timer);
          pending.reject(new Error(message));
        }
        inspectionPending.clear();
      }

      /* The structure preview only loads the Python registry; no Ray startup, no GPU planning or occupation. */
      function ensureInspectionProcess(): ChildProcess {
        if (inspectionProc && inspectionProc.exitCode === null && !inspectionProc.killed) return inspectionProc;
        if (inspectionFailedAt && Date.now() - inspectionFailedAt < 5000) throw new Error(inspectionFailure);
        inspectionFailedAt = 0;
        const proc = spawn(resolvePython(), ['-m', 'swift.dev.webui.inspection'], {
          cwd: taskCwd(),
          env: { ...spawnEnv(), USE_SWIFT_V5: '1' },
          stdio: ['pipe', 'pipe', 'pipe'],
        });
        inspectionProc = proc;
        inspectionReady = false;
        /* Keep the stderr tail: when the module is not installed (older ms-swift) this is the only place that explains why. */
        let stderrTail = '';
        const decoder = new StringDecoder('utf8');
        let pending = '';
        const consume = (text: string) => {
          pending += text;
          const lines = pending.split('\n');
          pending = lines.pop() ?? '';
          for (const line of lines) {
            if (!line.startsWith('[model-inspection] ')) continue;
            try {
              const reply = JSON.parse(line.slice('[model-inspection] '.length));
              if (reply.event === 'ready') {
                inspectionReady = true;
                continue;
              }
              const waiter = inspectionPending.get(String(reply.request_id));
              if (!waiter) continue;
              inspectionPending.delete(String(reply.request_id));
              clearTimeout(waiter.timer);
              inspectionReady = true;
              inspectionFailedAt = 0;
              if (reply.ok) waiter.resolve(reply.result);
              else waiter.reject(new Error(String(reply.error ?? '模型结构检查失败')));
            } catch {
              /* Non-protocol output does not belong to this request channel. */
            }
          }
        };
        proc.stdout?.on('data', (buf: Buffer) => consume(decoder.write(buf)));
        proc.stdout?.on('end', () => consume(decoder.end()));
        proc.stderr?.on('data', (buf: Buffer) => {
          stderrTail = (stderrTail + buf.toString('utf-8')).slice(-600);
        });
        /* Write EPIPEs if the child dies first; without a listener it becomes an uncaughtException that takes down the whole dev server. */
        proc.stdin?.on('error', () => { /* Let the close branch report the error */ });
        proc.on('error', (error) => {
          if (inspectionProc === proc) inspectionProc = undefined;
          noteInspectionFailure(`模型检查进程异常：${error.message}`);
        });
        proc.on('close', (code) => {
          if (inspectionProc === proc) inspectionProc = undefined;
          if (inspectionPending.size === 0) {
            /* Idle self-exits (e.g. killed) only trigger backoff; nothing to report. */
            inspectionFailedAt = Date.now();
            inspectionFailure = `模型检查进程已退出（${code}）`;
            inspectionReady = false;
            return;
          }
          const detail = stderrTail.trim().split('\n').filter(Boolean).slice(-3).join(' | ');
          const reason = `模型检查进程已退出（${code}）`;
          noteInspectionFailure(detail ? `${reason}：${detail}` : reason);
        });
        return proc;
      }

      async function requestModelInspection(body: any): Promise<any> {
        const proc = ensureInspectionProcess();
        if (!proc.stdin || proc.stdin.destroyed || proc.exitCode !== null || proc.killed) {
          throw new Error('模型检查进程不可写');
        }
        const requestId = `inspect-${Date.now().toString(36)}-${++inspectionSeq}`;
        const detail = body?.detail === 'meta' ? 'meta' : 'config';
        const timeoutS = Math.min(120, Math.max(1, Number(body?.timeout_s) || (detail === 'meta' ? 90 : 60)));
        const graceS = inspectionReady ? 30 : 180;
        return new Promise((resolve, reject) => {
          const timer = setTimeout(() => {
            inspectionPending.delete(requestId);
            reject(new Error(`模型结构检查超时（${Math.ceil(timeoutS + graceS)}s）`));
          }, (timeoutS + graceS) * 1000);
          inspectionPending.set(requestId, { resolve, reject, timer });
          try {
            proc.stdin!.write(JSON.stringify({
              request_id: requestId,
              node_id: String(body?.node_id ?? 'model'),
              params: body?.params && typeof body.params === 'object' ? body.params : {},
              detail,
              timeout_s: timeoutS,
            }) + '\n');
          } catch (e) {
            /* Synchronous write failure (stream already destroyed): settle immediately instead of leaving a pending that can only time out. */
            inspectionPending.delete(requestId);
            clearTimeout(timer);
            reject(e instanceof Error ? e : new Error(String(e)));
          }
        });
      }

      server.httpServer?.on('close', () => {
        inspectionProc?.kill();
        inspectionProc = undefined;
        inspectionReady = false;
        failInspections('模型检查服务已停止');
      });

      /* Orchestration experiment CRUD: the scaffold is the initial state; experiments persist in ~/.trainbench/flows.json */
      server.middlewares.use('/api/flows', async (req, res) => {
        try {

          /* Read-only in exhibition mode: this machine-side file is shared across users, so any write leaks into other sessions. List still readable (display only); create/update return 403. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveConfig') }));
            return;
          }
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];
          const flows = loadFlows();
          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({
              /* Most recently updated first (same rule as the task list): flows.json carries updatedAt (legacy entries without it fall back to '' and sort last). Each experiment is attached its resident session state (only while the process is alive) so the list page can show 'resources in use / running' and offer a release entry — release is the only way to return GPU memory, and hiding it on the edit page makes it unfindable. */
              flows: [...flows]
                .sort((a, b) => (b.updatedAt ?? '').localeCompare(a.updatedAt ?? ''))
                .map((f) => {
                  const sessionId = workflowKeys.get(f.id);
                  const session = sessionId ? workflowSessions.get(sessionId) : undefined;
                  const alive = session && session.proc && session.proc.exitCode === null
                    && !['released', 'lost'].includes(session.state);
                  return {
                    id: f.id, name: f.name, preset: f.preset, nameBy: f.nameBy, updatedAt: f.updatedAt,
                    ...(alive ? { session: { id: session!.id, state: session!.state } } : {}),
                  };
                }),
            }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            const graph = body?.graph;
            if (!graph || !Array.isArray(graph.nodes)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvCanvasDeclarationRequired') }));
              return;
            }
            if (!flowGraphHasCanvasParams(graph)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: errMsg('图节点参数必须是参数数组（每项含 label 与 value）或省略——运行声明形态的 params 无法被编辑器渲染', 'graph node params must be an array of entries with label and value, or omitted — runtime declaration params cannot be rendered by the editor') }));
              return;
            }
            const now = new Date().toISOString();
            /* An explicit name is user data (rename / script / YAML import → nameBy='user'); creation without one is auto naming ('auto', untitled fallback) so the list can render it live-translated instead of pinning a locale snapshot. The fallback picks the settings locale per write: tStatic's mirror stays zh on the node side (see static.ts). */
            const explicitName = String(body?.name ?? '').trim();
            const flow: StoredFlow = {
              id: `flow-${randomUUID().slice(0, 8)}`,
              name: explicitName || errMsg('未命名编排', 'Untitled experiment'),
              nameBy: explicitName ? 'user' : 'auto',
              preset: String(body?.preset ?? ''),
              graph,
              createdAt: now,
              updatedAt: now,
            };
            flows.unshift(flow);
            saveFlows(flows);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id: flow.id, name: flow.name }));
            return;
          }
          const flow = flows.find((f) => f.id === seg0);
          if (!flow) {
            res.statusCode = 404;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: 'unknown flow' }));
            return;
          }
          if (req.method === 'GET') {
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ flow }));
            return;
          }
          if (req.method === 'PUT') {
            const body = await readJsonBody(req);
            /* Only an actual rename flips the marker: autosave echoes the unchanged name, and a same-value write must not demote an auto-named record to 'user' */
            if (typeof body?.name === 'string' && body.name.trim() && body.name.trim() !== flow.name) {
              flow.name = body.name.trim();
              flow.nameBy = 'user';
            }
            if (body?.graph && Array.isArray(body.graph.nodes) && !flowGraphHasCanvasParams(body.graph)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: errMsg('图节点参数必须是参数数组（每项含 label 与 value）或省略——运行声明形态的 params 无法被编辑器渲染', 'graph node params must be an array of entries with label and value, or omitted — runtime declaration params cannot be rendered by the editor') }));
              return;
            }
            if (body?.graph && Array.isArray(body.graph.nodes)) flow.graph = body.graph;
            flow.updatedAt = new Date().toISOString();
            saveFlows(flows);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true, updatedAt: flow.updatedAt }));
            return;
          }
          if (req.method === 'DELETE') {
            saveFlows(flows.filter((f) => f.id !== seg0));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end(JSON.stringify({ error: 'method not allowed' }));
        } catch (error) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(error) }));
        }
      });

/* Exhibition-mode tier guard for orchestration: local (local card planning via DeviceGroup) and cluster with an empty address (blank = start a dedicated ray cluster on the exhibition machine) both consume exhibition-machine resources and are rejected; cluster with an external cluster address and remote (all served objects) are allowed — same criterion as training's 'mode=remote only' (can it escape the exhibition machine), plus a real ray cluster channel for orchestration. Prewarm shares this guard with run submission: prewarm spawns the very same session process. A missing resource section is treated as local (no declared resources = local planning is inevitable). */
function expoWorkflowBlocked(graph: { resource?: { mode?: unknown; cluster_address?: unknown } }): boolean {
  const resource = graph?.resource;
  const mode = String(resource?.mode ?? 'local');
  return mode === 'local'
    || (mode === 'cluster' && !String(resource?.cluster_address ?? '').trim());
}

/* remote resources train LoRA only (same rule as remote training on /api/train): model nodes declared with
   train_type=full on a remote graph are rejected by name. trainable_tokens does not exist on the canvas. */
function remoteFullParamNodes(graph: { resource?: { mode?: unknown }; nodes?: Array<{ type?: unknown; id?: unknown; params?: unknown }> }): string[] {
  if (String(graph?.resource?.mode ?? 'local') !== 'remote') return [];
  /* normalizeGraph keeps id/type/params only (no display name), so violations are named by node id */
  return (graph.nodes ?? [])
    .filter((n) => n.type === 'model' && String((n.params as Record<string, unknown> | undefined)?.train_type ?? '') === 'full')
    .map((n) => String(n.id ?? '') || String(n.type));
}

      server.middlewares.use('/api/workflow', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'POST' && seg0 === 'inspect-model') {
            const body = await readJsonBody(req);
            const result = await requestModelInspection(body);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(result));
            return;
          }

          /* Session log: ring mirror of stdout */
          if (req.method === 'GET' && seg0 && segs[1] === 'log') {
            const session = workflowSessions.get(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ lines: session.log }));
            return;
          }
          /* Legacy graph upgrade: a one-shot child process runs GraphUpgrade.preview. The declaration first goes through normalizeGraph (the same serialization transform as run submission, not the label/value editing state); can_confirm=false while choices remain, the frontend shows the upgrade issues and blocks run/autosave, and the editing state is replaced only after the user confirms the copy. */
          if (req.method === 'POST' && seg0 === 'upgrade' && !segs[1]) {
            const body = await readJsonBody(req);
            const graph = normalizeGraph(body?.graph ?? body);
            const proc = spawn(resolvePython(), ['-m', 'swift.dev.webui.upgrade'], {
              cwd: workspaceRoot(),
              env: { ...spawnEnv(), USE_SWIFT_V5: '1' },
              stdio: ['pipe', 'pipe', 'pipe'],
            });
            const chunks: Buffer[] = [];
            const stderrTail: string[] = [];
            proc.stdout?.on('data', (buf: Buffer) => chunks.push(buf));
            proc.stderr?.on('data', (buf: Buffer) => {
              stderrTail.push(buf.toString('utf-8'));
              if (stderrTail.length > 40) stderrTail.shift();
            });
            /* Feed stdin before waiting for exit: writing after close EPIPEs, and the child only finishes computing the reply once it gets EOF */
            proc.stdin?.on('error', () => { /* Silent on early child exit: the exit-code branch already reported the error */ });
            try {
              proc.stdin?.write(JSON.stringify({ graph, selections: body?.selections ?? undefined }));
              proc.stdin?.end();
            } catch { /* Same as above: defer to the exit-code branch */ }
            const exitCode = await new Promise<number | null>((resolve) => {
              proc.on('error', () => resolve(null));
              proc.on('close', (code) => resolve(code));
            });
            const raw = Buffer.concat(chunks).toString('utf-8').trim();
            if (exitCode !== 0 || !raw.startsWith('{')) {
              res.statusCode = 500;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({
                error: tStatic('api.srvUpgradeFailed', { code: exitCode ?? 'spawn-error' }),
                detail: (stderrTail.join('') || raw || '').slice(-2000),
              }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(raw);
            return;
          }
          /* Session lookup by business key: restores the running state (in-flight run / node lights / stop entry) when the edit page returns to the experiment. Leaving the page only drops the frontend reference; the session itself lives here — the key is the handle to reattach it. */
          if (req.method === 'GET' && !seg0) {
            const key = (url.searchParams.get('key') ?? '').trim();
            const id = key ? workflowKeys.get(key) : '';
            const session = id ? workflowSessions.get(id) : undefined;
            if (!session) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({
              session: publicSession(session),
              events: session.events.slice(-200),
            }));
            return;
          }
          /* Session state + event stream (node lights driven by real call events, not log guessing) */
          if (req.method === 'GET' && seg0) {
            const session = resolveWorkflowSession(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({
              session: publicSession(session),
              events: session.events.slice(-200),
            }));
            return;
          }
          /* Prewarm: start the resident session on entering the edit page (spawn only, no run) to hide cold start (python imports + ray + DeviceGroup declaration) in the time the user spends reading the graph, so the first run click no longer waits on bootstrap. Failures are silently ignored here; the run submission path re-runs ensureSession and reports the real error to the user. */
          if (req.method === 'POST' && seg0 === 'prewarm') {
            const body = await readJsonBody(req);
            const key = String(body?.workflowKey ?? body?.key ?? '').trim();
            const graph = normalizeGraph(body?.graph);
            if (key && !graph.workflow_id) graph.workflow_id = key;
            if (!graph.nodes.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvCanvasEmpty') }));
              return;
            }
            if (launchMode() === 'expo' && expoWorkflowBlocked(graph)) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoOrchestrationRemoteOnly') }));
              return;
            }
            const warmFull = remoteFullParamNodes(graph);
            if (warmFull.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvRemoteLoraOnlyNodes', { nodes: warmFull.join('、') }) }));
              return;
            }
            const remoteAuthEnv = prepareWorkflowRemoteAuth(graph);
            const session = ensureSession(key, graph, remoteAuthEnv);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id: session.id, state: session.state }));
            return;
          }
          /* Start/reuse the resident session and send the run command: same key does not respawn; resources stay resident */
          if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            const key = String(body?.workflowKey ?? body?.key ?? '').trim();
            const graph = normalizeGraph(body?.graph);
            /* Identity fallback: use the session key when the graph has no workflow_id (same resident identity); an empty identity is rejected by session. */
            if (key && !graph.workflow_id) graph.workflow_id = key;
            if (!graph.nodes.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvCanvasEmpty') }));
              return;
            }
            /* Tier guard runs before ensureSession: a rejected tier must never spawn a session process */
            if (launchMode() === 'expo' && expoWorkflowBlocked(graph)) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoOrchestrationRemoteOnly') }));
              return;
            }
            const fullNodes = remoteFullParamNodes(graph);
            if (fullNodes.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvRemoteLoraOnlyNodes', { nodes: fullNodes.join('、') }) }));
              return;
            }
            const target = String(body?.target ?? '').trim() || undefined;
            /* session's run contract is component|full: run one segment/hop with a target, the whole graph without. The old vocabulary (to_target/debug/train) was dropped in the session rewrite. */
            const rawMode = String(body?.mode ?? '').trim();
            const mode = rawMode === 'component' || rawMode === 'full'
              ? rawMode : (target ? 'component' : 'full');
            const steps = Number.isInteger(body?.steps) ? body.steps : undefined;
            const remoteAuthEnv = prepareWorkflowRemoteAuth(graph);
            const session = ensureSession(key, graph, remoteAuthEnv);
            if (['queued', 'running', 'stopping', 'releasing'].includes(session.state)) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvSessionBusy'), id: session.id }));
              return;
            }
            // Claim the submit window before the first await; if update fails, the previous graph must never run.
            session.state = 'queued';
            session.requestId = undefined;
            session.runEnd = undefined;
            session.nodesDone = [];
            session.nodesRunning = [];
            session.nodesFailed = [];
            session.activeNodes = [];
            session.activeEdges = [];
            session.usedEdges = [];
            /* Send update and await the receipt; on failure settle the session state and return an error body */
            const tryUpdate = async (s: WorkflowSession) => {
              const updateId = sendSessionCommand(s, { op: 'update', declaration: graph });
              const updated = updateId ? await waitForReply(s, updateId, 30_000) : null;
              if (!updated?.ok || updated.state === 'reset_required' || s.state !== 'queued') {
                if (s.state === 'queued') s.state = updated?.state ?? 'failed';
                return {
                  status: updated ? 409 : 500,
                  /* rebuild_required lives in the receipt's state field and never appears in the error text; surface it separately for the card-selection fallback below */
                  rebuild: updated?.state === 'rebuild_required',
                  body: {
                    /* Priority: explicit session rejection > real Traceback from the crash log (bootstrap failure exits without a receipt) > reset hint > generic fallback. */
                    error: updated?.error
                      ?? lastSessionError(s)
                      ?? (updated?.state === 'reset_required'
                        ? 'reset_required: 构造配置变化，需要明确重置或释放资源'
                        : '会话未确认图更新，未提交运行（会话无回执，详情见运行日志）'),
                    id: s.id,
                  },
                };
              }
              return null;
            };
            /* Run submission after update is confirmed: record this target and resource declaration, then send the run command */
            const sendRun = (s: WorkflowSession) => {
              s.lastRun = { ...(target ? { target } : {}), mode };
              /* Record the resource declaration in effect: the resource page refills from it when returning to the experiment */
              s.resource = graph.resource;
              const requestId = sendSessionCommand(s, { op: 'run', target, mode, steps });
              if (!requestId) {
                s.state = 'lost';
                return { status: 500, body: { error: tStatic('api.srvSessionNotWritable'), id: s.id } };
              }
              return {
                status: 200,
                body: { id: s.id, session_id: s.id, request_id: requestId, command_seq: s.seq },
              };
            };
            let failure = await tryUpdate(session);
            /* Card-selection fallback for prewarmed sessions: DeviceGroup is declared once at bootstrap and cannot be regrouped while running, so changing cards after prewarm hits rebuild_required. A session that has never run (lastRun empty = prewarm only, no training state) is released and restarted automatically for one retry; a session that has run is not rebuilt, keeping the explicit error. The old session is marked released so ensureSession no longer reuses it (the release command was sent; the process winds down on its own). */
            if (failure?.rebuild && !session.lastRun) {
              sendSessionCommand(session, { op: 'release' });
              session.state = 'released';
              const fresh = ensureSession(key, graph, remoteAuthEnv);
              fresh.state = 'queued';
              failure = await tryUpdate(fresh);
              if (!failure) {
                const out = sendRun(fresh);
                res.statusCode = out.status;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify(out.body));
                return;
              }
            }
            if (failure) {
              res.statusCode = failure.status;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify(failure.body));
              return;
            }
            const out = sendRun(session);
            res.statusCode = out.status;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(out.body));
            return;
          }
          /* Pause/resume: enqueue any time while running; the receipt returns immediately (pause takes effect at the next node boundary) */
          if (req.method === 'POST' && seg0 && (segs[1] === 'pause' || segs[1] === 'resume')) {
            const session = resolveWorkflowSession(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            const requestId = sendSessionCommand(session, { op: segs[1] });
            if (!requestId) {
              res.statusCode = 500;
              res.end(JSON.stringify({ error: tStatic('api.srvSessionNotWritable') }));
              return;
            }
            const reply = await waitForReply(session, requestId, 10_000);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(reply ?? { ok: false, error: tStatic('api.srvStepTimeout', { step: segs[1] }) }));
            return;
          }
          /* Stop this graph invocation: session and resident resources are kept (bounded prefetch may continue in the background) */
          if (req.method === 'DELETE' && seg0) {
            const session = resolveWorkflowSession(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            sendSessionCommand(session, { op: 'stop' });
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true, state: session.state }));
            return;
          }
          /* Release: terminate the source, close the model/sampler/tools; idempotent */
          if (req.method === 'POST' && seg0 && segs[1] === 'release') {
            const session = resolveWorkflowSession(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            sendSessionCommand(session, { op: 'release' });
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true, state: 'releasing' }));
            return;
          }
          /* Bounded output preview: pagination params pass through unchanged; the receipt lands in the event stream (preview receipt). Timeout relaxed to 30s: the lane page is the only place in the session that dereferences heavy payloads, and materializing large tensors can far exceed an ordinary command. */
          if (req.method === 'POST' && seg0 && segs[1] === 'preview') {
            const session = resolveWorkflowSession(seg0);
            if (!session) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown workflow session' }));
              return;
            }
            const body = await readJsonBody(req).catch(() => ({}));
            const requestId = sendSessionCommand(session, {
              op: 'preview', node_id: String(body?.node_id ?? ''),
              ...(body?.lane != null ? { lane: String(body.lane) } : {}),
              ...(Number.isInteger(body?.offset) ? { offset: body.offset } : {}),
              ...(Number.isInteger(body?.limit) ? { limit: body.limit } : {}),
            });
            if (!requestId) {
              res.statusCode = 500;
              res.end(JSON.stringify({ error: tStatic('api.srvSessionNotWritable') }));
              return;
            }
            const reply = await waitForReply(session, requestId, 30_000);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(reply ?? { ok: false, error: tStatic('api.srvPreviewTimeout') }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Training tasks: GET list / :id/log / POST create (body = startTrain input) / PATCH :id rename / DELETE :id stop. Training is long-running; progress and metrics are parsed from logs. */
      server.middlewares.use('/api/train', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'GET' && !seg0) {
            for (const task of trainTasks.values()) syncTrainMetricsFile(task);
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first: updatedAt falls back to startedAt when missing (e.g. legacy data from before adoption); both stamps are ISO strings, so string comparison equals time order. */
            const tasks = [...trainTasks.values()]
              .filter((t) => taskOwnedBy(req, t.owner))
              .sort((a, b) => (b.updatedAt ?? b.startedAt).localeCompare(a.updatedAt ?? a.startedAt));
            res.end(JSON.stringify({ tasks: tasks.map(publicTrainTask) }));
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'checkpoints') {
            const task = trainTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            const remote = task.params.mode === 'remote';
            /* Remote form: checkpoints live in the server-side store (twinkle:// URI) and the local output is not enumerable — forward the server's training_runs API (run id parsed from the driver log echo). */
            if (remote) {
              const endpoint = taskRemoteEndpoint(task);
              if (!endpoint) {
                res.statusCode = 409;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvRemoteEndpointMissing') }));
                return;
              }
              if (!task.remoteRunId) {
                res.setHeader('Content-Type', 'application/json');
                res.end(
                  JSON.stringify({
                    checkpoints: [],
                    remote: true,
                    warning:
                      '远端形态训练：server run id 尚未回显（训练还在启动或 adapter 未创建），checkpoint 在 server 侧不可枚举；稍后重试。',
                  }),
                );
                return;
              }
              try {
                const ckpts = await serverTrainingCheckpoints(endpoint, task.remoteRunId);
                const latest = ckpts[0];
                res.setHeader('Content-Type', 'application/json');
                res.end(
                  JSON.stringify({
                    checkpoints: ckpts,
                    /* Latest checkpoint + resume template (the twinkle:// URI is the CLI's resume handle): agents and one-click resume share the same source of truth */
                    ...(latest ? { resumeFrom: latest.path } : {}),
                    remote: true,
                  }),
                );
              } catch (e) {
                /* Server unreachable/404: pass the error body straight to the caller (visible in UI state); never silently degrade to an empty list */
                res.statusCode = 502;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvServerCheckpointListFailed', { reason: String(e) }) }));
              }
              return;
            }
            const ckpts = listTrainCheckpoints(task.outputDir).map((c) => ({ ...c, path: join(task.outputDir, c.name) }));
            const latest = ckpts[0];
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({
                checkpoints: ckpts,
                /* Latest checkpoint + resume template: agents and one-click resume share the same source of truth */
                ...(latest ? { resumeFrom: latest.path } : {}),
              }),
            );
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'log') {
            const task = trainTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ lines: task.log }));
            return;
          }
          /* Checkpoint pruning (POST :id/prune {keep:N}): deletes only old checkpoint directories under this task's output, keeping the latest N; lineage is rewritten accordingly. The disk-pressure exit — shared by agents (prune_checkpoints tool) and humans (curl). The remote form forwards the server's delete-checkpoint API (same run id mapping source). */
          if (req.method === 'POST' && seg0 && segs[1] === 'prune') {
            const task = trainTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { keep?: unknown };
            const keep = Number.isInteger(body.keep) && (body.keep as number) > 0 ? (body.keep as number) : 1;
            if (task.params.mode === 'remote') {
              const endpoint = taskRemoteEndpoint(task);
              if (!endpoint || !task.remoteRunId) {
                res.statusCode = 409;
                res.setHeader('Content-Type', 'application/json');
                res.end(
                  JSON.stringify({
                    error: !endpoint
                      ? tStatic('api.srvRemoteEndpointMissing')
                      : tStatic('api.srvServerCheckpointNoRunId'),
                  }),
                );
                return;
              }
              try {
                const ckpts = await serverTrainingCheckpoints(endpoint, task.remoteRunId);
                const victims = ckpts.slice(keep);
                for (const v of victims) {
                  await twinkleServerFetch(
                    endpoint,
                    `/twinkle/training_runs/${encodeURIComponent(task.remoteRunId)}/checkpoints/${encodeURIComponent(v.name)}`,
                    { method: 'DELETE' },
                  );
                }
                writeTrainLineage(task);
                /* Deleted server-side checkpoints must leave the LoRA listing too */
                invalidateRemoteLoras();
                pushTrainLog(
                  task,
                  errMsg(
                    `[TrainBench] 远端清理旧 checkpoint：保留最新 ${keep} 个，删除 ${victims.map((v) => v.name).join('、') || '（无）'}`,
                    `[TrainBench] Remote pruned old checkpoints: kept the latest ${keep}, deleted ${victims.map((v) => v.name).join(', ') || '(none)'}`,
                  ),
                );
                res.setHeader('Content-Type', 'application/json');
                res.end(
                  JSON.stringify({ pruned: victims.map((v) => v.name), kept: ckpts.slice(0, keep).map((c) => c.name) }),
                );
              } catch (e) {
                res.statusCode = 502;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvServerCheckpointCleanFailed', { reason: String(e) }) }));
              }
              return;
            }
            const ckpts = listTrainCheckpoints(task.outputDir);
            const victims = ckpts.slice(keep);
            if (!victims.length) {
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ pruned: [], kept: ckpts.map((c) => c.name) }));
              return;
            }
            try {
              for (const v of victims) rmSync(join(task.outputDir, v.name), { recursive: true, force: true });
            } catch (e) {
              res.statusCode = 500;
              res.end(JSON.stringify({ error: tStatic('api.srvCleanFailed', { reason: String(e) }) }));
              return;
            }
            writeTrainLineage(task);
            pushTrainLog(task, errMsg(`[TrainBench] 清理旧 checkpoint：保留最新 ${keep} 个，删除 ${victims.map((v) => v.name).join('、')}`, `[TrainBench] Pruned old checkpoints: kept the latest ${keep}, deleted ${victims.map((v) => v.name).join(', ')}`));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ pruned: victims.map((v) => v.name), kept: ckpts.slice(0, keep).map((c) => c.name) }));
            return;
          }
                    /* Rule names of the parallel planner (orm/prm registry; whether discriminative-reward entries occupy their own group). Cached; degrades to an empty list on failure */
          if (req.method === 'GET' && seg0 === 'orm-rules') {
            if (ormRulesCache) {
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify(ormRulesCache));
              return;
            }
            let out = '';
            const proc = spawn(resolvePython(), ['-c', ORM_RULES_PROBE], { stdio: ['ignore', 'pipe', 'pipe'] });
            proc.stdout.on('data', (d: Buffer) => { out += d.toString(); });
            /* spawn failure emits error + close but not exit; the close fallback branch settles with 500 — this only prevents an uncaught exception */
            proc.on('error', () => {});
            const timer = setTimeout(() => proc.kill('SIGKILL'), 30_000);
            proc.on('close', () => {
              clearTimeout(timer);
              const lastLine = out.trimEnd().split('\n').pop() ?? '';
              try {
                const parsed = JSON.parse(lastLine);
                ormRulesCache = parsed;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify(parsed));
              } catch {
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ orm: [], prm: [] }));
              }
            });
            return;
          }
          /* Training creation page precheck: preview of the first N dataset rows. The loader's stderr carries lots of noise such as [INFO:swift]; success is judged by the trailing JSON line on stdout. */
          if (req.method === 'POST' && seg0 === 'dataset-preview') {
            const body = await readJsonBody(req);
            const dataset = String(body.dataset ?? '').trim();
            const n = Math.min(50, Math.max(1, Number(body.n) || 5));
            if (!dataset) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'dataset is required' }));
              return;
            }
            /* If the local absolute path does not exist, the loader treats it as a hub id, probes the network and runs the full timeout; fail fast first */
            if (dataset.startsWith('/') && !existsSync(dataset)) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: tStatic('api.srvPathNotFound', { path: dataset }) }));
              return;
            }
            let stdout = '';
            let stderr = '';
            const proc = spawn(resolvePython(), ['-c', DATASET_PREVIEW_PROBE, dataset, String(n)], {
              env: spawnEnv(),
              stdio: ['ignore', 'pipe', 'pipe'],
            });
            proc.stdout.on('data', (d: Buffer) => { stdout += d.toString(); });
            proc.stderr.on('data', (d: Buffer) => { stderr += d.toString(); });
            /* spawn failure emits error + close but not exit; the close fallback branch settles with 500 — this only prevents an uncaught exception */
            proc.on('error', () => {});
            const timer = setTimeout(() => proc.kill('SIGKILL'), 120_000);
            proc.on('close', () => {
              clearTimeout(timer);
              const lastLine = stdout.trimEnd().split('\n').pop() ?? '';
              try {
                const parsed = JSON.parse(lastLine);
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify(parsed));
              } catch {
                res.statusCode = 500;
                const lines = stderr
                  .trimEnd()
                  .split('\n')
                  .filter((l: string) => !/^\[INFO:swift/.test(l) && !/^(Map|Generating|Downloading|Resolving)/.test(l));
                const detail = lines.slice(-4).join(' | ').slice(0, 500);
                res.end(JSON.stringify({ error: detail ? `数据集加载失败: ${detail}` : '数据集加载超时（120s）' }));
              }
            });
            return;
          }
          /* Training creation page precheck: probe of the model's trainable structure (parameter count + LoRA module stats). Results cached per model; uncached models are probed by pulling config via modelscope. */
          if (req.method === 'POST' && seg0 === 'model-structure') {
            const body = await readJsonBody(req);
            const model = String(body.model ?? '').trim();
            if (!model) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'model is required' }));
              return;
            }
            const cached = modelStructureCache.get(model);
            if (cached) {
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify(cached));
              return;
            }
            let stdout = '';
            let stderr = '';
            const proc = spawn(resolvePython(), ['-c', MODEL_STRUCTURE_PROBE, model], {
              env: spawnEnv(),
              stdio: ['ignore', 'pipe', 'pipe'],
            });
            proc.stdout.on('data', (d: Buffer) => { stdout += d.toString(); });
            proc.stderr.on('data', (d: Buffer) => { stderr += d.toString(); });
            /* spawn failure emits error + close but not exit; the close fallback branch settles with 500 — this only prevents an uncaught exception */
            proc.on('error', () => {});
            const timer = setTimeout(() => proc.kill('SIGKILL'), 30_000);
            proc.on('close', () => {
              clearTimeout(timer);
              const lastLine = stdout.trimEnd().split('\n').pop() ?? '';
              try {
                const parsed = JSON.parse(lastLine);
                modelStructureCache.set(model, parsed);
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify(parsed));
              } catch {
                res.statusCode = 500;
                const detail = stderr.trimEnd().split('\n').slice(-3).join(' | ').slice(0, 500);
                res.end(
                  JSON.stringify({
                    error: detail
                      ? `结构探测失败: ${detail}`
                      : '结构探测超时（30s）——hub 模型拉取 config 失败或网络不通',
                  }),
                );
              }
            });
            return;
          }
if (req.method === 'POST' && !seg0) {
            const body = await readJsonBody(req);
            /* Exhibition mode accepts remote only: training must run on twinkle-server; any local form (code spawning an interpreter directly / local / ray) consumes the exhibition machine's GPU. The frontend already defaults to remote; this is the second lock against direct calls bypassing the frontend — a missing mode is rejected too, mode=remote must be explicit. */
            if (launchMode() === 'expo') {
              const pmode = String((body.params as Record<string, unknown> | undefined)?.mode ?? body.mode ?? '');
              if (body.mode === 'code' || pmode !== 'remote') {
                res.statusCode = 403;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvExpoRemoteTrainOnly') }));
                return;
              }
            }
            /* Code form: the whole Python file is written to workspace/train-code/<id>.py and executed by spawning an interpreter directly. The only validation is non-empty code — correctness is reported by the interpreter and swift.dev (same trust level as the CLI). Structured fields such as model/dataset stay empty (the comparison page only diffs code and does not consume them). */
            if (body.mode === 'code') {
              const code = String(body.code ?? '');
              if (!code.trim()) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvCodeEmpty') }));
                return;
              }
              const gpus = (Array.isArray(body.gpus) ? body.gpus : [])
                .map((g: unknown) => Number(g))
                .filter((g: number) => Number.isInteger(g) && g >= 0);
              /* Slot and disk guard (same one as the CLI form) */
              const guardErr = gpuConflictError(gpus) ?? diskGuardError();
              if (guardErr) {
                res.statusCode = 409;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: guardErr }));
                return;
              }
              const id = `train-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
              const name = String(body.name ?? '').trim() || undefined;
              const codeDir = join(workspaceRoot(), 'train-code');
              mkdirSync(codeDir, { recursive: true });
              const codeFile = join(codeDir, `${id}.py`);
              writeFileSync(codeFile, code);
              const task: TrainTask = {
                id,
                ...(name ? { name } : {}),
                taskType: 'code',
                model: '',
                datasets: [],
                tuner: 'lora',
                plugins: [],
                ...(gpus.length ? { gpus } : {}),
                params: {},
                outputDir: join(swiftHome(), 'train', id, 'output'),
                /* args is the on-disk file itself — the first log line echoes python <file>, same source as the display */
                args: [codeFile],
                status: 'running',
                startedAt: localStamp(),
                log: [],
                metrics: [],
              };
              trainTasks.set(id, task);
              writeTrainLineage(task);
              runTrainTask(task);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ id }));
              return;
            }
            const model = String(body.model ?? '').trim();
            const datasets = (Array.isArray(body.datasets) ? body.datasets : [])
              .map((d: unknown) => String(d ?? '').trim())
              .filter(Boolean);
            const valDatasets = (Array.isArray(body.valDatasets) ? body.valDatasets : [])
              .map((d: unknown) => String(d ?? '').trim())
              .filter(Boolean);
            const tuner =
              body.tuner === 'full' || body.tuner === 'trainable_tokens' ? body.tuner : 'lora';
            const taskType = body.taskType === 'pt' || body.taskType === 'rl' ? body.taskType : 'sft';
            const plugins = (Array.isArray(body.plugins) ? body.plugins : [])
              .map((p: unknown) => String(p ?? '').trim())
              .filter(Boolean);
            const gpus = (Array.isArray(body.gpus) ? body.gpus : [])
              .map((g: unknown) => Number(g))
              .filter((g: number) => Number.isInteger(g) && g >= 0);
            const gpuCount = Number.isInteger(body.gpuCount) && body.gpuCount > 0 ? body.gpuCount : undefined;
            /* Ray cluster address (effective when params.mode='ray'): env channel; blank = CLI default of connecting to the local cluster */
            const rayAddress = String(body.rayAddress ?? '').trim() || undefined;
            /* Slot and disk guard: card conflicts are checked only for local card selection (cluster cards are remote resources); disk level is checked for both */
            const guardErr = gpuConflictError(gpus) ?? diskGuardError();
            if (guardErr) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: guardErr }));
              return;
            }
            /* params only accepts scalar KV (key = CLI flag name); non-scalar values are dropped */
            const params: Record<string, string | number | boolean> = {};
            for (const [k, v] of Object.entries(body.params ?? {})) {
              /* Same rule as PATCH: keys the executor assembles itself must not be duplicated in the free params (a second --tuner would win in argparse and bypass the remote LoRA-only check below) */
              if (TRAIN_OWNED_KEYS.has(k)) continue;
              if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
            }
            /* Exhibition mode: the visitor's token identifies the task owner. The training-endpoint
               resolver may replace it with the machine server key for the configured private gateway;
               a dataset that resolves on this machine belongs to someone else - only hub ids reach the remote service */
            if (launchMode() === 'expo') {
              const key = visitorKey(req);
              if (!key) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvExpoTrainTokenRequired') }));
                return;
              }
              /* The visitor's token is the default remote-training credential here: a value coming from a stale snapshot or from a machine-side form must not outrank it. remoteTrainingEndpoint substitutes the dedicated machine key only for the machine-configured gateway. */
              params.server_api_key = key;
              const localRefs = [...datasets, ...valDatasets].filter(isLocalDatasetRef);
              if (localRefs.length) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvExpoHubDatasetOnly', { refs: localRefs.join(', ') }) }));
                return;
              }
            }
            /* rl's algorithm choice is --rl_type (a 12-value Literal on RLConfig.rl_type). Falls back to dpo when omitted (same as the CLI default); a value outside the Literal is rejected, otherwise it would only blow up at python parse time and TrainBench would just see a failed task. */
            const RL_TYPES = new Set([
              'dpo', 'orpo', 'simpo', 'kto', 'cpo', 'rm', 'ppo', 'grpo', 'gkd', 'opsd', 'mopd', 'rft',
            ]);
            if (taskType === 'rl') {
              const rlType = params.rl_type === undefined ? 'dpo' : String(params.rl_type);
              if (!RL_TYPES.has(rlType)) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvUnsupportedRlType', { type: rlType }) }));
                return;
              }
              params.rl_type = rlType;
            }
            const extraArgs = String(body.extraArgs ?? '').trim() || undefined;
            /* Resume lineage: one-click resume / research iteration may carry parentTaskId (the source task id) */
            const parentTaskId = String(body.parentTaskId ?? '').trim() || undefined;
            /* Metrics of interest: sanitized string array (preselected on the creation page, consumed by the display page) */
            const watchMetrics = (Array.isArray(body.watchMetrics) ? body.watchMetrics : [])
              .map((w: unknown) => String(w ?? '').trim())
              .filter(Boolean);
            if (!model) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvModelRequired') }));
              return;
            }
            if (!datasets.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNoTrainDatasetSelected') }));
              return;
            }
            const id = `train-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
                        /* remote trains LoRA only (the twinkle-server installs a named adapter on the resident base); checked here so every caller is covered.
               --tuner in the free extra args is rejected too: it is appended after the structured flag and would win in argparse. */
            if (params.mode === 'remote'
              && (tuner !== 'lora' || splitExtraArgs(extraArgs ?? '').some((a) => a === '--tuner' || a.startsWith('--tuner=')))) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvRemoteTrainLoraOnly') }));
              return;
            }
            /* Remote endpoint snapshot is pinned per task: task params > global preferences > hub defaults (ms→modelscope.cn/twinkle, hf→modelscope.ai/twinkle, read live per hubMode). The resolved result is written back to params.server_base_url — list/detail show where this training run actually runs, with the same field semantics as resume restoration (argv→params); credentials are not pinned (server_api_key keeps its injection chain via task params or global preferences). Reachability is probed before pinning: the CLI retries forever on an unreachable endpoint, so failing to connect within 3s rejects creation with 400 and the error is shown on the creation form. */
            if (params.mode === 'remote') {
              const endpoint = remoteTrainingEndpoint({ params });
              if (endpoint) {
                try {
                  await assertRemoteEndpointReachable(endpoint.baseUrl);
                } catch (err) {
                  res.statusCode = 400;
                  res.setHeader('Content-Type', 'application/json');
                  res.end(JSON.stringify({
                    error: tStatic('api.srvRemoteUnreachable', { reason: err instanceof Error ? err.message : String(err) }),
                  }));
                  return;
                }
                params.server_base_url = endpoint.baseUrl;
              }
            }
            /* A display name may be supplied at creation (ablation batches use 'group-experiment' to tell tasks apart; PATCH rename is the other entry and writes the same field). */
            const name = String(body.name ?? '').trim() || undefined;
            const base = {
              id,
              owner: researchOwnerOf(visitorKey(req)),
              ...(name ? { name } : {}),
              taskType,
              model,
              datasets,
              ...(valDatasets.length ? { valDatasets } : {}),
              tuner,
              plugins,
              ...(gpus.length ? { gpus } : {}),
              ...(gpuCount ? { gpuCount } : {}),
              ...(rayAddress ? { rayAddress } : {}),
              params,
              ...(watchMetrics.length ? { watchMetrics } : {}),
              ...(extraArgs ? { extraArgs } : {}),
              ...(parentTaskId ? { parentTaskId } : {}),
              outputDir: join(swiftHome(), 'train', id, 'output'),
            };
            const task: TrainTask = {
              ...base,
              args: buildTrainArgs(base),
              status: 'running',
              startedAt: localStamp(),
              log: [],
              metrics: [],
            };
            trainTasks.set(id, task);
            writeTrainLineage(task);
            runTrainTask(task);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id }));
            return;
          }
          /* Rename: only changes the display name inside TrainBench */
          if (req.method === 'PATCH' && seg0) {
            const task = trainTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { name?: string };
            const name = String(body.name ?? '').trim();
            if (!name) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'name is required' }));
              return;
            }
            task.name = name;
            task.updatedAt = touchStamp();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            /* purge=1: really remove the record — task table entry + history index entry (the list page delete button; plain DELETE stays the stop operation, and the AI delete_task tool keeps its stop synonym semantics on purpose). Idempotent on unknown ids; refused while running/starting (a live process must be stopped first, otherwise the record would outlive its supervision). The run directory (output.log, metrics.jsonl and the checkpoints under it) is deliberately kept: deleting the record is not deleting the artifacts — checkpoints are training products worth gigabytes; disk cleanup goes through prune_checkpoints. */
            if (new URL(req.url, 'http://local').searchParams.get('purge') === '1') {
              const task = trainTasks.get(seg0);
              if (task && !taskOwnedBy(req, task.owner)) {
                res.statusCode = 404;
                res.end(JSON.stringify({ error: 'unknown train task' }));
                return;
              }
              if (task && (task.status === 'running' || task.status === 'starting')) {
                res.statusCode = 409;
                res.end(JSON.stringify({ error: errMsg('任务仍在运行，请先停止再删除记录', 'Task is still running - stop it before deleting the record') }));
                return;
              }
              if (task) trainTasks.delete(seg0);
              removeHistory('train', seg0);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ ok: true }));
              return;
            }
            const task = trainTasks.get(seg0);
            /* Exhibition mode: another visitor's task answers 404 (ids cannot be probed) */
            if (task && !taskOwnedBy(req, task.owner)) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown train task' }));
              return;
            }
            if (task.status === 'running') {
              task.status = 'stopped';
              /* Normal tasks have a handle; adopted orphans only have a recorded pid */
              if (task.proc) {
                task.proc.kill('SIGTERM');
              } else if (task.pid) {
                try {
                  process.kill(task.pid, 'SIGTERM');
                } catch {
                  /* Process already gone: finalize directly */
                }
              }
              pushTrainLog(task, errMsg('[TrainBench] 用户停止训练', '[TrainBench] Training stopped by user'));
              /* Remote form: killing the local driver only stops the request source — the server-side training (adapter slot / queued task) is still alive and must be released explicitly. Forward stop_training (token auth + run id; no driver session needed); failures are logged loudly (invariant: stop must not pretend completion — when the server is unreachable it must be visible in the log). Once the driver is killed the session heartbeat stops; the server's expiry reclamation is the fallback when this channel is unavailable. */
              if (task.params.mode === 'remote') {
                const endpoint = taskRemoteEndpoint(task);
                if (endpoint && task.remoteRunId) {
                  try {
                    await serverStopTraining(endpoint, task.model, task.remoteRunId);
                    pushTrainLog(task, errMsg(`[TrainBench] server 侧训练已释放：run=${task.remoteRunId}`, `[TrainBench] server-side run released: run=${task.remoteRunId}`));
                  } catch (e) {
                    pushTrainLog(task, errMsg(`[TrainBench] server 侧训练释放失败 （将依赖会话过期回收）: ${String(e)}`, `[TrainBench] server-side release failed (the session expiry will reclaim it): ${String(e)}`));
                  }
                } else {
                  pushTrainLog(
                    task,
                    endpoint
                      ? errMsg(
                          '[TrainBench] server 侧训练未释放：run id 尚未回显（训练还在启动期），将依赖会话过期回收',
                          '[TrainBench] server-side run not released: run id not echoed back yet (still starting); the session expiry will reclaim it',
                        )
                      : errMsg(
                          '[TrainBench] server 侧训练未释放：未配置 server 端点，将依赖会话过期回收',
                          '[TrainBench] server-side run not released: no server endpoint configured; the session expiry will reclaim it',
                        ),
                  );
                }
              }
              writeTrainLineage(task);
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Script tasks: GET list / :id/log / POST create (body: { script, args? }) / PATCH :id rename / DELETE :id stop (idempotent: terminal tasks are not changed). Scripts must live inside the workspace — the external data roots and the swift source root are read-only. */
      server.middlewares.use('/api/scripts', async (req, res) => {
        try {

          /* Execution disabled in exhibition mode: the run machine is shared by multiple users, and this feature spawns processes (GPU/interpreter) on the exhibition machine; direct calls bypassing the frontend must not get through either. Read-only list works as usual. */
          if (launchMode() === 'expo' && (req.method === 'POST' || req.method === 'DELETE')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoLocalTask') }));
            return;
          }
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];

          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first (same rule as the training list); falls back to startedAt when missing */
            const tasks = [...scriptTasks.values()].sort((a, b) =>
              (b.updatedAt ?? b.startedAt).localeCompare(a.updatedAt ?? a.startedAt),
            );
            /* Research name is looked up live and joined into the response: after a research rename the existing tasks' display names follow */
            const sessions = loadResearch();
            res.end(JSON.stringify({
              tasks: tasks.map((t) => {
                const s = t.researchId ? sessions.find((x) => x.id === t.researchId) : undefined;
                const researchName = s ? s.name || s.goal : undefined;
                /* Return the research-name source alongside the row: the script list uses it to decide whether the name participates in translation (explicit user naming is exempt) */
                const researchNameBy = s ? (s.nameBy ?? 'ai') : undefined;
                /* Summaries are generated only for research-linked tasks (the save reference surface of the research detail script panel); nobody consumes them for other tasks, so no file read for those. Prefer the purpose self-described at AI initiation, falling back to extracting the script header comment when missing. */
                const summary = s ? (t.purpose ?? scriptSummary(t)) : undefined;
                return {
                  ...publicScriptTask(t),
                  ...(researchName ? { researchName, researchNameBy: researchNameBy ?? 'ai' } : {}),
                  ...(summary ? { summary } : {}),
                };
              }),
            }));
            return;
          }
          if (req.method === 'GET' && seg0 === 'candidates') {
            /* Dropdown candidates for the path box on the creation page: script files in the workspace (common script suffixes, any language — python/shell/node/shebang). Bounded recursion depth, skipping hidden and dependency directories, truncated — the candidates are a shortcut, not a complete inventory, and the user can still type any workspace path. Returns absolute paths, same shape as the task script field. */
            const root = workspaceRoot();
            const found: string[] = [];
            const walk = (dir: string, depth: number) => {
              if (depth > 5 || found.length >= 200) return;
              let entries;
              try {
                entries = readdirSync(dir, { withFileTypes: true });
              } catch {
                return;
              }
              for (const e of entries) {
                if (found.length >= 200) break;
                if (e.name.startsWith('.') || e.name === 'node_modules' || e.name === '__pycache__') continue;
                const p = join(dir, e.name);
                if (e.isDirectory()) walk(p, depth + 1);
                else if (/\.(?:py|sh|bash|js|mjs|cjs|rb|pl|lua|jl|sql|ps1|awk)$/i.test(e.name)) found.push(p);
              }
            };
            walk(root, 0);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ scripts: found.sort() }));
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'log') {
            const task = scriptTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown script task' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            /* Script stdout/stderr are written directly to output.log by the OS (adopted tasks keep appending too); the file is the single source of truth, while the in-memory log only carries system lines as a fallback when the file is unreadable. */
            const lines = readScriptLogTail(seg0);
            res.end(JSON.stringify({ lines: lines.length ? lines : task.log }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = (await readJsonBody(req)) as { script?: string; args?: unknown; conv?: unknown; modelId?: unknown; name?: unknown; purpose?: unknown };
            const script = String(body.script ?? '').trim();
            if (!script) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvScriptRequired') }));
              return;
            }
            /* args is passed to spawn element by element with no shell concatenation — no injection surface */
            const args = (Array.isArray(body.args) ? body.args : [])
              .map((a: unknown) => String(a ?? ''))
              .filter(Boolean);
            const abs = confineWorkspace(script);
            if (!abs || !withinRealRoots(abs, [workspaceRoot()])) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvScriptOutsideWorkspace') }));
              return;
            }
            if (!existsSync(abs)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvScriptMissing', { script }) }));
              return;
            }
            /* A script may be a multi-file directory: the entry file is found by conventional names (python-style main.py / run.py / __main__.py first, then shell/node-style main.sh / run.sh / main.bash / main.js / index.js / main.mjs / index.mjs); if none is found, the error suggests filling in the full file path. script is rewritten to the 'directory/entry' form — the list, log command line and detail createCommand then show the file that actually runs, no longer misleading. */
            let target = abs;
            let displayScript = script;
            if (statSync(abs).isDirectory()) {
              const entry = [
                'main.py', 'run.py', '__main__.py',
                'main.sh', 'run.sh', 'main.bash', 'main.js', 'index.js', 'main.mjs', 'index.mjs',
              ].find((n) => existsSync(join(abs, n)));
              if (!entry) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(
                  JSON.stringify({
                    error: tStatic('api.srvScriptEntryMissing', { script }),
                  }),
                );
                return;
              }
              target = join(abs, entry);
              displayScript = join(script, entry);
            }
            const id = `script-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
            /* Wake-up target (only set for run_script initiated from a conversation): terminal events are pushed back to this conversation column */
            const conv = String(body.conv ?? '').trim();
            const modelId = String(body.modelId ?? '').trim();
            /* Script initiated by a research session: look up the research via conv and link it — the script list can group by research name */
            const researchId = conv ? loadResearch().find((s) => s.convId === conv)?.id : undefined;
            /* Display name filled in on the creation page (same source as the rerun prefill chain): an empty string falls back to the bare script name for display */
            const name = String(body.name ?? '').trim() || undefined;
            /* Purpose self-described by the AI initiator (run_script): first-priority source for the summary (save reference surface) */
            const purpose = String(body.purpose ?? '').trim() || undefined;
            const task: ScriptTask = {
              id,
              script: displayScript,
              args,
              status: 'running',
              startedAt: localStamp(),
              log: [],
              ...(name ? { name } : {}),
              ...(conv ? { conv } : {}),
              ...(modelId ? { modelId } : {}),
              ...(researchId ? { researchId } : {}),
              ...(purpose ? { purpose } : {}),
            };
            scriptTasks.set(id, task);
            runScriptTask(task, target);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ id }));
            return;
          }
          /* Rename: only changes the display name inside TrainBench */
          if (req.method === 'PATCH' && seg0) {
            const task = scriptTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown script task' }));
              return;
            }
            const body = (await readJsonBody(req)) as { name?: string; saved?: boolean };
            const hasSaved = typeof body.saved === 'boolean';
            const hasName = typeof body.name === 'string';
            const name = String(body.name ?? '').trim();
            if (!hasName && !hasSaved) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: 'name or saved is required' }));
              return;
            }
            /* Shell command scripts are excluded from the save system: one-off glue is not worth saving and should not appear in the selection surface */
            if (hasSaved && ['.sh', '.bash'].includes(extname(task.script).toLowerCase())) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: tStatic('api.srvShellScriptNotSaved') }));
              return;
            }
            if (hasName) {
              /* Explicit empty string = clear the display name and fall back to the bare script name (same semantics as the research short-name PATCH); non-empty renames */
              task.name = name || undefined;
              task.updatedAt = touchStamp();
            }
            /* Save flag: meta + history snapshot updated together (updateScriptSaved writes to disk internally) */
            if (hasSaved) updateScriptSaved(seg0, body.saved as boolean);
            else writeScriptMeta(task);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            const task = scriptTasks.get(seg0);
            if (!task) {
              res.statusCode = 404;
              res.end(JSON.stringify({ error: 'unknown script task' }));
              return;
            }
            /* Terminal tasks are left unchanged (idempotent); running ones are first marked stopped then killed, so the exit callback no longer overwrites */
            if (task.status === 'running') {
              task.status = 'stopped';
              task.proc?.kill('SIGTERM');
              pushScriptLog(task, errMsg('[TrainBench] 用户停止脚本', '[TrainBench] Script stopped by user'));
              writeScriptMeta(task);
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          /* A malformed JSON body is a client error (readJsonBody's JSON.parse throws SyntaxError) and settles as 400; other exceptions are server 500. */
          res.statusCode = e instanceof SyntaxError ? 400 : 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Research sessions: GET list (without events) / GET :id full / GET :id/events (?consume=1 destructively drains) / POST create / PATCH update / DELETE stop (only detaches the watcher; does not stop training — use the training page for that). The state machine is advanced jointly by the watcher and the main model (update_research tool). */
      server.middlewares.use('/api/research', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];
          const visible = researchVisible(req);

          if (req.method === 'GET' && !seg0) {
            res.setHeader('Content-Type', 'application/json');
            /* Most recently updated first (same rule as the task list); falls back to createdAt when missing */
            const sessions = [...loadResearch()]
              .filter(visible)
              .sort((a, b) => (b.updatedAt ?? b.createdAt).localeCompare(a.updatedAt ?? a.createdAt));
            res.end(JSON.stringify({ sessions: sessions.map(publicResearchSession) }));
            return;
          }
          if (req.method === 'GET' && seg0 && segs[1] === 'events') {
            const s = loadResearch().find((x) => x.id === seg0 && visible(x));
            if (!s) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            if (url.searchParams.get('consume') !== '1') {
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ events: s.events }));
              return;
            }
            /* Destructive drain: drain re-reads the file inside the serial chain, so newly pushed events are either already in this batch or stay in the queue for the next round — nothing is silently lost. */
            const taken = await takeResearchEvents(seg0);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ events: taken }));
            return;
          }
          if (req.method === 'GET' && seg0) {
            const s = loadResearch().find((x) => x.id === seg0 && visible(x));
            if (!s) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ session: s }));
            return;
          }
          if (req.method === 'POST' && !seg0) {
            const body = (await readJsonBody(req)) as Record<string, unknown>;
            const str = (k: string): string => String(body?.[k] ?? '').trim();
            const plan = (body?.evalPlan ?? {}) as Record<string, unknown>;
            const metric = (plan.metric ?? {}) as Record<string, unknown>;
            const budget = (body?.budget ?? {}) as Record<string, unknown>;
            const mode = plan.mode === 'during' || plan.mode === 'parallel' ? plan.mode : 'checkpoint';
            /* Exhibition mode: the session is stored under the visitor's own ledger file, and only forms that run entirely on the remote service are accepted - custom scoring needs a script on this machine, during/parallel timing needs local cards */
            if (launchMode() === 'expo') {
              if (!visitorKey(req)) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvExpoTokenRequired') }));
                return;
              }
              if (metric.kind === 'custom' || mode !== 'checkpoint') {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvExpoChallengerLimited') }));
                return;
              }
            }
            const direction = plan.direction === 'lower' ? 'lower' : 'higher';
            const threshold = Number(plan.threshold);
            const maxIterations = Number(budget.maxIterations);
            /* Exhibition cap: a visitor-driven loop occupies the shared twinkle-server round after round, so the requested budget is clamped to EXPO_RESEARCH_MAX_ROUNDS */
            const rawMax = Number.isInteger(maxIterations) && maxIterations > 0 ? maxIterations : 3;
            const budgetMax = launchMode() === 'expo' ? Math.min(rawMax, EXPO_RESEARCH_MAX_ROUNDS) : rawMax;
            const id = `research-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
            const session: ResearchSession = {
              id,
              convId: str('convId'),
              modelId: str('modelId'),
              ...(str('name') ? { name: str('name'), nameBy: 'ai' as const } : {}),
              goal: str('goal'),
              baseModel: str('baseModel'),
              dataDir: str('dataDir') || join('research', id, 'data'),
              evalPlan: {
                mode,
                metric: {
                  kind: metric.kind === 'custom' ? 'custom' : 'evalscope',
                  dataset: String(metric.dataset ?? '').trim(),
                  metricName: String(metric.metricName ?? '').trim(),
                  ...(Number.isInteger(metric.limit) && Number(metric.limit) > 0
                    ? { limit: Number(metric.limit) }
                    : {}),
                  ...(String(metric.judge ?? '').trim() ? { judge: String(metric.judge).trim() } : {}),
                },
                threshold,
                direction,
              },
              budget: { maxIterations: budgetMax },
              status: 'preparing',
              iterations: [],
              events: [],
              eventLog: [],
              createdAt: researchNow(),
              owner: researchOwnerOf(visitorKey(req)),
            };
            const missing: string[] = [];
            if (!session.goal) missing.push('goal');
            if (!session.baseModel) missing.push('baseModel');
            if (!session.evalPlan.metric.dataset) missing.push('evalPlan.metric.dataset');
            if (!session.evalPlan.metric.metricName) missing.push('evalPlan.metric.metricName');
            if (!Number.isFinite(threshold)) missing.push('evalPlan.threshold');
            if (!session.convId) missing.push('convId');
            if (!session.modelId) missing.push('modelId');
            if (missing.length) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvMissingFields', { fields: missing.join(', ') }) }));
              return;
            }
            /* Only the owner's ledger file is written, and the owner's earlier sessions are kept: another visitor's sessions are never rewritten, and creating a session must not drop the ones already there */
            const owner = session.owner ?? 'machine';
            saveResearch([...loadResearch().filter((x) => (x.owner ?? 'machine') === owner), session], owner);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ session }));
            return;
          }
          if (req.method === 'PATCH' && seg0) {
            /* A session of another visitor answers 404 (ids cannot be probed) */
            if (!loadResearch().some((x) => x.id === seg0 && visible(x))) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            const body = (await readJsonBody(req)) as Record<string, unknown>;
            const STATUSES = new Set(['preparing', 'training', 'evaluating', 'deciding', 'done', 'escalated', 'stopped']);
            /* State before applying the body: the budget backstop dedupes against this baseline — the PATCH carrying update_research bookkeeping usually includes status, which overwrites the just-set escalated back to a non-terminal state; judging by the post-apply state would intercept twice and record a duplicate budget event (observed 11-28) */
            let prevStatus: ResearchSession['status'] | undefined;
            const updated = await mutateResearch(seg0, (s) => {
              prevStatus = s.status;
              /* Iteration snapshot before applying: at the end of the callback this identifies the score newly recorded by this PATCH (for the event history) */
              const prevIters = s.iterations;
              /* Rebinding the wake-up binding: research is often continued in a new session/column, so the binding follows the latest maintenance action (the update_research tool automatically attaches the current conv/model) and events are not delivered to an abandoned old session — the very shape of 'research stalls and can only be continued manually' */
              if (typeof body.convId === 'string' && body.convId.trim()) s.convId = body.convId.trim();
              if (typeof body.modelId === 'string' && body.modelId.trim()) s.modelId = body.modelId.trim();
              if (typeof body.goal === 'string' && body.goal.trim()) s.goal = body.goal.trim();
              /* User edits the research short name: an empty string clears it (list/script display falls back to goal); renames use the user source (UI double-click/pencil and AI update_research both count as explicit user naming, exempt from translation) */
              if (typeof body.name === 'string') {
                s.name = body.name.trim() || undefined;
                s.nameBy = s.name ? 'user' : undefined;
              }
              if (typeof body.baseModel === 'string' && body.baseModel.trim()) s.baseModel = body.baseModel.trim();
              if (typeof body.dataDir === 'string' && body.dataDir.trim()) s.dataDir = body.dataDir.trim();
              if (typeof body.status === 'string' && STATUSES.has(body.status)) s.status = body.status as ResearchSession['status'];
              if (body.budget && typeof body.budget === 'object') {
                const n = Number((body.budget as Record<string, unknown>).maxIterations);
                if (Number.isInteger(n) && n > 0)
                  /* Same exhibition cap as create: raising the budget to continue stays possible, up to EXPO_RESEARCH_MAX_ROUNDS */
                  s.budget.maxIterations = launchMode() === 'expo' ? Math.min(n, EXPO_RESEARCH_MAX_ROUNDS) : n;
              }
              if (Array.isArray(body.iterations)) {
                s.iterations = body.iterations
                  .filter(
                    (x): x is Record<string, unknown> =>
                      Boolean(x) && typeof x === 'object' && Number.isInteger((x as Record<string, unknown>).index),
                  )
                  .map((x) => ({
                    index: Number(x.index),
                    ...(typeof x.dataVersion === 'string' && x.dataVersion ? { dataVersion: x.dataVersion } : {}),
                    ...(typeof x.trainTaskId === 'string' && x.trainTaskId ? { trainTaskId: x.trainTaskId } : {}),
                    ...(typeof x.evalTaskId === 'string' && x.evalTaskId ? { evalTaskId: x.evalTaskId } : {}),
                    ...(typeof x.note === 'string' && x.note ? { note: x.note } : {}),
                    ...(Number.isFinite(Number(x.score)) ? { score: Number(x.score) } : {}),
                    /* Watcher dedupe fields (parallel: which ckpt was scored; during: which step was recorded): a PATCH returning the whole object must pass them through unchanged, or the watcher will score the same checkpoint/step twice. */
                    ...(typeof x.evaluatedCkpt === 'string' && x.evaluatedCkpt ? { evaluatedCkpt: x.evaluatedCkpt } : {}),
                    ...(Number.isFinite(Number(x.lastEvalStep)) ? { lastEvalStep: Number(x.lastEvalStep) } : {}),
                  }));
              }
              /* Incremental ledger upsert (update_research / start_train): field-level merge by index - entries and fields not mentioned survive as-is, so the caller no longer echoes the whole array nor the watcher dedupe fields (evaluatedCkpt/lastEvalStep). Entries carrying only an index are dropped: iterations.length is the budget measure and a junk entry would inflate it. The whole-replace branch above stays for any legacy caller. */
              if (Array.isArray(body.iterationsUpsert)) {
                for (const raw of body.iterationsUpsert as Record<string, unknown>[]) {
                  if (!raw || typeof raw !== 'object' || !Number.isInteger(raw.index)) continue;
                  const idx = Number(raw.index);
                  const entry: Partial<ResearchIteration> = {};
                  if (typeof raw.dataVersion === 'string' && raw.dataVersion) entry.dataVersion = raw.dataVersion;
                  if (typeof raw.trainTaskId === 'string' && raw.trainTaskId) entry.trainTaskId = raw.trainTaskId;
                  if (typeof raw.evalTaskId === 'string' && raw.evalTaskId) entry.evalTaskId = raw.evalTaskId;
                  if (typeof raw.note === 'string' && raw.note) entry.note = raw.note;
                  if (raw.score !== null && raw.score !== undefined && raw.score !== '' && Number.isFinite(Number(raw.score))) entry.score = Number(raw.score);
                  if (typeof raw.evaluatedCkpt === 'string' && raw.evaluatedCkpt) entry.evaluatedCkpt = raw.evaluatedCkpt;
                  if (raw.lastEvalStep !== null && raw.lastEvalStep !== undefined && Number.isInteger(Number(raw.lastEvalStep))) entry.lastEvalStep = Number(raw.lastEvalStep);
                  if (!Object.keys(entry).length) continue;
                  const target = s.iterations.find((y) => y.index === idx);
                  if (target) Object.assign(target, entry);
                  else s.iterations.push({ index: idx, ...entry });
                }
                s.iterations.sort((a, b) => a.index - b.index);
              }
              if (body.trainConfig && typeof body.trainConfig === 'object') {
                const tc = body.trainConfig as Record<string, unknown>;
                const params: Record<string, string | number | boolean> = {};
                /* Exhibition mode: the credential is filtered out before anything is copied, so a caller-supplied key cannot enter the persisted snapshot */
                for (const [k, v] of Object.entries(snapshotTrainParams((tc.params ?? {}) as Record<string, unknown>))) {
                  if (TRAIN_OWNED_KEYS.has(k)) continue;
                  if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
                }
                s.trainConfig = {
                  taskType: tc.taskType === 'pt' || tc.taskType === 'rl' ? tc.taskType : 'sft',
                  tuner:
                    tc.tuner === 'full' || tc.tuner === 'trainable_tokens' ? tc.tuner : 'lora',
                  params,
                  ...(Array.isArray(tc.gpus)
                    ? { gpus: tc.gpus.map(Number).filter((g: number) => Number.isInteger(g) && g >= 0) }
                    : {}),
                  ...(Number.isInteger(tc.gpuCount) && Number(tc.gpuCount) > 0 ? { gpuCount: Number(tc.gpuCount) } : {}),
                  ...(typeof tc.rayAddress === 'string' && tc.rayAddress.trim() ? { rayAddress: tc.rayAddress.trim() } : {}),
                  ...(Array.isArray(tc.plugins) ? { plugins: tc.plugins.map(String).filter(Boolean) } : {}),
                };
              }
              /* Event stream skeleton for fully self-driven research: custom scoring + run_script forms do not settle through the watcher (script-* is left alone by the watcher), leaving the event stream empty — scores and state transitions recorded via this endpoint build the event history the research page displays. Only goes to eventLog, not the events wake-up queue: the model's own maintenance need not wake itself (queuing would make turnTimer start another round for it). Watcher scoring goes through its own mutateResearch without PATCH, and when the model returns the whole object it carries the same value back, so there is naturally no double record; a score falling back to the default (a race artifact between whole-object return and watcher scoring) does not count as scoring and emits no event. */
              const prevByIndex = new Map(prevIters.map((it) => [it.index, it]));
              const pushLog = (kind: string, text: string) => {
                s.eventLog.push({ at: researchNow(), kind, text });
                if (s.eventLog.length > 200) s.eventLog.splice(0, s.eventLog.length - 200);
              };
              for (const it of s.iterations) {
                const prev = prevByIndex.get(it.index);
                if (typeof it.score !== 'number' || (prev && prev.score === it.score)) continue;
                const threshold = s.evalPlan.threshold;
                const verdict = Number.isFinite(threshold)
                  ? `（阈值 ${threshold}，${
                      s.evalPlan.direction === 'lower'
                        ? it.score <= threshold
                          ? '达标'
                          : '未达标'
                        : it.score >= threshold
                          ? '达标'
                          : '未达标'
                    }）`
                  : '';
                const note = (it.note ?? '').trim();
                pushLog(
                  'record',
                  `记分：迭代 ${it.index} = ${it.score}${verdict}` +
                    (note ? ` · ${note.slice(0, 80)}${note.length > 80 ? '…' : ''}` : ''),
                );
              }
              if (s.status !== prevStatus) pushLog('status', `状态：${prevStatus} → ${s.status}`);
            });
            if (!updated) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            /* Budget backstop: iterations only grow through this endpoint (shared by platform-evaluation scoring and custom-harness manual scoring), so exceeding the budget must be intercepted here — relying on the check at the evaluation site lets a custom evaluation bypass it (observed budget 4 running 8 rounds). done/stopped are terminal states settled by the model and left untouched; dedupe uses prevStatus from before applying the body — the body's status overwrites the previous round's escalated back to a non-terminal state, so judging by the post-apply state would intercept repeatedly; when the user raises budget to continue, length is naturally back within the limit and is allowed. */
            let sessionOut = updated;
            /* The latest round still in flight: its training / evaluation has not reported back yet. The budget verdict waits for that result - escalating here is a terminal state, and the watcher only follows training/evaluating sessions, so the completion event would be dropped and the round's checkpoint never delivered (observed with a 1-round budget: the model records the iteration right after start_train and the session went terminal while the training was still running) */
            const latest = updated.iterations[updated.iterations.length - 1];
            const latestTrain = latest?.trainTaskId ? trainTasks.get(latest.trainTaskId) : undefined;
            const latestEval = latest?.evalTaskId ? evalTasks.get(latest.evalTaskId) : undefined;
            const roundInFlight =
              (latestTrain && latestTrain.status === 'running') ||
              (latestEval && (latestEval.status === 'running' || latestEval.status === 'starting'));
            if (
              prevStatus !== 'escalated' &&
              updated.status !== 'done' &&
              updated.status !== 'stopped' &&
              !roundInFlight &&
              updated.iterations.length >= updated.budget.maxIterations
            ) {
              const saveReminder = scriptSaveReminder(seg0);
              sessionOut =
                (await mutateResearch(seg0, (s) => {
                  s.status = 'escalated';
                  if (saveReminder) s.saveReminded = true;
                })) ?? updated;
              await pushResearchEvent(
                seg0,
                'budget',
                `预算兜底：迭代已记 ${updated.iterations.length}/${updated.budget.maxIterations} 轮，预算用尽。不要再开新一轮（start_train）；在飞的任务照常跑完，评测结束后读分，向用户总结各轮分数与判断，并用 update_research 补记结论。${saveReminder}`,
              );
            }
            /* Terminal-state save reminder hook: model-driven research (custom scoring + run_script throughout) does not settle through the watcher's pass/budget, and update_research sets the terminal state directly — the reminder is delivered via the tool receipt so the model's same-turn reply can carry the link. Only fires on the 'non-terminal → done/escalated' transition; skipped when prevStatus is already terminal (watcher settled first), saveReminded is set (the budget backstop just pushed a reminder) or the research has no linked scripts — the terminal state is announced only once. stopped has no summary turn and is out of scope. */
            let scriptSaveHint: string | undefined;
            if (
              prevStatus &&
              prevStatus !== 'done' &&
              prevStatus !== 'escalated' &&
              prevStatus !== 'stopped' &&
              (sessionOut.status === 'done' || sessionOut.status === 'escalated') &&
              !sessionOut.saveReminded
            ) {
              scriptSaveHint = scriptSaveReminder(seg0) || undefined;
              if (scriptSaveHint) {
                sessionOut = (await mutateResearch(seg0, (s) => {
                  s.saveReminded = true;
                })) ?? sessionOut;
              }
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ session: sessionOut, scriptSaveHint }));
            return;
          }
          /* Hard delete (list page delete button, purge=1): the archive entry and the session's own data directory are removed together. Only the default location is cleaned (dataDir resolves under research/<id>/) — user-specified directories (e.g. data/v3) may be shared data in use by other experiments and are left alone. Training/evaluation tasks have independent lifecycles and keep running on their own pages, unaffected by the delete. */
          if (req.method === 'DELETE' && seg0 && url.searchParams.get('purge') === '1') {
            const sessions = loadResearch();
            const idx = sessions.findIndex((x) => x.id === seg0 && visible(x));
            if (idx < 0) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            const [removed] = sessions.splice(idx, 1);
            /* Only the owner's file is rewritten */
            const owner = removed.owner ?? 'machine';
            saveResearch(sessions.filter((x) => (x.owner ?? 'machine') === owner), owner);
            const owned = join(workspaceRoot(), 'research', seg0);
            const dataAbs = resolve(workspaceRoot(), removed.dataDir);
            if (dataAbs === owned || dataAbs.startsWith(owned + sep)) {
              /* dataDir is inside the session's own root: the whole research/<id>/ tree belongs to this session and is removed at the root */
              rmSync(owned, { recursive: true, force: true });
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE' && seg0) {
            if (!loadResearch().some((x) => x.id === seg0 && visible(x))) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown research session' }));
              return;
            }
            await mutateResearch(seg0, (s) => {
              if (['preparing', 'training', 'evaluating', 'deciding'].includes(s.status)) {
                s.status = 'stopped';
                /* Only detaches the watcher; does not stop training/evaluation — stop those from their own task pages */
                s.events.push({
                  at: researchNow(),
                  kind: 'stopped',
                  text: '用户停止了研究会话（训练/评测任务不受影响，可在各自页面停止）。',
                });
              }
            });
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Challenger component template library: GET list (name/description/usage/guardrails) / POST { name } installs into workspace/challenger/ (409 if it already exists — possibly a model-modified inherited version). */
      server.middlewares.use('/api/challenger', async (req, res) => {
        try {
          if (req.method === 'GET') {
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ challengers: listChallengerTemplates() }));
            return;
          }
          if (req.method === 'POST') {
            const body = (await readJsonBody(req)) as { name?: string };
            const name = String(body.name ?? '').trim();
            const valid = listChallengerTemplates().find((c) => c.name === name);
            if (!valid) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvChallengerTemplateMissing', { name: name || '(空)' }) }));
              return;
            }
            const dest = join(workspaceRoot(), 'challenger', `${name}.py`);
            if (existsSync(dest)) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(
                JSON.stringify({
                  error: tStatic('api.srvChallengerExists', { name }),
                }),
              );
              return;
            }
            mkdirSync(dirname(dest), { recursive: true });
            writeFileSync(dest, readFileSync(join(challengerDir(), `${name}.py`), 'utf-8'));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true, path: `challenger/${name}.py` }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Session event queue: GET ?conv=X&take=1 destructively drains all pending events of that conversation. Serves script wake-ups only — research events go through the two-step peek+consume of /api/research/:id/events; here the frontend pending list absorbs the send race after draining, so no event is lost. */
      /* Conversation history (convs.json): the server is the single source of truth (the turn engine is the only writer) and the browser is read-only — GET pulls everything for first render and reconnect reconciliation. Exhibition mode keeps 403: the conversation list is a cross-user surface shared by browsers (the in-memory store mixes everyone's conversations) and lists are mutually invisible; a single conversation reads its own bucket by conv id via GET /api/conv/:id, persistence goes through the in-memory state (readConvs/writeConvs, zero contact with the machine-side file). */
      server.middlewares.use('/api/convs', (req, res) => {
        try {
          if (launchMode() === 'expo') {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveChat') }));
            return;
          }
          if (req.method === 'GET') {
            res.setHeader('Content-Type', 'application/json');
            /* A corrupt file is answered as an empty store: page local caching proceeds as usual, and nothing can be mis-overwritten since the fetch returns nothing */
            res.end(JSON.stringify(readConvs() ?? { chats: [], turns: {} }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });
      
            /** Turn submission/viewing routes (single-writer: the engine is the only executor; closing/refreshing the page does not affect turn completion).
       * SSE disconnect only stops viewing - reconcile via GET /api/convs after reconnecting; history reads the '*' bucket (legacy buckets migrated once). */
      server.middlewares.use('/api/conv', async (req, res) => {
        try {
          const segs = (req.url ?? '').split('?')[0].split('/').filter(Boolean);
          const conv = segs[0] ?? '';
          if (!conv) {
            res.statusCode = 404;
            res.end();
            return;
          }
          if (req.method === 'POST' && segs[1] === 'turn') {
            const body = (await readJsonBody(req)) as {
              text?: unknown;
              models?: unknown;
              images?: unknown;
              system?: unknown;
              tools?: unknown;
              pageTools?: unknown;
              title?: unknown;
              sampling?: unknown;
              noApproval?: unknown;
              contextTokens?: unknown;
              uiLocale?: unknown;
              singleStream?: unknown;
            };
            const text = typeof body.text === 'string' ? body.text : '';
            const models = Array.isArray(body.models) ? body.models.filter((m): m is string => typeof m === 'string') : [];
            const system = Array.isArray(body.system) ? body.system.filter((s): s is string => typeof s === 'string') : [];
            const tools = Array.isArray(body.tools) ? body.tools.filter((t): t is string => typeof t === 'string') : [];
            const images = Array.isArray(body.images) ? body.images.filter((i): i is string => typeof i === 'string') : undefined;
            /* Page dynamic tool definitions: each entry is shape-validated (name/description non-empty strings, parameters an object, optional approval with string title/reason); a collision with a registry name is a 400 — the engine builds tools by pageTools name, so a collision would be indistinguishable from the registry tool. */
            const pageTools = Array.isArray(body.pageTools)
              ? body.pageTools
                  .filter((p): p is Record<string, unknown> => Boolean(p) && typeof p === 'object')
                  .map((p) => {
                    const name = typeof p.name === 'string' ? p.name.trim() : '';
                    const description = typeof p.description === 'string' ? p.description : '';
                    const parameters =
                      p.parameters && typeof p.parameters === 'object' ? (p.parameters as Record<string, unknown>) : null;
                    if (!name || !description || !parameters) return null;
                    const approvalRaw =
                      p.approval && typeof p.approval === 'object' ? (p.approval as { title?: unknown; reason?: unknown }) : null;
                    const approval =
                      approvalRaw && typeof approvalRaw.title === 'string' && typeof approvalRaw.reason === 'string'
                        ? { title: approvalRaw.title, reason: approvalRaw.reason }
                        : undefined;
                    return { name, description, parameters, ...(approval ? { approval } : {}) };
                  })
                  .filter((p): p is NonNullable<typeof p> => p !== null)
              : undefined;
            if (pageTools?.length) {
              if (pageTools.some((p) => tools.includes(p.name) || p.name === 'create_link')) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvPageToolNameClash') }));
                return;
              }
              if (JSON.stringify(pageTools).length > 100_000) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvPageToolsTooLarge') }));
                return;
              }
            }
            const sampling =
              body.sampling && typeof body.sampling === 'object'
                ? (body.sampling as { temperature?: number; topP?: number; maxTokens?: number; adapterUri?: string })
                : undefined;
            if (!text || !models.length || !engine) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvTextModelsRequired') }));
              return;
            }
            /* Page-level approval bypass master switch: on the engine side it approves every approval of that turn with the same semantics */
            const noApproval = body.noApproval === true;
            /* Assistant single-stream flag: history is stored in the fixed '*' bucket and the model is only the executor (home page comparison does not carry it) */
            const singleStream = body.singleStream === true;
            /* Context window the page assumes for the conversation (context-length setting); numbers only */
            const contextTokens =
              typeof body.contextTokens === 'number' && Number.isFinite(body.contextTokens) && body.contextTokens > 0
                ? body.contextTokens
                : undefined;
            /* UI locale of the submitting page: the user-facing copy produced inside this turn (approval cards, notices, shell reasons) follows the visitor's language - in expo the machine-level preference is not the visitor's. Accepted values only */
            const uiLocale = body.uiLocale === 'en' || body.uiLocale === 'zh' ? body.uiLocale : undefined;
            /* Exhibition-mode conversation token travels in a header (same lookup as the /api/chat proxy) */
            const headerKey = req.headers['x-swift-api-key'];
            const apiKey = typeof headerKey === 'string' && headerKey ? headerKey : undefined;
            /* Remembered for wakeup turns of this conversation (the watcher has no request of its own) */
            if (apiKey) convKeys.set(conv, apiKey);
            const r = engine.submitTurn(conv, {
              text,
              models,
              ...(images?.length ? { images } : {}),
              system,
              tools,
              ...(pageTools?.length ? { pageTools } : {}),
              ...(typeof body.title === 'string' ? { title: body.title } : {}),
              ...(sampling ? { sampling } : {}),
              ...(contextTokens ? { contextTokens } : {}),
              ...(uiLocale ? { uiLocale } : {}),
              ...(apiKey ? { apiKey } : {}),
              ...(noApproval ? { noApproval: true } : {}),
              ...(singleStream ? { singleStream: true } : {}),
            });
            if ('error' in r) {
              res.statusCode = 409;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: r.error }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify(r));
            return;
          }
          if (req.method === 'GET' && !segs[1]) {
            /* Single conversation bucket reconciliation (lightweight pull on turn completion/reconnect; the home page comparison column also goes here without touching bucket structure) */
            const current = readConvs();
            const buckets = current?.turns[conv] ?? {};
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ buckets }));
            return;
          }
          if (req.method === 'GET' && segs[1] === 'history') {
            /* Assistant single-stream history (model-agnostic): reads the '*' bucket; when there is no '*' bucket but legacy buckets exist, migrates once — merges into '*' in insertion order and persists, so continuing an old conversation in the assistant loses no history. The original buckets must be kept: the assistant dropdown lists all conversations (including home page comparison ones), and a replace-style write would delete the comparison columns' histories. With multiple buckets there are no timestamps to order by, so object insertion order is used (old assistant conversations usually have only one non-empty bucket). */
            const current = readConvs();
            if (current === null) {
              res.statusCode = 500;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'convs.json unreadable' }));
              return;
            }
            let buckets = (current.turns[conv] ?? {}) as Record<string, unknown[]>;
            if (!buckets['*']?.length) {
              const legacy = Object.entries(buckets).filter(([, msgs]) => msgs.length);
              if (legacy.length) {
                buckets = { ...buckets, '*': legacy.flatMap(([, msgs]) => msgs) };
                writeConvs(current.chats, { ...current.turns, [conv]: buckets });
              }
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ history: buckets['*'] ?? [] }));
            return;
          }
          if (req.method === 'GET' && segs[1] === 'live') {
            /* SSE: turn deltas are pushed to the browser as-is. Gateway-compatible headers (against proxy buffering) + heartbeat comment lines (every 30s, so half-open connections die early and are noticed). Subscribing immediately replays the 'currently running' state so a page refresh reconnect can restore button state. */
            res.writeHead(200, {
              'Content-Type': 'text/event-stream',
              'Cache-Control': 'no-cache',
              'X-Accel-Buffering': 'no',
              Connection: 'keep-alive',
            });
            res.write(':ok\n\n');
            /* First-connect sync: report all currently running column names at once (restores button state after a page refresh reconnect) */
            res.write(`data: ${JSON.stringify({ type: 'sync', conv, models: engine?.busyModels(conv) ?? [] })}\n\n`);
            const unsub = engine?.subscribe(conv, (ev) => {
              res.write(`data: ${JSON.stringify(ev)}\n\n`);
            }) ?? (() => undefined);
            const beat = setInterval(() => {
              try {
                res.write(':beat\n\n');
              } catch {
                /* Connection dead: cleaned up in the close callback */
              }
            }, 30_000);
            res.on('close', () => {
              clearInterval(beat);
              unsub();
            });
            return;
          }
          if (req.method === 'POST' && segs[1] === 'abort') {
            const body = (await readJsonBody(req)) as { model?: unknown };
            const model = typeof body.model === 'string' ? body.model : '';
            if (!model) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvModelRequired') }));
              return;
            }
            engine?.abortTurn(conv, model);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'POST' && segs[1] === 'move') {
            /* Model-switch bucket move: leave the target bucket's existing messages alone (that is the column's existing stream) and empty the old bucket */
            const body = (await readJsonBody(req)) as { from?: unknown; to?: unknown };
            const from = typeof body.from === 'string' ? body.from : '';
            const to = typeof body.to === 'string' ? body.to : '';
            if (!from || !to) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvFromToRequired') }));
              return;
            }
            const current = readConvs();
            if (current === null) {
              res.statusCode = 500;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'convs.json unreadable' }));
              return;
            }
            const buckets = { ...(current.turns[conv] ?? {}) } as Record<string, unknown[]>;
            if (buckets[from]?.length && !buckets[to]?.length) {
              buckets[to] = buckets[from];
              delete buckets[from];
              writeConvs(current.chats, { ...current.turns, [conv]: buckets });
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'POST' && segs[1] === 'page-tool') {
            /* Page returns the execution result of a pending tool: sanitized (special-token breaking + 20k truncation) and handed to the engine to continue the turn. Allowed in exhibition mode under the same policy as other session endpoints (tool results are not persisted on this machine, only entering turn memory/the upstream model). */
            const body = (await readJsonBody(req)) as { model?: unknown; callId?: unknown; result?: unknown };
            const model = typeof body.model === 'string' ? body.model : '';
            const callId = typeof body.callId === 'string' ? body.callId : '';
            if (!model || !callId) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvModelCallIdRequired') }));
              return;
            }
            const raw = typeof body.result === 'string' ? body.result : '';
            const result = raw.replace(SPECIAL_TOKEN_RE, (m) => `<\u200b${m.slice(1)}`).slice(0, 20_000);
            const ok = engine?.resolvePageTool(conv, model, callId, result) === true;
            if (!ok) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown callId' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'GET' && segs[1] === 'page-tools') {
            /* Pending page tool calls (for restoring the replay after panel mount/SSE reconnect); without model, returns all columns of this conversation (with column names) */
            const url = new URL(req.url ?? '/', 'http://local');
            const model = url.searchParams.get('model') ?? undefined;
            const calls = engine?.listPendingPageTools(conv, model) ?? [];
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ calls }));
            return;
          }
          if (req.method === 'DELETE') {
            /* Conversation deletion propagation: retire first (abort the conversation's running turn + block further persistence, preventing abort's async tail from recreating the deleted bucket), then clear chats and turns. */
            engine?.retire(conv);
            const current = readConvs();
            if (current === null) {
              res.statusCode = 500;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'convs.json unreadable' }));
              return;
            }
            const chats = [...current.chats].filter((c) => (c as { id?: unknown })?.id !== conv);
            const turns = { ...current.turns };
            delete turns[conv];
            writeConvs(chats, turns);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 404;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /* Engine approval surface (endpoint names kept from the headless era, zero frontend changes): GET ?conv= lists the conversation's in-flight approvals + the shared allowlist (rendered as approval cards when the browser is open, with the allowlist fed into the local allow set); POST /:id { approve, alwaysAllow? } is the user's decision (checking 'always allow' adds the command to the allowlist) and the pending server turn resumes within 1s; POST /allow { command } syncs the browser-side 'always allow' (engine and page share one persisted allowlist). */
      server.middlewares.use('/api/headless/approvals', async (req, res) => {
        try {
          const url = new URL(req.url ?? '/', 'http://local');
          const segs = url.pathname.split('/').filter(Boolean);
          const seg0 = segs[0];
          if (req.method === 'GET' && !seg0) {
            const conv = url.searchParams.get('conv') ?? '';
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({
                approvals: conv ? engine?.listPendingApprovals(conv) ?? [] : [],
                allowed: engine?.listAllowedCommands() ?? [],
                /* Engine truth of conversation-level approval bypass: shown as-is when the page toggle is on */
                bypass: conv ? engine?.isBypassed(conv) ?? false : false,
              }),
            );
            return;
          }
          if (req.method === 'POST' && seg0 === 'allow') {
            const body = (await readJsonBody(req)) as { command?: string };
            const command = String(body.command ?? '').trim();
            if (!command) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvCommandRequired') }));
              return;
            }
            engine?.addAllowedCommand(command);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'POST' && seg0 === 'bypass') {
            const body = (await readJsonBody(req)) as { conv?: string; on?: boolean };
            const conv = String(body.conv ?? '').trim();
            if (!conv) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvConvRequired') }));
              return;
            }
            engine?.setBypass(conv, body.on === true);
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'POST' && seg0) {
            const body = (await readJsonBody(req)) as { approve?: boolean; alwaysAllow?: boolean };
            const ok = engine?.resolveApproval(seg0, body.approve === true, body.alwaysAllow === true) ?? false;
            if (!ok) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: 'unknown approval' }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Chat proxy: POST /api/chat/completions, body: { model: <config id>, ...openai request body }, streaming response passed through as-is. */
      server.middlewares.use('/api/chat/completions', async (req, res) => {
        try {
          const body = await readJsonBody(req);
          /* Troubleshooting discriminator: every request through this middleware leaves a line (hit or not), distinguishing 'request arrived but was not poisoned' from 'request never reached this instance' */
          const sanitized = sanitizeSpecialTokens(body);
          console.log(`[chat-req] model=${String(body.model)} msgs=${body.messages?.length ?? 0} sanitized=${sanitized}`);
          /* Two key sources: models.json entries use the machine-side stored key (unchanged); requests carrying an x-swift-api-key header (exhibition mode puts the conversation token there) take precedence, and in that case a model missing from models.json falls back to the ms default list — the exhibition-mode home page default model goes through api-inference with a token that only exists in browser memory and is nowhere to be found server-side. A masked header ('***', the settings echo mask) is dropped and the MS PAT is resolved server-side instead, so normal mode never round-trips the real token through the browser. */
          const headerKey = req.headers['x-swift-api-key'];
          const rawSessionKey = typeof headerKey === 'string' ? headerKey : '';
          const sessionKey = rawSessionKey === MASK ? '' : rawSessionKey;
          const serverMsToken = String(loadTrainbenchSettings().msToken ?? '').trim();
          const machineConfig = loadModels().find((m) => m.id === body.model);
          /* Exhibition mode: a connection this visitor registered for themselves */
          const ownConfig = machineConfig ? undefined : resolveModel(String(body.model), sessionKey);
          let config = machineConfig ?? ownConfig;
          if (!config && (sessionKey || serverMsToken)) {
            const ms = (await listMsDefaultModels(sessionKey || serverMsToken)).models.find((m) => m.model === body.model);
            if (ms) {
              config = { id: ms.model, baseUrl: MS_INFERENCE_BASE, apiKey: '', model: ms.model };
            }
          }
          if (!config) {
            res.statusCode = 404;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvModelNotRegistered', { id: body.model }) }));
            return;
          }
          /* MS inference endpoints authenticate with the server-resolved MS PAT (settings
             file or MS_TOKEN env); other endpoints keep their own configured key. */
          const isMsInference = config.baseUrl.replace(/\/+$/, '') === MS_INFERENCE_BASE.replace(/\/+$/, '');
          /* twinkle-server gateways take the remote-training credential instead (server key or MS token) */
          /* A connection that carries its own key authenticates with it - a visitor's own connection, or a machine-side one whose endpoint needs its own credential (sending the visitor's ModelScope token to a third-party endpoint only yields a 401). The session token fills the gap for entries without a key: MS default models, and admin entries left keyless so visitors authenticate with their own token. */
          const apiKey =
            config.apiKey || sessionKey || (isMsInference ? serverMsToken : isTwinkleEndpoint(config.baseUrl) ? remoteEndpointPref().apiKey : '');
          const { model: _id, ...openaiBody } = body;
          /* adapter_uri: a LoRA named by the request wins over the connection's default */
          /* The request's choice wins, '' included (the bare base model over a connection default) */
          const adapterUri = openaiBody.adapter_uri !== undefined ? openaiBody.adapter_uri : config.adapterUri;
          const upstreamAbort = new AbortController();
          /* Abort on client disconnect: with an upstream black hole (connection established but the request body is never consumed and no response is returned), the browser eventually gives up/refreshes/closes; without following, the middleware would keep holding the hung upstream fetch and the request body stuck in the send buffer (connection leak). Hook res close (fired on both response completion and disconnect, distinguished by writableEnded; req close on newer node only means the request stream was fully consumed and does not fire on disconnect — verified). The turn executor lives in the engine, so a browser disconnect does not affect turn completion; only connection hygiene matters here. */
          res.on('close', () => {
            upstreamAbort.abort();
          });
          /* Server-side response-header timeout: the preview chain's local proxy keeps its connection to vite alive, so when the browser refreshes/disconnects the proxy does not follow and req close never fires — an upstream black hole can only be aborted by this backstop. Cleared once response headers arrive (a streaming body may legitimately run for minutes; mid-stream stalls are the browser-side watchdog's job). After abort the catch returns 502, and the browser-side streamChat retries 5xx once, so the user does not notice. */
          const UPSTREAM_HEADERS_STALL_MS = 180_000;
          const headersTimer = setTimeout(() => upstreamAbort.abort(), UPSTREAM_HEADERS_STALL_MS);
          const upstream = await fetch(
            `${config.baseUrl.replace(/\/+$/, '')}/chat/completions`,
            {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
              },
              body: JSON.stringify({ ...openaiBody, model: config.model, ...(adapterUri ? { adapter_uri: adapterUri } : {}) }),
              signal: upstreamAbort.signal,
            },
          );
          clearTimeout(headersTimer);
          /* Persist the full request body when upstream rejects (/tmp/chat-reject.jsonl, one per line): the error only blames upstream without naming the field, and the history lives in browser localStorage where the server cannot read it — without persisting there is no way to locate which field hides the poisoned string/odd structure. Debug surface, triggered only on failure. */
          if (!upstream.ok) {
            try {
              const upstreamText = await upstream.clone().text().catch(() => '');
              /* Under TRAINBENCH_HOME (0600), not /tmp: the record holds the whole conversation */
              appendFileSync(
                join(swiftHome(), 'chat-reject.jsonl'),
                JSON.stringify({
                  ts: new Date().toISOString(),
                  model: String(body.model),
                  status: upstream.status,
                  response: upstreamText.slice(0, 1000),
                  sanitized,
                  requestBody: body,
                }) + '\n',
                { encoding: 'utf-8', mode: 0o600 },
              );
            } catch {
              /* Persist failure does not affect forwarding */
            }
          }
          res.statusCode = upstream.status;
          upstream.headers.forEach((v, k) => {
            if (k !== 'content-encoding' && k !== 'transfer-encoding') res.setHeader(k, v);
          });
          if (upstream.body) {
            /* Mid-stream upstream errors (including the abort from following a client disconnect) need an error handler, otherwise it is an unhandled 'error' event; if the target res is dead, destroy it instead of writing on */
            const upstreamStream = Readable.fromWeb(upstream.body as any);
            upstreamStream.on('error', () => {
              try {
                res.destroy();
              } catch {
                /* Target already destroyed: nothing to do */
              }
            });
            upstreamStream.pipe(res);
          } else {
            res.end();
          }
        } catch (e) {
          /* When the browser has disconnected res is no longer writable (the follow-abort lands here): silently give up */
          try {
            if (!res.destroyed) {
              res.statusCode = 502;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: String(e) }));
            }
          } catch {
            /* Write to a destroyed response stream: the client has disconnected, nothing to do */
          }
        }
      });

      /** Search tool config: GET /api/search-config (masked) / POST (save key; empty string or mask = keep the stored value, same convention as model config) / DELETE (clear the key and fall back to the keyless channel). */
      server.middlewares.use('/api/search-config', async (req, res) => {
        try {
          if (req.method === 'GET') {
            const { tavilyKey } = loadSearch();
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ tavilyKey: tavilyKey ? MASK : '' }));
            return;
          }
          /* Read-only in exhibition mode: search.json is a machine-side shared persisted surface just like models.json */
          if (launchMode() === 'expo') {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveConfig') }));
            return;
          }
          if (req.method === 'POST') {
            const body = (await readJsonBody(req)) as { tavilyKey?: string };
            // Same convention as model config: pass empty/mask to keep the old value when editing without re-entering the key
            const prev = loadSearch();
            const tavilyKey =
              body.tavilyKey && body.tavilyKey !== MASK ? body.tavilyKey : prev.tavilyKey ?? '';
            saveSearch({ tavilyKey });
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          if (req.method === 'DELETE') {
            saveSearch({});
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ ok: true }));
            return;
          }
          res.statusCode = 405;
          res.end();
        } catch (e) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Web search proxy: POST /api/search, body { query }. Uses the account quota with a key, otherwise the keyless free channel (rate limited). Response is trimmed to { title, url, content } — raw_content is too long to inject into context. */
      server.middlewares.use('/api/search', async (req, res) => {
        try {
          if (req.method !== 'POST') {
            res.statusCode = 405;
            res.end();
            return;
          }
          const body = (await readJsonBody(req)) as { query?: string };
          if (!body.query) {
            res.statusCode = 400;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvQueryRequired') }));
            return;
          }
          const { tavilyKey } = loadSearch();
          const upstream = await fetch('https://api.tavily.com/search', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...(tavilyKey
                ? { Authorization: `Bearer ${tavilyKey}` }
                : { 'X-Tavily-Access-Mode': 'keyless' }),
            },
            body: JSON.stringify({ query: body.query, max_results: 5 }),
          });
          if (!upstream.ok) {
            // Tavily's error body carries a natural-language explanation (e.g. how to continue when hitting the quota limit); pass it to the frontend as-is
            const text = await upstream.text().catch(() => '');
            let detail = text;
            try {
              detail = JSON.parse(text).detail ?? text;
            } catch {
              /* Non-JSON error body: use it verbatim */
            }
            res.statusCode = 502;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvTavilyFailed', { reason: detail || upstream.status }) }));
            return;
          }
          const data = (await upstream.json()) as {
            results?: { title?: string; url?: string; content?: string }[];
          };
          const results = (data.results ?? []).map((r) => ({
            title: r.title ?? '',
            url: r.url ?? '',
            content: r.content ?? '',
          }));
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ results }));
        } catch (e) {
          res.statusCode = 502;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Agent tool — file read/write: POST /api/tools/fs, body { op, path, content?, root? }. op ∈ list / read / write / edit. Paths are confined to ~/.trainbench/workspace by default; root='swift' confines to the installed swift package root of the current python environment (read-only — the arbitration channel for checking the source when docs fall short); root='external' confines to the user-registered external data roots (read-only — raw data inspection). Escaping any of the three roots is 403, and write/edit on the two read-only roots are always 403. */
      server.middlewares.use('/api/tools/fs', async (req, res) => {
        try {
          if (req.method !== 'POST') {
            res.statusCode = 405;
            res.end();
            return;
          }
          const body = (await readJsonBody(req)) as {
            op?: string;
            path?: string;
            content?: string;
            oldString?: string;
            newString?: string;
            replaceAll?: boolean;
            root?: 'workspace' | 'swift' | 'external';
            /* Line range for read (1-based offset + line count; whole file when omitted, used by the edit anchor flow) */
            offset?: number;
            limit?: number;
            /* grep: regex + hit count limit */
            pattern?: string;
            maxResults?: number;
            /* profile: which field's value distribution to compute (optional) */
            field?: string;
          };
          let abs: string | null;
          let baseRoot: string;
          if (body.root === 'external') {
            /* Exhibition mode: the registered roots belong to the host machine, not to the visitors */
            if (launchMode() === 'expo') {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvExpoNoExternalRoots') }));
              return;
            }
            abs = confineExternal(body.path ?? '');
            if (!abs) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPathOutsideExternalRoots') }));
              return;
            }
            baseRoot = externalRootOf(abs) ?? abs;
          } else {
            if (body.root === 'swift') {
              const swiftEnv = await probeSwiftEnv();
              if (!swiftEnv) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvSwiftSourceUnavailable') }));
                return;
              }
              /* swift.__file__ is the package's __init__.py; the package root is its parent directory */
              baseRoot = dirname(swiftEnv.path);
            } else {
              baseRoot = workspaceRoot();
              if (!existsSync(baseRoot)) mkdirSync(baseRoot, { recursive: true });
            }
            abs = confineTo(baseRoot, body.path ?? '');
            if (!abs || !withinRealRoots(abs, [baseRoot])) {
              res.statusCode = 403;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPathOutsideAllowedRoots') }));
              return;
            }
          }
          /* Exhibition mode: the workspace is one directory shared by every visitor, so nothing is written or edited here (the engine drops the write tools too; this rejects direct calls) */
          if (launchMode() === 'expo' && (body.op === 'write' || body.op === 'edit')) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoSaveFile') }));
            return;
          }
          /* Exhibition mode: the session directories hold every visitor's orchestration declaration and run log, so they are not readable through the shared workspace (grep skips the directory below) */
          if (
            launchMode() === 'expo'
            && !!abs
            && withinRealRoots(abs, [join(workspaceRoot(), 'workflow-sessions')])
          ) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoSessionDirClosed') }));
            return;
          }
          /* The swift source root and external data roots are read-only: only list / read allowed */
          if (
            (body.root === 'swift' || body.root === 'external') &&
            (body.op === 'write' || body.op === 'edit')
          ) {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({
                error: body.root === 'swift' ? 'swift 安装源码是只读的' : '外部数据目录是只读的',
              }),
            );
            return;
          }
          if (body.op === 'list') {
            if (!existsSync(abs) || !statSync(abs).isDirectory()) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNotDir', { path: body.path }) }));
              return;
            }
            const entries = readdirSync(abs).map((name) => ({
              name,
              dir: statSync(join(abs, name)).isDirectory(),
            }));
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ entries }));
            return;
          }
          if (body.op === 'read') {
            if (!existsSync(abs) || statSync(abs).isDirectory()) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNotFile', { path: body.path }) }));
              return;
            }
            /* Line-range read: streams a slice of large files (GB-scale data), not bound by the 512KB whole-read limit */
            const wantRange = Number.isInteger(body.offset) || Number.isInteger(body.limit);
            if (wantRange) {
              const offset = Number.isInteger(body.offset) && Number(body.offset) > 0 ? Number(body.offset) : 1;
              const limit =
                Number.isInteger(body.limit) && Number(body.limit) > 0 ? Math.min(Number(body.limit), 2000) : 200;
              const r = await readLines(abs, offset, limit);
              res.setHeader('Content-Type', 'application/json');
              res.end(
                JSON.stringify({
                  content: r.lines.join('\n'),
                  lines: r.lines.length,
                  offset,
                  reachedEnd: r.reachedEnd,
                }),
              );
              return;
            }
            if (statSync(abs).size > 512 * 1024) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvFileTooLarge') }));
              return;
            }
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ content: readFileSync(abs, 'utf-8') }));
            return;
          }
          if (body.op === 'grep') {
            const pattern = String(body.pattern ?? '');
            if (!pattern) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvGrepNeedsPattern') }));
              return;
            }
            let re: RegExp;
            try {
              re = new RegExp(pattern);
            } catch (e) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvInvalidRegex', { reason: String(e) }) }));
              return;
            }
            if (!existsSync(abs)) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvPathNotFound', { path: body.path }) }));
              return;
            }
            const maxResults =
              Number.isInteger(body.maxResults) && Number(body.maxResults) > 0
                ? Math.min(Number(body.maxResults), 200)
                : 50;
            const state = { matches: [] as string[], scanned: 0, truncated: false, deadline: Date.now() + 8000 };
            /* Hit paths are relative to the root — the model can pass them straight back as read_file's path */
            await grepFiles(
              re,
              baseRoot,
              body.path ?? '.',
              maxResults,
              state,
              /* Exhibition mode: a whole-workspace search must not walk into the other visitors' session directories */
              launchMode() === 'expo' && baseRoot === workspaceRoot() ? ['workflow-sessions'] : [],
            ).catch(() => {
              state.truncated = true;
            });
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({
                matches: state.matches.slice(0, maxResults),
                truncated: state.truncated,
                scanned: state.scanned,
              }),
            );
            return;
          }
          if (body.op === 'profile') {
            if (!existsSync(abs) || statSync(abs).isDirectory()) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNotFile', { path: body.path }) }));
              return;
            }
            const ext = extname(abs).toLowerCase();
            const field = body.field !== undefined ? String(body.field) : undefined;
            if (ext === '.csv' || ext === '.tsv' || ext === '.jsonl') {
              const r = await profileFile(abs, field);
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify(r));
              return;
            }
            if (ext === '.json') {
              /* Whole-read profile for small JSON (array of objects); large JSON has no fixed structure, so point to line-range reads */
              if (statSync(abs).size > 512 * 1024) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvJsonTooLarge') }));
                return;
              }
              let data: unknown;
              try {
                data = JSON.parse(readFileSync(abs, 'utf-8'));
              } catch (e) {
                res.statusCode = 400;
                res.setHeader('Content-Type', 'application/json');
                res.end(JSON.stringify({ error: tStatic('api.srvJsonParseFailed', { reason: String(e) }) }));
                return;
              }
              const records = Array.isArray(data) ? data.filter((x) => x && typeof x === 'object') : [data];
              const columns: string[] = [];
              for (const rec of records.slice(0, 500))
                for (const k of Object.keys(rec as Record<string, unknown>)) if (!columns.includes(k)) columns.push(k);
              const r: ProfileResult = {
                sizeBytes: statSync(abs).size,
                rows: records.length,
                badRows: Array.isArray(data) ? data.length - records.length : 0,
                columns,
                samples: records.slice(0, PROFILE_SAMPLE_COUNT).map((rec) => {
                  const s = JSON.stringify(rec);
                  return s.length > 500 ? `${s.slice(0, 500)}…` : s;
                }),
                truncated: false,
              };
              if (field !== undefined && field !== '') {
                const counts = new Map<string, number>();
                for (const rec of records) {
                  const v = String((rec as Record<string, unknown>)[field]);
                  counts.set(v, (counts.get(v) ?? 0) + 1);
                }
                r.fieldStats = {
                  distinct: counts.size,
                  truncated: counts.size >= PROFILE_STATS_CAP,
                  top: [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, PROFILE_TOP_N),
                };
              }
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify(r));
              return;
            }
            res.statusCode = 400;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvProfileUnsupportedFile') }));
            return;
          }
          if (body.op === 'edit') {
            const oldString = String(body.oldString ?? '');
            const newString = String(body.newString ?? '');
            if (!oldString) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvOldStringEmpty') }));
              return;
            }
            if (oldString === newString) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvEditNoop') }));
              return;
            }
            if (!existsSync(abs) || statSync(abs).isDirectory()) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(JSON.stringify({ error: tStatic('api.srvNotFile', { path: body.path }) }));
              return;
            }
            const content = readFileSync(abs, 'utf-8');
            const count = content.split(oldString).length - 1;
            if (count === 0) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(
                JSON.stringify({ error: tStatic('api.srvEditAnchorMissing') }),
              );
              return;
            }
            /* Uniqueness guard: silently changing the first of two identical anchors is a wrong edit; report the count so the model widens the anchor */
            if (!body.replaceAll && count !== 1) {
              res.statusCode = 400;
              res.setHeader('Content-Type', 'application/json');
              res.end(
                JSON.stringify({ error: tStatic('api.srvEditAnchorAmbiguous', { count }) }),
              );
              return;
            }
            const next = body.replaceAll
              ? content.split(oldString).join(newString)
              : content.replace(oldString, newString);
            writeFileSync(abs, next, 'utf-8');
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({ bytes: Buffer.byteLength(next, 'utf-8'), replaced: body.replaceAll ? count : 1 }),
            );
            return;
          }
          if (body.op === 'write') {
            const content = String(body.content ?? '');
            mkdirSync(resolve(abs, '..'), { recursive: true });
            writeFileSync(abs, content, 'utf-8');
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ bytes: Buffer.byteLength(content, 'utf-8') }));
            return;
          }
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: tStatic('api.srvInvalidOp') }));
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });

      /** Agent tool — shell: POST /api/tools/shell, body { cmd, ack? }. Read-only allowlisted commands run directly; others first return needApproval so the frontend shows an approval card, and only a resend with ack after the user clicks allow actually executes (cwd pinned to the workspace). */
      server.middlewares.use('/api/tools/shell', async (req, res) => {
        try {
          if (req.method !== 'POST') {
            res.statusCode = 405;
            res.end();
            return;
          }
          const body = (await readJsonBody(req)) as { cmd?: string; ack?: boolean };
          /* Exhibition mode: the approval card is answered by the visitor and the runtime machine is shared by every visitor, so no command runs here at all - the read-only white list included (env/cat expose the machine's files and tokens). The engine drops the tool in this mode too; this rejects direct calls */
          if (launchMode() === 'expo') {
            res.statusCode = 403;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvExpoNoShell') }));
            return;
          }
          if (!body.cmd || typeof body.cmd !== 'string') {
            res.statusCode = 400;
            res.setHeader('Content-Type', 'application/json');
            res.end(JSON.stringify({ error: tStatic('api.srvCmdRequired') }));
            return;
          }
          const verdict = classifyShell(body.cmd);
          if (!verdict.safe && !body.ack) {
            res.setHeader('Content-Type', 'application/json');
            /* command = the command name (first token); the frontend approval card's 'always allow in this session' is keyed on it */
            res.end(JSON.stringify({ needApproval: true, reason: verdict.reason, command: verdict.command }));
            return;
          }
          const r = await execShell(body.cmd);
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify(r));
        } catch (e) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: String(e) }));
        }
      });
    },
  };
}

/* Who may reach TrainBench (no login). By default only this machine. TRAINBENCH_ALLOWED_HOSTS lists the
 * clients that may connect, comma-separated: an IP matches the address the request comes from (a request
 * through a reverse proxy carries the proxy's address), a host name matches the request's Host header
 * (vite refuses other host names). A list opens the listen address; TRAINBENCH_HOST pins it instead.
 * 'true', TRAINBENCH_HOST=0.0.0.0 or `--host 0.0.0.0` listens for everyone and logs a warning. */
const allowedClients = String(process.env.TRAINBENCH_ALLOWED_HOSTS ?? '')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const anyoneMayConnect = process.env.TRAINBENCH_ALLOWED_HOSTS?.trim() === 'true';
const allowedClientIps = new Set(allowedClients.filter((entry) => isIP(entry) !== 0));
const extraAllowedHosts = allowedClients.filter((entry) => isIP(entry) === 0);

const isLoopbackListen = (host: boolean | string | undefined): boolean =>
  !host || host === 'localhost' || host === '127.0.0.1' || host === '::1';

function clientMayConnect(req: IncomingMessage): boolean {
  /* Only a list that names client IPs filters by address: a host-name list is already enforced by vite */
  if (allowedClientIps.size === 0) return true;
  if (extraAllowedHosts.includes((req.headers.host ?? '').split(':')[0])) return true;
  const address = (req.socket.remoteAddress ?? '').replace(/^::ffff:/i, '');
  return address === '::1' || address.startsWith('127.') || allowedClientIps.has(address);
}

const isExpo = launchMode() === 'expo';

/* Expo is a deployed read-only UI, not a development session. Reverse proxies used by HF/ModelScope
 * Spaces drop idle WebSockets; Vite treats that abnormal close as a server restart and reloads the page.
 * Do not inject its HMR client at all (ws=false alone only leaves connection errors in the console).
 * TrainBench's live conversation stream uses HTTP SSE and does not depend on Vite HMR. */
function expoStaticClientPlugin(): Plugin {
  return {
    name: 'trainbench:expo-static-client',
    transformIndexHtml: {
      order: 'post',
      handler(html) {
        return isExpo
          ? html.replace(/\s*<script\b[^>]*\bsrc=["']\/@vite\/client["'][^>]*><\/script>/g, '')
          : html;
      },
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), swiftApiPlugin(), expoStaticClientPlugin()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    host: process.env.TRAINBENCH_HOST || (allowedClients.length > 0 && !anyoneMayConnect ? true : '127.0.0.1'),
    port: 5180,
    strictPort: false,
    allowedHosts: anyoneMayConnect ? true : extraAllowedHosts,
    ...(isExpo
      ? {
          // Deployed expo instances never edit source through the browser. Avoid both proxy-disconnect
          // reloads and full reloads from runtime artifacts written outside the source tree.
          hmr: false,
          ws: false,
          watch: null,
        }
      : {
          // fs.inotify.max_user_watches is only 8192 on this machine and already used up by large-repo indexers,
          // so inotify would crash with ENOSPC. TrainBench has few files of its own; polling is more robust.
          watch: {
            usePolling: true,
            interval: 400,
            /* Temp artifacts dropped by swift.dev in cwd (two forms: swift.dev.model.loader.base and an mmap-held .efc_..._swift.dev.model.loader.base variant with a random prefix): the root cause is fixed at task spawn's cwd, but legacy tasks started before the cwd change and adopted orphan deployments still write such files periodically with the TrainBench root as cwd, and the polling watch would treat them as source changes and trigger a full page reload (periodic white-screen flicker). Use a regex rather than a glob: the variant file starts with a dot and glob * does not match dotfiles by default. Source lives under src/, so a path containing 'swift.dev.' can only be this kind of artifact — no false positives. */
            ignored: ['**/node_modules/**', '**/dist/**', '**/.git/**', /swift\.dev\./],
          },
        }),
  },
});

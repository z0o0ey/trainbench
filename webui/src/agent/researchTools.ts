// Copyright (c) ModelScope Contributors. All rights reserved.

import {
  createResearch,
  getResearch,
  updateResearch,
  type ResearchIteration,
  type ResearchTrainConfig,
} from '../api/research';
import { installChallenger, listChallengers } from '../api/challenger';
import { startDeploy } from '../api/deploy';
import { startExport } from '../api/export';
import { pruneCheckpoints, startTrain } from '../api/train';
import { defineTool, type AgentTool } from './tools';
import { apiBase } from '../api/base';
import { tStatic } from '../i18n/static';

/* Flags owned by the training executor (output_dir/model/dataset/tuner etc.): TrainBench composes these CLI keys itself when starting a task; same-named keys in params produce duplicated argv that the parser rejects as a conflict. start_train strips them when merging the snapshot and call args - legacy dirty snapshots self-heal at this layer too. */
const TRAIN_OWNED_KEYS = new Set([
  /* Must be updated in sync with the same-named set in vite.config.ts (front/back cannot share imports; missing either side silently disables the owned-key defense) */
  'model', 'dataset', 'val_dataset', 'tuner', 'external_plugins', 'nproc_per_node', 'output_dir',
]);

/** Research agent tool surface: interview convergence (create_research), record maintenance (update_research), checkpoint query (list_checkpoints), in-loop training start (start_train, with approval), Challenger component library (list/install). RESEARCH_GUIDE, a peer of WORKBENCH_GUIDE, is exported below and injected by ChatPage in Auto Research mode. The execution plane all goes through vite middleware; the watcher handles state transitions and events. */

/* Research behavior guide (standing injection in Auto Research mode). Four interview steps + guardrails - metrics are unrestricted but must be mechanically executable (frozen data + scoring method + threshold + direction); evaluation cost is a design obligation; Challenger components first, inheritance second, writing from scratch last. */
export const RESEARCH_GUIDE = [
  '## Auto Research guide',
  '- Interview converges in four steps: (1) goal and data status (where the raw data lives, what format); (2) the success criterion quantified as a metric - it must be mechanically executable: frozen held-out eval data + scoring method (evalscope benchmark or a custom scoring script) + threshold + direction; for subjective criteria propose a rubric and have the user confirm it. Evaluation cost is a design obligation: sample size (limit), evaluation timing and benchmark size are all trade-offs - prefer small and fast. (3) Evaluation timing, choose one: during = the built-in eval during training saves one model load (for small data); parallel = evaluate while training when spare cards exist, to see mid-run trends; checkpoint = evaluate the latest ckpt after training (default). (4) Budget (max iterations) and the decision rule: reached -> finish / not reached -> Challenger iteration / budget exhausted or plateau -> report to the user.',
  '- After the interview use create_research to create the Auto Research session (it then suspends during training and events wake you automatically), prepare the first data version (preprocessing script via run_script / Challenger components), and once the data is ready start the first training round with start_train (a start approval is shown once).',
  '- Boundary between launch forms: iteration training inside the Auto Research loop uses start_train (starts after approval, events continue automatically); ordinary requests the user makes outside the Auto Research loop (small talk, questions, one-off task creation) always go through create_* - the "go to view" button lets the user navigate and click start; never start on the user\'s behalf and never bypass it with a background script. Escalate to direct execution only when the user explicitly says "start it directly / no need to wait for my confirmation".',
  '- Align the training method with the user during the interview: SFT, preference-pair training (start_train task_type=rl with dpo etc., building chosen/rejected from trajectories or multiple attempts at the same prompt) and online RL (grpo etc., which needs a reward in the training loop - the orm channel or a verifier, a different thing from the Auto Research metric) are all in scope. Auto Research evaluation is always done offline on checkpoints after training and need not be embedded in the training loop. For code rather than CLI, use the run_* entries of swift.dev.recipe (read_skill recipe-guide.md).',
  '- Before a turn ends you must be in one of three states, otherwise Auto Research stalls and nobody wakes you: (1) a background task is in flight (run_script script / start_train training - the terminal event wakes you automatically); (2) an approval card is waiting for the user (triggered by calling the tool directly, e.g. start_train - do not say "waiting for approval" in text: that shows no card and produces no event); (3) Auto Research has reached a terminal state (done / escalated / stopped) with a summary given. Decisions the user must make go into the reply as questions, but actions that can advance this turn (run a script, start training) are always launched first. After launching a background script the turn wraps up and waits for the wakeup - do not stay in the turn polling read_script_log; it is for interim diagnosis only (suspected drift or failure attribution). Every poll is a full LLM round that replays the whole conversation - a 35-minute training window polled every minute burns ~35 full-history rounds of tokens; the server enforces this: after 4 same-target status queries in one turn the rest are cut off with a poll-guard receipt and the turn ends - the wakeup event is free.',
  '- Every iteration record a note with update_research (what changed, why) and maintain the iterations array incrementally (send only the entries you change as iterations_upsert; the server merges by index and untouched fields survive as-is - never echo the whole array back). The record info carried in event text is authoritative on the server: the update receipt carries a ledger digest for re-anchoring.',
  '- When the metric uses custom scoring (metric_kind=custom): the training-completion event hands evaluation back to you - run your own scoring script on the latest checkpoint with run_script (the script completion notifies automatically), write the score into that iteration\'s score, and judge success against the threshold yourself; evalscope benchmarks are evaluated automatically by the platform.',
  '- Challenger data-generation components first: list_challengers shows the available components, install_challenger installs one into the workspace, then run it with run_script (with args); only when unsuitable read the component source with read_file and inherit/modify it with edit_file. Guardrails cannot be removed: the eval set is frozen (generation components never read eval data); new data must land in a new version directory; generated data must pass row-level validation before training.',
  '- Batch independent tool calls: issue every read-style call whose input does not depend on a pending result (read_task_log, read_script_log, read_file, list_checkpoints, env_info, list_challengers) in the same turn as parallel tool calls - each turn replays the whole history to the model, so one turn carrying three calls costs roughly a third of three turns. Only calls whose input depends on a previous result (read then write, score then record) wait for the next turn.',
  '- Keep the research surface bounded; do not turn Auto Research into source archaeology: swift templates/losses/data pipelines are existing framework capabilities - trust and use them directly; do not read_swift_source to self-verify internal behavior. Data validation stops at three checks (encodable, carries supervision tokens, within max_length). Evaluation benchmarks present in the dataset registry are left to the platform (evalscope); only metrics the platform lacks get a custom scoring script. When investigative scripts (probes/audits) exceed three or four, stop and advance the main training line first.',
  '- Milestones must be recorded: after each completed data version (constructed + validated) and each key diagnostic conclusion, record it in iterations with update_research (index/dataVersion/note alone are fine) before moving on - the Auto Research page\'s progress visibility, recovery after a stall and stall-wakeup localization all depend on this record; working without recording hides the progress.',
  '- Persist pitfalls and conclusions in workspace/EXPERIMENTS.md: once a root cause is confirmed by troubleshooting, prepend three lines "symptom / root cause / fix" to the top of the file (read then rewrite, or insert at the top with edit_file); when Auto Research wraps up also record the experimental conclusions (data version x score x trade-offs). The head of this file is injected into your context permanently and carries across Auto Research sessions - read it before starting a new iteration to avoid repeating a fixed pitfall.',
  '- On training failure or loss of contact, check the resume point with list_checkpoints first and prefer --resume_from_checkpoint (pass resume_from_checkpoint=<absolute ckpt path> in the start_train params); when the log tail embedded in the event is not enough, read deeply with read_task_log for attribution; on repeated failures or no resume point, stop and report.',
  '- Reporting and wrap-up also go through the conversation: a success summary (final checkpoint path, per-round scores, data version lineage), and deploy_checkpoint can deploy the best checkpoint as a chat service (LoRA needs no merge; the chat page can talk to it once ready) or export_checkpoint can solidify / push it to the Hub; when the budget is exhausted give a judgment (a data problem or the limit of the approach). Auto Research can be stopped at any time on the "Auto Research" page.',
].join('\n');

/** Research toolset (mounted by the home page in Auto Research mode; conv/model come from the current conversation and selected model column) */
export function researchTools(conv: string, model: string, expo = false): AgentTool[] {
  const str = (v: unknown): string => String(v ?? '').trim();

  const create = defineTool(
    {
      type: 'function',
      function: {
        name: 'create_research',
        description:
          'Create the Auto Research session once the interview has converged: the session then suspends during training, and training/evaluation state transitions wake you with events to continue deciding. ' +
          'Call it only with a short name and every evaluation element in place (see the guide): quantified metric, evaluation timing, threshold/direction, budget. The short name is the list title - make it self-explanatory',
        parameters: {
          type: 'object',
          properties: {
            name: { type: 'string', description: 'Short name of the Auto Research (2-16 chars, self-explanatory, e.g. "math reasoning distillation comparison") - the title of the Auto Research list; put the full goal in goal' },
            goal: { type: 'string', description: 'Goal of the Auto Research (one sentence; quoted on the Auto Research page and in events)' },
            base_model: { type: 'string', description: 'Base model to train (hub id or local path)' },
            eval_mode: {
              type: 'string',
              enum: ['during', 'checkpoint', 'parallel'],
              description: 'Evaluation timing: during = built-in eval during training; checkpoint = evaluate the latest ckpt after training (default); parallel = evaluate while training when spare cards exist',
            },
            eval_dataset: {
              type: 'string',
              description:
                'Evaluation data. The evalscope channel requires the exact registry name (query the "available benchmarks" section of the env_info tool for the full list; after choosing, env_info {"benchmark":"name"} gives that benchmark\'s subset ranges; lowercase underscore form, e.g. live_code_bench / humaneval / mbpp / gsm8k) - limit is a separate ' +
                'argument; for a specific version/subset write it as an "exact name (subset)" annotation (e.g. live_code_bench (release_v6)); ' +
                'the platform splits it into the registry name + subset_list and passes them through with --eval_dataset_args without losing meaning. Custom held-out datasets ' +
                'go through the custom scoring channel.',
              },
metric_name: {
              type: 'string',
              description: 'Scoring metric name: the metric name in the evalscope report (e.g. mean_acc / acc); for custom scoring, the metric name of the scoring output',
            },
            metric_kind: { type: 'string', enum: ['evalscope', 'custom'], description: 'Default evalscope; custom = custom scoring with a judge component etc.' },
            threshold: { type: 'number', description: 'Success threshold' },
            direction: { type: 'string', enum: ['higher', 'lower'], description: 'Whether higher is better (default) or lower is better' },
            eval_limit: { type: 'integer', description: 'Max eval sample count (runtime trade-off; omitted = all)' },
            max_iterations: { type: 'integer', description: 'Budget: max iteration count (default 3)' },
            train_config: {
              type: 'object',
              description:
                'First-round training config (optional; when omitted it is snapshotted automatically from the first task the user starts manually on the training page): ' +
                '{ task_type, tuner, params: {flag: value}, gpus?: [card ids], gpu_count?, ray_address?, plugins? }',
              properties: {
                task_type: { type: 'string', enum: ['sft', 'pt', 'rl'] },
                tuner: { type: 'string', enum: ['full', 'lora', 'trainable_tokens'] },
                params: { type: 'object', description: 'Training knobs, key = CLI flag name' },
                gpus: { type: 'array', items: { type: 'integer' }, description: 'Local card id list' },
                gpu_count: { type: 'integer', description: 'Declared card count (no specific cards; mutually exclusive with gpus)' },
                ray_address: { type: 'string', description: 'Ray cluster address (effective when params.mode=ray): connect to an existing cluster, empty = local cluster auto' },
                plugins: { type: 'array', items: { type: 'string' } },
              },
            },
          },
          required: ['name', 'goal', 'base_model', 'eval_dataset', 'metric_name', 'threshold'],
        },
      },
    },
    async (args) => {
      try {
        const tc = (args.train_config ?? {}) as Record<string, unknown>;
        const params: Record<string, string | number | boolean> = {};
        for (const [k, v] of Object.entries((tc.params ?? {}) as Record<string, unknown>)) {
          if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
        }
        const session = await createResearch({
          convId: conv,
          modelId: model,
          /* Short name is required (schema required): without pass-through the model's chosen name is silently dropped and the list falls back to the long goal */
          name: str(args.name),
          goal: str(args.goal),
          baseModel: str(args.base_model),
          evalPlan: {
            mode: (args.eval_mode === 'during' || args.eval_mode === 'parallel' ? args.eval_mode : 'checkpoint') as
              | 'during'
              | 'checkpoint'
              | 'parallel',
            metric: {
              kind: args.metric_kind === 'custom' ? 'custom' : 'evalscope',
              dataset: str(args.eval_dataset),
              metricName: str(args.metric_name),
              ...(Number.isInteger(args.eval_limit) && Number(args.eval_limit) > 0
                ? { limit: Number(args.eval_limit) }
                : {}),
            },
            threshold: Number(args.threshold),
            direction: args.direction === 'lower' ? 'lower' : 'higher',
          },
          budget: {
            maxIterations:
              Number.isInteger(args.max_iterations) && Number(args.max_iterations) > 0 ? Number(args.max_iterations) : 3,
          },
          ...(str(tc.task_type) || Object.keys(params).length || Array.isArray(tc.gpus)
            ? {
                trainConfig: {
                  taskType: tc.task_type === 'pt' || tc.task_type === 'rl' ? tc.task_type : 'sft',
                  tuner: tc.tuner === 'full' || tc.tuner === 'trainable_tokens' ? tc.tuner : 'lora',
                  params,
                  ...(Array.isArray(tc.gpus)
                    ? { gpus: tc.gpus.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0) }
                    : {}),
                  ...(Number.isInteger(tc.gpu_count) && Number(tc.gpu_count) > 0 ? { gpuCount: Number(tc.gpu_count) } : {}),
                  ...(typeof tc.ray_address === 'string' && tc.ray_address.trim() ? { rayAddress: tc.ray_address.trim() } : {}),
                  ...(Array.isArray(tc.plugins) ? { plugins: tc.plugins.map(String).filter(Boolean) } : {}),
                } satisfies ResearchTrainConfig,
              }
            : {}),
        });
        return [
          `Auto Research session created: ${session.id} (status preparing). Visible on the "Auto Research" page.`,
          `Next: prepare the first data version -> start_train for the first round (one start approval is shown) -> update_research to attach iterations_upsert[{index:0, train_task_id, data_version}] and set training.`,
          `During training you are woken by events automatically (completion -> automatic evaluation; failure / loss of contact -> with logs); event-driven decisions all return to this session.`,
        ].join('\n');
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const update = defineTool(
    {
      type: 'function',
      function: {
        name: 'update_research',
        description:
          'Maintain the Auto Research session: append/update iteration entries (incremental: send only the entries you change via iterations_upsert; the server merges by index and untouched fields survive as-is), set the status, update the training config or the budget. ' +
          'Every iteration must record a note (what changed, why)',
        parameters: {
          type: 'object',
          properties: {
            session_id: { type: 'string', description: 'Auto Research session id' },
            name: { type: 'string', description: 'Short name of the Auto Research (when the user asks to rename it; 2-16 chars, self-explanatory)' },
            status: {
              type: 'string',
              enum: ['preparing', 'training', 'evaluating', 'deciding', 'done', 'escalated', 'stopped'],
              description: 'New status (set after event decisions: training started -> training; finished -> done; budget exhausted -> escalated)',
            },
            iterations_upsert: {
              type: 'array',
              description: 'Incremental iteration updates: only the entries you change, merged by index on the server (a new index creates the entry; fields not mentioned keep their current value - watcher fields evaluated_ckpt/last_eval_step are server-owned, never echo them)',
              items: {
                type: 'object',
                properties: {
                  index: { type: 'integer' },
                  data_version: { type: 'string', description: 'Data version of this round (workspace path)' },
                  train_task_id: { type: 'string' },
                  eval_task_id: { type: 'string' },
                  score: { type: 'number' },
                  note: { type: 'string', description: 'What changed this round and why' },
                },
                required: ['index'],
              },
            },
            train_config: { type: 'object', description: 'Training config snapshot (same shape as create_research; start_train reuses it)' },
            max_iterations: { type: 'integer', description: 'Adjust the budget cap' },
          },
          required: ['session_id'],
        },
      },
    },
    async (args) => {
      try {
        const id = str(args.session_id);
        const tc = (args.train_config ?? null) as Record<string, unknown> | null;
        const params: Record<string, string | number | boolean> = {};
        if (tc) {
          for (const [k, v] of Object.entries((tc.params ?? {}) as Record<string, unknown>)) {
            if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
          }
        }
        /* Incremental upsert: entries not sent keep their server-side value (incl. the watcher dedupe fields, which the tool no longer asks for) */
        const iterationsUpsert: Array<Partial<ResearchIteration> & { index: number }> | undefined = Array.isArray(
          args.iterations_upsert,
        )
          ? (args.iterations_upsert as Record<string, unknown>[])
              .filter((x) => x && Number.isInteger(x.index))
              .map((x) => ({
                index: Number(x.index),
                ...(str(x.data_version) ? { dataVersion: str(x.data_version) } : {}),
                ...(str(x.train_task_id) ? { trainTaskId: str(x.train_task_id) } : {}),
                ...(str(x.eval_task_id) ? { evalTaskId: str(x.eval_task_id) } : {}),
                ...(x.score !== null && x.score !== undefined && x.score !== '' && Number.isFinite(Number(x.score))
                  ? { score: Number(x.score) }
                  : {}),
                ...(str(x.note) ? { note: str(x.note) } : {}),
              }))
          : undefined;
        /* Terminal-state save reminder: the server returns it in the response when entering a terminal state with a linked script (the only delivery channel for self-driven research); spliced into the receipt so the model's reply carries the script page link in the same turn */
        let saveHint = '';
        const s = await updateResearch(id, {
          /* Binding follows maintenance actions: this tool is attached to the current conversation/column; rebinding routes training/script completion events here (when the user switches conversations, wakeups no longer go to the old one) */
          convId: conv,
          modelId: model,
          ...(typeof args.status === 'string' ? { status: args.status as never } : {}),
          ...(str(args.name) ? { name: str(args.name) } : {}),
          ...(iterationsUpsert ? { iterationsUpsert } : {}),
          ...(Number.isInteger(args.max_iterations) && Number(args.max_iterations) > 0
            ? { budget: { maxIterations: Number(args.max_iterations) } }
            : {}),
          ...(tc
            ? {
                trainConfig: {
                  taskType: tc.task_type === 'pt' || tc.task_type === 'rl' ? tc.task_type : 'sft',
                  tuner: tc.tuner === 'full' || tc.tuner === 'trainable_tokens' ? tc.tuner : 'lora',
                  params,
                  ...(Array.isArray(tc.gpus)
                    ? { gpus: tc.gpus.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0) }
                    : {}),
                  ...(Number.isInteger(tc.gpu_count) && Number(tc.gpu_count) > 0 ? { gpuCount: Number(tc.gpu_count) } : {}),
                  ...(typeof tc.ray_address === 'string' && tc.ray_address.trim() ? { rayAddress: tc.ray_address.trim() } : {}),
                  ...(Array.isArray(tc.plugins) ? { plugins: tc.plugins.map(String).filter(Boolean) } : {}),
                } satisfies ResearchTrainConfig,
              }
            : {}),
        }, {
          onScriptSaveHint: (h) => {
            saveHint = h;
          },
        });
        return [
          `Updated: ${s.id} status ${s.status}, ${s.iterations.length} iterations.`,
          /* Ledger digest: the tool no longer echoes the whole array, so this is the model's re-anchoring view of the server-side record */
          ...s.iterations.map(
            (x) => `- iter${x.index} data ${x.dataVersion ?? '-'} score=${x.score ?? '-'} · ${(x.note ?? '').slice(0, 40)}`,
          ),
          saveHint,
        ]
          .filter(Boolean)
          .join('\n');
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const checkpoints = defineTool(
    {
      type: 'function',
      function: {
        name: 'list_checkpoints',
        description:
          'List the checkpoints a training task has produced (v5 shape v<N>-<timestamp>, newest first). ' +
          'Use it for resume (--resume_from_checkpoint) and for judging training progress',
        parameters: {
          type: 'object',
          properties: { train_task_id: { type: 'string', description: 'Training task id' } },
          required: ['train_task_id'],
        },
      },
    },
    async (args) => {
      try {
        /* The engine (node) side uses this tool too: relative paths are not resolvable in node fetch, so apiBase is mandatory */
        const res = await fetch(
          `${apiBase()}/api/train/${encodeURIComponent(str(args.train_task_id))}/checkpoints`,
        );
        if (!res.ok) return `Read failed: ${(await res.json().catch(() => ({}))).error ?? res.status}`;
        const { checkpoints, resumeFrom, remote, warning } = (await res.json()) as {
          checkpoints: Array<{ name: string; path: string; mtimeMs: number }>;
          resumeFrom?: string;
          remote?: boolean;
          warning?: string;
        };
        if (remote && !checkpoints.length) {
          return warning ?? 'Remote-shaped training: checkpoints live on the server side and cannot be enumerated locally.';
        }
        if (!checkpoints.length) {
          return '(no checkpoints yet - check the save_steps/save_strategy settings or whether training has reached a save point)';
        }
        /* Facts + suggested action in one return: the list carries paths and ages, with a copy-paste resume template at the end */
        const now = Date.now();
        const lines = checkpoints.map((c) => {
          const days = (now - c.mtimeMs) / 86_400_000;
          const age = days >= 1 ? ` (${Math.floor(days)} days ago)` : '';
          return `- ${c.name}  ${c.path}${age}`;
        });
        const hint = resumeFrom
          ? `\nThe latest checkpoint can be resumed directly: pass resume_from_checkpoint=${resumeFrom} in the start_train params` +
            ' (or the same value as CLI --resume_from_checkpoint).'
          : '';
        return `${lines.join('\n')}${hint}${remote ? `\n${warning ?? ''}` : ''}`;
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const pruneCheckpointsTool = defineTool(
    {
      type: 'function',
      function: {
        name: 'prune_checkpoints',
        description:
          'Prune the old checkpoints of a training task (keep the newest N, delete the rest) - the way out when the disk runs tight. ' +
          'Deleted ones cannot be recovered; resume only needs the latest checkpoint, older ones are usually safe to prune',
        parameters: {
          type: 'object',
          properties: {
            train_task_id: { type: 'string', description: 'Training task id' },
            keep: { type: 'integer', description: 'How many of the newest to keep (default 1)' },
          },
          required: ['train_task_id'],
        },
      },
    },
    async (args) => {
      try {
        const { pruned, kept } = await pruneCheckpoints(str(args.train_task_id), Number(args.keep) || 1);
        return pruned.length
          ? `Deleted ${pruned.length} old checkpoints: ${pruned.join(', ')}. Kept: ${kept.join(', ') || '(none)'}`
          : 'Nothing to prune (the count does not exceed the keep number).';
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const startTrainTool = defineTool(
    {
      type: 'function',
      function: {
        name: 'start_train',
        description:
          'Start one round of Auto Research training (an iteration inside the Auto Research loop). The first call shows a user approval ' +
          '(after ticking "always allow in this conversation" the loop runs fully automatic). After a successful start remember to use update_research ' +
          'to add {index, train_task_id, data_version} to iterations and set training',
        parameters: {
          type: 'object',
          properties: {
            session_id: { type: 'string', description: 'Auto Research session id (attached to the Auto Research record)' },
            data_version: { type: 'string', description: 'Data version of this round (workspace path; recorded in the Auto Research record)' },
            iteration_index: { type: 'integer', description: 'Iteration index (starting from 0)' },
            model: { type: 'string', description: 'Base model; default is the session\'s base_model' },
            datasets: { type: 'array', items: { type: 'string' }, description: 'Training data (the data version path of this round)' },
            params: { type: 'object', description: 'Training knobs, key = flag name (e.g. max_steps/learning_rate/resume_from_checkpoint); default is the session snapshot. Executor-owned keys such as output_dir/model/dataset/tuner cannot be set (ignored when passed - the directories are assigned by the task executor)' },
            gpus: { type: 'array', items: { type: 'integer' }, description: 'Local card ids; default is the session snapshot (ignored in the remote form)' },
            gpu_count: { type: 'integer', description: 'Declared card count (no specific cards; mutually exclusive with gpus; ignored in the remote form)' },
            ray_address: { type: 'string', description: 'Ray cluster address (effective when params.mode=ray): empty uses the session snapshot (default local cluster auto)' },
            remote: {
              type: 'boolean',
              description:
                'Run this round on the remote twinkle-server (LoRA on a resident base model; datasets must be hub ids, no local paths). ' +
                'Required when the machine has no GPU and in exhibition mode (the server rejects every other form there); the remote run is scored through the same gateway',
            },
            note: { type: 'string', description: 'Note of this round (what changed)' },
          },
          required: ['session_id'],
        },
      },
    },
    async (args, ctx) => {
      try {
        const sessionId = str(args.session_id);
        const session = await getResearch(sessionId);
        /* Exhibition hard gate: the shared twinkle-server is fair-use, so no further round starts once
           the budget is spent, a round is still in flight, or the session is settled (done/stopped) -
           whatever the model passes. Raising the budget on the record re-opens start_train. */
        const inflight = session.status === 'training' || session.status === 'evaluating';
        const budgetSpent = session.iterations.length >= session.budget.maxIterations;
        if (expo && (inflight || budgetSpent || session.status === 'done' || session.status === 'stopped')) {
          const reason = inflight
            ? `a round is still in flight (session status: ${session.status}; wait for its completion event)`
            : budgetSpent
              ? `the budget is spent (${session.iterations.length}/${session.budget.maxIterations} rounds)`
              : `the session is settled (${session.status})`;
          return (
            `start_train refused in exhibition mode: ${reason}. ` +
            (budgetSpent
              ? 'Settle with update_research (escalated) and summarize the per-round scores for the visitor; the visitor can raise the budget on the record to continue.'
              : 'Let the loop settle before starting anything else.')
          );
        }
        const tc = session.trainConfig;
        /* Strip owned keys after merging snapshot + call args: the executor composes these flags itself, so params carrying them yields duplicated argv */
        const params: Record<string, string | number | boolean> = {};
        for (const [k, v] of Object.entries({ ...(tc?.params ?? {}) })) {
          if (TRAIN_OWNED_KEYS.has(k)) continue;
          if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
        }
        if (args.params && typeof args.params === 'object') {
          for (const [k, v] of Object.entries(args.params as Record<string, unknown>)) {
            if (TRAIN_OWNED_KEYS.has(k)) continue;
            if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') params[k] = v;
          }
        }
        const model = str(args.model) || session.baseModel;
        const datasets = Array.isArray(args.datasets)
          ? args.datasets.map(String).filter(Boolean)
          : [];
        if (!datasets.length) return 'Missing datasets (the training data path of this round).';
        /* Remote form: training runs on the twinkle-server (LoRA on a resident base model), so local card selection is meaningless and dropped */
        if (args.remote === true) params.mode = 'remote';
        const remote = params.mode === 'remote';
        const gpus = Array.isArray(args.gpus)
          ? args.gpus.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0)
          : tc?.gpus;
        const gpuCount = Number.isInteger(args.gpu_count) ? Number(args.gpu_count) : tc?.gpuCount;
        const rayAddress = str(args.ray_address) || tc?.rayAddress;
        const iterationIndex = Number.isInteger(args.iteration_index) ? Number(args.iteration_index) : session.iterations.length;
        const dataVersion = str(args.data_version) || datasets[0];

        /* Authorization: approval card (command=start_train; 'always allow' skips approval inside the loop) */
        const command = 'start_train';
        if (!ctx.allowedCommands?.has(command)) {
          const ok = await ctx.requestApproval(
            tStatic('agent.approveResearchTrain', { n: iterationIndex }),
            `${model} · ${datasets.join(' ')}${Object.keys(params).length ? ` · ${Object.keys(params).slice(0, 5).join(' ')}…` : ''}`,
            command,
          );
          if (!ok) {
            return 'The user declined this training start. Confirm the reason with the user (budget? doubts about the data?); never change parameters and retry on your own.';
          }
        }

        const trainId = await startTrain({
          model,
          datasets,
          taskType: tc?.taskType ?? 'sft',
          tuner: tc?.tuner ?? 'lora',
          params,
          ...(!remote && gpus?.length ? { gpus } : {}),
          ...(!remote && gpuCount ? { gpuCount } : {}),
          ...(!remote && rayAddress ? { rayAddress } : {}),
          ...(tc?.plugins?.length ? { plugins: tc.plugins } : {}),
        });
        /* Attached to the Auto Research record: one incremental upsert for this round (field-level merge by index on the server) */
        await updateResearch(sessionId, {
          status: 'training',
          iterationsUpsert: [
            {
              index: iterationIndex,
              dataVersion,
              trainTaskId: trainId,
              ...(str(args.note) ? { note: str(args.note) } : {}),
            },
          ],
        });
        return [
          `Training task ${trainId} started, iteration ${iterationIndex} attached, session set to training.`,
          'Evaluation runs automatically on completion and wakes you; failure / loss of contact also wakes you with logs. You can wrap up this reply now.',
        ].join('\n');
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const listChallengerTool = defineTool(
    {
      type: 'function',
      function: {
        name: 'list_challengers',
        description: 'List the available Challenger data-generation component templates (failure-case augmentation / raw data reprocessing / scoring). Prefer them for data iteration',
        parameters: { type: 'object', properties: {} },
      },
    },
    async () => {
      try {
        const list = await listChallengers();
        return list.length
          ? list.map((c) => `- ${c.name}: ${c.desc}\n  usage ${c.usage}\n  guardrails ${c.guards}`).join('\n')
          : '(the template library is empty - the server\'s challenger-templates/ directory has no components)';
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const installChallengerTool = defineTool(
    {
      type: 'function',
      function: {
        name: 'install_challenger',
        description:
          'Install a Challenger component template into the workspace (workspace/challenger/<name>.py); afterwards run it with run_script, ' +
          'and read_file/edit_file can see and inherit it. An existing file means it was installed before (possibly a modified inherited version)',
        parameters: {
          type: 'object',
          properties: { name: { type: 'string', description: 'Component name (as listed by list_challengers)' } },
          required: ['name'],
        },
      },
    },
    async (args) => {
      try {
        const path = await installChallenger(str(args.name));
        return `Installed into the workspace at ${path}. Read its parameters with read_file first, then run it with run_script (with args); use edit_file to modify it.`;
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  /* Auto Research wrap-up tools (after the target is met): deploy turns the best checkpoint directly into a chat-capable service (LoRA mounted as adapter, no merge), export solidifies it into a complete model (merge / quantize / push to Hub). Same approval gate as start_train ('always allow' skips approval). */
  const deployCheckpoint = defineTool(
    {
      type: 'function',
      function: {
        name: 'deploy_checkpoint',
        description:
          'Deploy a checkpoint produced by training as a chat service: a LoRA checkpoint is mounted directly as an adapter (no merge), ' +
          'a full checkpoint is loaded directly as the model. Once ready the endpoint is registered in the model configs automatically and the chat page can talk to it immediately (qualitative spot checks are done there too). ' +
          'Needs user approval before executing',
        parameters: {
          type: 'object',
          properties: {
            checkpoint: { type: 'string', description: 'Absolute path of the checkpoint directory (as given by list_checkpoints)' },
            session_id: { type: 'string', description: 'Auto Research session id (gives the base model and tuner shape; used by the Auto Research wrap-up deployment)' },
            model: { type: 'string', description: 'Base model (the parent model of the LoRA adapter); default is the session base_model' },
            served_name: { type: 'string', description: 'Served model name (optional; empty = the checkpoint directory name) - the chat page / eval request it by this name once ready' },
            engine: { type: 'string', enum: ['vllm', 'sglang'], description: 'Inference engine (default vllm)' },
            gpus: { type: 'array', items: { type: 'integer' }, description: 'Local card ids; no restriction when omitted' },
          },
          required: ['checkpoint'],
        },
      },
    },
    async (args, ctx) => {
      try {
        const ckpt = str(args.checkpoint);
        if (!ckpt) return 'Missing checkpoint path (as given by list_checkpoints).';
        let base = str(args.model);
        let isFull = false;
        const sessionId = str(args.session_id);
        if (sessionId) {
          const s = await getResearch(sessionId);
          base = base || s.baseModel;
          isFull = s.trainConfig?.tuner === 'full';
        }
        if (!isFull && !base) return 'Deploying a LoRA checkpoint needs the base model: pass model or session_id.';
        /* Optional deployment name: passed to the deployment side with the task and registered in models.json under it (empty = checkpoint directory name) */
        const servedName = str(args.served_name);
        const command = 'deploy_checkpoint';
        if (!ctx.allowedCommands?.has(command)) {
          const ok = await ctx.requestApproval(
            tStatic('agent.approveDeploy'),
            `${isFull ? ckpt : `${base} + adapter ${ckpt}`} · ${servedName || tStatic('agent.defaultServedName')} · ${args.engine === 'sglang' ? 'sglang' : 'vllm'}`,
            command,
          );
          if (!ok) return 'The user declined this deployment. Confirm the concern (occupied cards?) and retry or give up.';
        }
        const id = await startDeploy({
          ...(isFull ? { model: ckpt } : { model: base, adapters: [ckpt] }),
          ...(servedName ? { servedName } : {}),
          engine: args.engine === 'sglang' ? 'sglang' : 'vllm',
          ...(Array.isArray(args.gpus)
            ? { gpus: args.gpus.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0) }
            : {}),
        });
        return [
          `Deploy task ${id} started. Once ready the endpoint is registered in the model configs automatically and the chat page can talk to it directly.`,
          `Startup takes a while: read_task_log(type='deploy', id='${id}') for readiness progress, list_tasks(type='deploy') for status.`,
        ].join('\n');
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  const exportCheckpoint = defineTool(
    {
      type: 'function',
      function: {
        name: 'export_checkpoint',
        description:
          'Solidify a checkpoint produced by Auto Research into a complete model: LoRA is merged into the base model (merge), full training is exported as-is; ' +
          'optional quantization and push to the ModelScope Hub. The shareable deliverable of the Auto Research wrap-up. Needs user approval before executing',
        parameters: {
          type: 'object',
          properties: {
            checkpoint: { type: 'string', description: 'Absolute path of the checkpoint directory (as given by list_checkpoints)' },
            session_id: { type: 'string', description: 'Auto Research session id (gives the base model and tuner shape)' },
            model: { type: 'string', description: 'Base model (the parent model for the LoRA merge); default is the session base_model' },
            quant_method: { type: 'string', enum: ['awq', 'gptq', 'bnb'], description: 'Quantization method (omitted = no quantization)' },
            push_to_hub: { type: 'boolean', description: 'Push to the ModelScope Hub when finished (needs hub_model_id)' },
            hub_model_id: { type: 'string', description: 'Target repo id of the push' },
            gpus: { type: 'array', items: { type: 'integer' }, description: 'Local card ids (merge/quantization are GPU jobs); no restriction when omitted' },
          },
          required: ['checkpoint'],
        },
      },
    },
    async (args, ctx) => {
      try {
        const ckpt = str(args.checkpoint);
        if (!ckpt) return 'Missing checkpoint path (as given by list_checkpoints).';
        let base = str(args.model);
        let isFull = false;
        const sessionId = str(args.session_id);
        if (sessionId) {
          const s = await getResearch(sessionId);
          base = base || s.baseModel;
          isFull = s.trainConfig?.tuner === 'full';
        }
        if (!isFull && !base) return 'The LoRA merge needs the base model: pass model or session_id.';
        const pushToHub = args.push_to_hub === true;
        const hubModelId = str(args.hub_model_id);
        if (pushToHub && !hubModelId) return 'push_to_hub is set but hub_model_id is missing.';
        const command = 'export_checkpoint';
        if (!ctx.allowedCommands?.has(command)) {
          const ok = await ctx.requestApproval(
            tStatic('agent.approveExport'),
            `${isFull ? tStatic('agent.exportFull', { ckpt }) : tStatic('agent.exportMergeLora', { base, ckpt })}` +
              `${args.quant_method ? tStatic('agent.quantSuffix', { method: String(args.quant_method) }) : ''}${pushToHub ? tStatic('agent.pushSuffix', { id: hubModelId }) : ''}`,
            command,
          );
          if (!ok) return 'The user declined this export. Confirm the concern (disk? repo name?) and retry or give up.';
        }
        const id = await startExport({
          model: isFull ? ckpt : base,
          ...(isFull ? {} : { adapters: ckpt }),
          mergeLora: !isFull,
          ...(args.quant_method === 'awq' || args.quant_method === 'gptq' || args.quant_method === 'bnb'
            ? { quantMethod: args.quant_method }
            : {}),
          pushToHub,
          ...(hubModelId ? { hubModelId } : {}),
          ...(Array.isArray(args.gpus)
            ? { gpus: args.gpus.map(Number).filter((n: number) => Number.isInteger(n) && n >= 0) }
            : {}),
        });
        return [
          `Export task ${id} started${isFull ? ' (full weight packaging)' : ' (LoRA merge)'}.`,
          'The output shows on the export page when finished (list_tasks(type=export) for status); on failure read the cause with read_task_log(type=export).',
        ].join('\n');
      } catch (e) {
        return String(e instanceof Error ? e.message : e);
      }
    },
  );

  return [
    create,
    update,
    checkpoints,
    pruneCheckpointsTool,
    startTrainTool,
    listChallengerTool,
    installChallengerTool,
    deployCheckpoint,
    exportCheckpoint,
  ];
}

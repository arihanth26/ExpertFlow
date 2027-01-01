// System Design: clickable architecture diagram with three views and a shared legend.
import { esc } from './ids.js';

const GH = 'https://github.com/arihanth26/ExpertFlow/blob/main/';
const W = 1000;

const VIEWS = {
  engine: {
    h: 602,
    zones: [
      { x: 10, y: 10, w: 980, h: 160, label: 'Request path on rank 0 (other ranks follow its step commands)' },
      { x: 10, y: 185, w: 980, h: 160, label: 'EPMoE layer (expertflow/ep.py): every MoE layer, on all GPUs at once' },
      { x: 10, y: 360, w: 980, h: 100, label: 'Placement, copies and cost model' },
      { x: 10, y: 475, w: 980, h: 117, label: 'Measurement and evaluation' },
    ],
    nodes: [
      { id: 'http', x: 20, y: 30, w: 150, label: 'HTTP server', sub: '/v1/chat/completions', code: 'expertflow/server/app.py',
        input: 'OpenAI-style completion and chat requests, plus /health, /ready and /metrics.', action: 'create_app wraps an Engine in FastAPI; binds 127.0.0.1 by default and requires an API key for other interfaces.', output: 'Prompts handed to the engine; streamed or complete responses.', tradeoff: 'Tested through a test client on CPU; not benchmarked on GPUs yet.' },
      { id: 'api', x: 20, y: 100, w: 150, label: 'Python API', sub: 'Engine.generate, stream', code: 'expertflow/api.py',
        input: 'Prompts or chat messages with a GenerationConfig.', action: 'Engine.from_pretrained resolves the model, dtype and dispatch policy (auto means primary; replica policies are opt-in and warn).', output: 'Response objects or TokenEvent streams with usage and timing.', tradeoff: 'One process per GPU; rank 0 serves requests, the other ranks run worker_main.' },
      { id: 'sched', x: 210, y: 65, label: 'Scheduler', sub: 'continuous batching', code: 'expertflow/runtime/scheduler.py',
        input: 'Submitted requests (Frontend queue).', action: 'Between any two steps, admits waiting requests to the least loaded rank with room (FIFO) and broadcasts one command per step over a CPU group.', output: 'A step command for every rank.', tradeoff: 'Finished sequences leave at once, freeing their slot. The recorded research runs used the simpler static batching of expertflow/engine.py.' },
      { id: 'batch', x: 410, y: 65, label: 'Batch and KV cache', sub: 'per rank', code: 'expertflow/runtime/batch.py',
        input: 'The step command and this rank\'s sequences.', action: 'LocalBatch admits prompts, keeps each sequence\'s KV cache (runtime/kvcache.py) and builds the step\'s input.', output: 'Token ids and positions for the forward pass.', tradeoff: 'Attention is data parallel, so every rank keeps only its own requests\' cache.' },
      { id: 'fwd', x: 610, y: 65, label: 'Model forward', sub: 'attention per layer', code: 'expertflow/model.py',
        input: 'Hidden states of the batch.', action: 'Embeddings, attention and norms from the Hugging Face model; each MoE block is replaced by EPMoE.', output: 'Hidden states entering each MoE layer.', tradeoff: 'Every rank holds all non-expert weights; no tensor or pipeline parallelism.' },
      { id: 'sample', x: 810, y: 65, w: 170, label: 'Sample and stream', sub: 'next token, TokenEvent', code: 'expertflow/runtime/sampling.py',
        input: 'Final logits after the last layer.', action: 'Greedy or temperature, top-k and top-p sampling; the frontend gathers token events from every rank.', output: 'One new token per running request, streamed back.', tradeoff: 'Then the next step starts.' },
      { id: 'router', x: 20, y: 215, w: 112, label: 'Router', sub: 'top-k experts', code: 'expertflow/ep.py',
        input: 'One hidden state per token.', action: 'fp32 softmax over all experts, keeps the top k (Qwen3: 8 of 128) with their weights.', output: 'Logical expert ids and weights.', tradeoff: 'Never changed by any policy: this is the correctness invariant.' },
      { id: 'info', x: 142, y: 215, w: 112, label: 'Load info', sub: 'optional', code: 'expertflow/ep.py',
        input: 'Per-expert counts on each rank.', action: 'All-gather of counts, only for policies that look at global load (water-fill global).', output: 'Step-wide expert counts.', tradeoff: 'One more small collective per layer.' },
      { id: 'decide', x: 264, y: 215, w: 112, label: 'Choose copy', sub: 'dispatch policy', code: 'expertflow/dispatch.py',
        input: 'Chosen experts, the copy map and optional counts.', action: 'TorchDispatcher.choose picks a copy per assignment: primary, hash, round robin, local, water-fill.', output: 'Destination rank and slot for every token-expert pair.', tradeoff: 'Better balance costs decision time in every layer.' },
      { id: 'pack', x: 386, y: 215, w: 112, label: 'Pack', sub: 'group by GPU', code: 'expertflow/ep.py',
        input: 'Destinations.', action: 'Sorts token copies by destination rank and slot; one small host copy sizes the transfer.', output: 'Contiguous send buffers and counts.', tradeoff: 'The only host synchronization per layer.' },
      { id: 'a2a1', x: 508, y: 215, w: 112, label: 'all_to_all', sub: 'send tokens', code: 'expertflow/ep.py',
        input: 'Send buffers.', action: 'Exchanges counts, then hidden states, between all GPUs (NCCL on GPUs, gloo on CPU).', output: 'Each GPU holds the tokens for its experts.', tradeoff: 'Through host memory on slices without peer-to-peer links.' },
      { id: 'compute', x: 630, y: 215, w: 112, label: 'Expert compute', sub: 'per slot', code: 'expertflow/ep.py',
        input: 'Received tokens grouped by slot.', action: 'down(silu(gate(x)) * up(x)) per expert or copy.', output: 'Expert outputs.', tradeoff: 'The busiest GPU finishes last and sets the layer time.' },
      { id: 'a2a2', x: 752, y: 215, w: 112, label: 'all_to_all', sub: 'return results', code: 'expertflow/ep.py',
        input: 'Expert outputs.', action: 'Sends each output back to the token\'s own rank.', output: 'All k outputs per token, on its rank.', tradeoff: 'Mirrors the send traffic.' },
      { id: 'combine', x: 874, y: 215, w: 112, label: 'Combine', sub: 'weighted, fp32', code: 'expertflow/ep.py',
        input: 'k outputs per token and the router weights.', action: 'Weighted sum in router order, accumulated in fp32.', output: 'The MoE layer output.', tradeoff: 'Fixed order keeps results independent of which copy ran.' },
      { id: 'place', x: 20, y: 380, label: 'Placement and copies', sub: 'Placement, replica table', code: 'expertflow/placement.py',
        input: 'Expert load statistics and the slot budget.', action: 'A [ranks, slots] table of experts; uniform, prefix-fit replication, EPLB-style or peak placements.', output: 'The copy map every dispatch policy reads.', tradeoff: 'Extra slots cost memory on every GPU.' },
      { id: 'ctrl', x: 300, y: 380, label: 'Placement controller', sub: 'payback gate', code: 'expertflow/controller.py',
        input: 'Recent expert counts, fitted costs and the measured move cost.', action: 'PlacementController moves a copy only if the predicted saving over the horizon beats the move; EPMoE.stage and commit apply it on all GPUs or roll back.', output: 'Stay, or a new map version.', tradeoff: 'Measured here: a move never paid back.' },
      { id: 'prof', x: 580, y: 380, label: 'Profiling, calibration', sub: 'phase timers, CostModel', code: 'expertflow/v2/profile_run.py',
        input: 'CUDA events around each EPMoE phase (PHASES in ep.py).', action: 'Calibration and profiled runs fit the layer-time and move-cost models.', output: 'Cost coefficients for the controller and V2 planning.', tradeoff: 'Fitted on calibration data only.' },
      { id: 'runner', x: 20, y: 495, label: 'Experiment runner', sub: 'plans, matched sets', code: 'expertflow/runner.py',
        input: 'Content-addressed plans (expertflow/plans.py).', action: 'Runs each block on all ranks with the research engine (expertflow/engine.py): every arm serves identical work.', output: 'One record per block.', tradeoff: 'Resumable; raw records stay private.' },
      { id: 'bench', x: 300, y: 495, label: 'Benchmarks', sub: 'offline and HTTP load', code: 'expertflow/bench/cli.py',
        input: 'A workload (fixed, synthetic, JSONL) and a policy list.', action: 'Drives the public Engine or the HTTP server; records TTFT, ITL, throughput and SLO attainment.', output: 'JSON and CSV reports with a manifest.', tradeoff: 'Percentiles only above a minimum sample count.' },
      { id: 'gate', x: 580, y: 495, label: 'Statistics and gate', sub: 'paired, predeclared', code: 'expertflow/select.py',
        input: 'Matched sets and correctness and quality checks.', action: 'Paired bootstrap intervals, the automatic freeze, then the sealed gate (lab/gate.py).', output: 'frozen.json, gate.json.', tradeoff: 'A failed correctness check rejects the whole comparison, as happened in V1.' },
      { id: 'site', x: 810, y: 495, w: 170, label: 'Reports and website', sub: 'sanitized summaries', code: 'expertflow/site_data.py',
        input: 'results/summary and committed development artifacts.', action: 'report.py writes summary tables; site_data.py validates them and builds this site.', output: 'Tables, charts and replay files.', tradeoff: 'Shows pending instead of guessing.' },
    ],
    edges: [
      ['http', 'sched', 'flow'], ['api', 'sched', 'flow'], ['sched', 'batch', 'flow'], ['batch', 'fwd', 'flow'],
      ['fwd', 'router', 'flow', 'down', 'MoE block', [300, 181]],
      ['router', 'info', 'token'], ['info', 'decide', 'token'], ['decide', 'pack', 'token'], ['pack', 'a2a1', 'token'],
      ['a2a1', 'compute', 'token'], ['compute', 'a2a2', 'token'], ['a2a2', 'combine', 'token'],
      ['combine', 'fwd', 'loop', 'up', 'next layer', [770, 196]], ['combine', 'sample', 'flow', 'up', 'after the last layer', [872, 160]],
      ['sample', 'sched', 'loop', 'over', 'token events, next step'],
      ['place', 'decide', 'control', 'up', 'copy map', [205, 300]], ['ctrl', 'place', 'weights', null, 'stage, commit'],
      ['prof', 'ctrl', 'control', null, 'fitted costs'], ['compute', 'prof', 'control', 'down', 'phase timers'],
      ['runner', 'gate', 'flow', 'under', 'matched sets'], ['bench', 'gate', 'flow', null, 'metrics'], ['gate', 'site', 'flow'],
    ],
    follow: ['http', 'api', 'sched', 'batch', 'fwd', 'router', 'info', 'decide', 'pack', 'a2a1', 'compute', 'a2a2', 'combine', 'sample', 'place', 'ctrl', 'prof', 'runner', 'bench', 'gate', 'site'],
  },
  request: {
    h: 500,
    zones: [
      { x: 30, y: 128, w: 940, h: 156, label: 'One MoE layer, repeated for each of 48 layers (Qwen3), on all 8 GPUs at once' },
      { x: 10, y: 10, w: 980, h: 480, label: 'Generation loop: one new piece per request per step' },
    ],
    nodes: [
      { id: 'client', x: 40, y: 40, label: 'Client arrival', sub: 'open-loop schedule', code: 'expertflow/engine.py',
        input: 'A request (R1: "Explain why the sky looks blue.") with a scheduled arrival time.', action: 'Waits until its GPU process is free, then joins a batch.', output: 'Prompt text and arrival timestamp.', tradeoff: 'Open-loop arrivals keep load honest: a slow system cannot slow the arrivals down.' },
      { id: 'sched', x: 270, y: 40, label: 'Scheduler and batch', sub: 'lockstep engine', code: 'expertflow/engine.py',
        input: 'Arrived requests for this GPU process.', action: 'Admits requests when the batch is free, runs prefill then decode steps; all GPUs step together.', output: 'A batch of tokens for this step.', tradeoff: 'Lockstep keeps every GPU in the same layer at once, so the slowest GPU sets the pace.' },
      { id: 'tok', x: 500, y: 40, label: 'Tokenizer', sub: 'text to pieces', code: 'expertflow/runner.py',
        input: 'Prompt text with the chat template.', action: 'Splits text into tokenizer pieces (R1: 16 pieces).', output: 'Token ids.', tradeoff: 'Runs once per request on the CPU; negligible next to the model.' },
      { id: 'attn', x: 730, y: 40, label: 'Attention', sub: 'per layer, on each GPU', code: 'expertflow/model.py',
        input: 'Hidden states of the batch.', action: 'Standard attention with the KV cache; each GPU handles its own requests.', output: 'Hidden states for the MoE block.', tradeoff: 'Not changed by ExpertFlow.' },
      { id: 'router', x: 50, y: 175, label: 'Router', sub: 'top 8 of 128', code: 'expertflow/ep.py',
        input: 'One hidden state per token.', action: 'Scores 128 experts and keeps the best 8 with their weights.', output: 'Logical expert ids and weights per token.', tradeoff: 'Its choices are never changed; that is what keeps answers the same.' },
      { id: 'copy', x: 235, y: 175, label: 'Copy selection', sub: 'dispatch policy', code: 'expertflow/dispatch.py',
        input: 'Chosen expert ids, the copy map, optional load info from all GPUs.', action: 'Picks which identical copy does each piece of work: primary, hash, round robin, local first, greedy or water-fill.', output: 'A destination GPU for every (token, expert) pair.', tradeoff: 'Smarter choices balance work but cost time every layer. Measured: water-fill roughly doubled serving time here.' },
      { id: 'send', x: 420, y: 175, label: 'Send tokens', sub: 'all-to-all', code: 'expertflow/ep.py',
        input: 'Packed tokens per destination.', action: 'Exchanges counts, then token data between all GPUs (through host memory on these slices).', output: 'Each GPU receives the tokens it must process.', tradeoff: 'Thin, frequent transfers; slices without peer-to-peer make them slower.' },
      { id: 'experts', x: 605, y: 175, label: 'Expert compute', sub: 'grouped GEMM', code: 'expertflow/ep.py',
        input: 'Received tokens grouped by slot.', action: 'Runs each expert (or its copy) on its tokens.', output: 'Expert outputs.', tradeoff: 'The busiest GPU finishes last; everyone waits for it.' },
      { id: 'combine', x: 790, y: 175, label: 'Return and combine', sub: 'weighted sum', code: 'expertflow/ep.py',
        input: 'Expert outputs from all GPUs.', action: 'Sends results back and sums the 8 outputs with the router weights.', output: 'The layer output per token.', tradeoff: 'Return traffic mirrors the send traffic.' },
      { id: 'next', x: 500, y: 350, label: 'Next token', sub: 'after the last layer', code: 'expertflow/engine.py',
        input: 'Final hidden state.', action: 'Picks the next piece (greedy decoding in these runs).', output: 'One new piece per request.', tradeoff: 'Then the loop repeats for the next step.' },
      { id: 'resp', x: 760, y: 350, label: 'Response', sub: 'streamed pieces', code: 'expertflow/engine.py',
        input: 'New pieces with timestamps.', action: 'Records first-token time, gaps between tokens and finish time.', output: 'Answer text and latency samples.', tradeoff: 'Timestamps come from a monotonic clock; GPU timers are separate.' },
    ],
    edges: [
      ['client', 'sched', 'flow'], ['sched', 'tok', 'flow'], ['tok', 'attn', 'flow'], ['attn', 'router', 'flow', 'down'],
      ['router', 'copy', 'token'], ['copy', 'send', 'token'], ['send', 'experts', 'token'], ['experts', 'combine', 'token'],
      ['combine', 'attn', 'loop', 'up', 'next layer'], ['combine', 'next', 'flow', 'down2', 'after layer 48'], ['next', 'resp', 'flow'],
      ['next', 'sched', 'loop', 'back', 'next step'],
    ],
    follow: ['client', 'sched', 'tok', 'attn', 'router', 'copy', 'send', 'experts', 'combine', 'next', 'resp'],
  },
  placement: {
    h: 470,
    zones: [
      { x: 10, y: 10, w: 980, h: 150, label: 'Measure and predict (every H steps, rank 0 decides)' },
      { x: 10, y: 180, w: 980, h: 280, label: 'Two-phase move on all GPUs, between steps' },
    ],
    nodes: [
      { id: 'counts', x: 30, y: 40, label: 'Recorded workload', sub: 'expert counts per interval', code: 'expertflow/controller.py',
        input: 'How many tokens chose each expert over the last H steps, summed over GPUs.', action: 'Keeps a short window of recent intervals as the forecast.', output: 'Per-expert load forecast.', tradeoff: 'A short window reacts fast but chases noise; the busy set changed within about 128 steps here.' },
      { id: 'hw', x: 30, y: 100, label: 'Hardware links', sub: 'measured copy stall', code: 'expertflow/runner.py', h: 46,
        input: 'Calibration runs that really move copies.', action: 'Fits the fixed stall and bandwidth of a move.', output: 'Move cost model M.', tradeoff: 'Calibration only, never tuned on evaluation data.' },
      { id: 'cost', x: 250, y: 55, label: 'Cost estimation', sub: 't = C + N - rho min(C, N)', code: 'expertflow/controller.py',
        input: 'Forecast load, a candidate placement, fitted coefficients.', action: 'Predicts the busiest GPU\'s layer time and adds the move cost spread over H steps.', output: 'J for each candidate.', tradeoff: 'A simple model with about 1 ms average error per layer step.' },
      { id: 'cands', x: 470, y: 55, label: 'Candidate placements', sub: 'up to 4 slot changes', code: 'expertflow/placement.py',
        input: 'Current map and forecast.', action: 'Builds nearby maps that copy the busiest experts into replica slots.', output: 'A short list of maps, including the current one.', tradeoff: 'Few moves per decision keep stalls short.' },
      { id: 'check', x: 690, y: 55, label: 'Memory and payback checks', sub: 'J_best < (1 - g) J_cur ?', code: 'expertflow/controller.py',
        input: 'J of each candidate and of the current map.', action: 'Moves only if the best candidate beats the current map by the guard margin, within equal slots per GPU.', output: 'Move or stay.', tradeoff: 'A guard avoids churn; here the answer was always effectively "stay".' },
      { id: 'stay', x: 820, y: 0, label: 'No move', sub: 'keep the current map', code: 'expertflow/controller.py', w: 150, h: 44,
        input: 'A "stay" decision.', action: 'Nothing changes; serving continues.', output: 'Same map, same version.', tradeoff: 'The common path. Calibration predicted 2.3 million steps to repay one move.' },
      { id: 'stage', x: 690, y: 230, label: 'Stage weights', sub: 'copy into spare buffers', code: 'expertflow/ep.py',
        input: 'The chosen new map.', action: 'Point-to-point copies of expert weights into separate buffers while the old map keeps serving.', output: 'Staged weights plus checksums.', tradeoff: 'Large transfers (9 MB per Qwen expert) that stall the step.' },
      { id: 'agree', x: 470, y: 230, label: 'All GPUs agree', sub: 'checksum, all-reduce', code: 'expertflow/ep.py',
        input: 'Each GPU\'s checksum result.', action: 'All-reduce of the minimum success flag.', output: 'Commit everywhere or nowhere.', tradeoff: 'One extra collective per move.' },
      { id: 'switch', x: 250, y: 230, label: 'Synchronized switch', sub: 'new map version', code: 'expertflow/ep.py',
        input: 'Agreed staged weights.', action: 'Installs slots and bumps the map version at the same step boundary on every GPU.', output: 'New copy map in force.', tradeoff: 'Never mixes old and new maps inside one step.' },
      { id: 'rollback', x: 470, y: 360, label: 'Rollback', sub: 'discard staged buffers', code: 'expertflow/ep.py',
        input: 'Any failed checksum or staging error.', action: 'Drops the staged buffers; keeps the old map and weights.', output: 'Old map still in force; the stall is counted as cost.', tradeoff: 'Safe by construction; the time spent is lost.' },
      { id: 'serve', x: 30, y: 230, label: 'Serving', sub: 'tokens follow the map', code: 'expertflow/ep.py', w: 170,
        input: 'Current map version.', action: 'Per-token copy selection uses the current map only.', output: 'Token traffic (thin) to whichever GPUs hold copies.', tradeoff: 'Tokens move every layer; weights move rarely.' },
    ],
    edges: [
      ['counts', 'cost', 'control'], ['hw', 'cost', 'control'], ['cost', 'cands', 'control'], ['cands', 'check', 'control'],
      ['check', 'stay', 'control', null, 'stay'], ['check', 'stage', 'control', 'down', 'move'], ['stage', 'agree', 'weights'],
      ['agree', 'switch', 'control', null, 'all ok'], ['agree', 'rollback', 'control', 'down', 'any failure'], ['switch', 'serve', 'flow'],
    ],
    follow: ['counts', 'hw', 'cost', 'cands', 'check', 'stay', 'stage', 'agree', 'switch', 'rollback', 'serve'],
  },
  evaluation: {
    h: 520,
    zones: [
      { x: 10, y: 10, w: 620, h: 500, label: 'On the GPU cluster (private)' },
      { x: 650, y: 10, w: 340, h: 300, label: 'In the repository and CI' },
      { x: 650, y: 330, w: 340, h: 180, label: 'In the visitor\'s browser' },
    ],
    nodes: [
      { id: 'plan', x: 30, y: 45, label: 'Plans', sub: 'content-addressed', code: 'expertflow/plans.py',
        input: 'Models, workloads, policies, seeds.', action: 'Writes immutable plans; the hash names the run.', output: 'Plan files and blocks.', tradeoff: 'Changing anything makes a new plan, so old evidence stays valid.' },
      { id: 'jobs', x: 230, y: 45, label: 'Sharded jobs', sub: 'short Slurm jobs', code: 'expertflow/campaign.py',
        input: 'Plan blocks and time estimates.', action: 'Packs blocks into short jobs that fit scheduler limits.', output: 'Job shards and a ledger.', tradeoff: 'Short jobs start sooner; resume handles failures.' },
      { id: 'runner', x: 430, y: 45, label: 'Block runner', sub: 'trace capture', code: 'expertflow/runner.py',
        input: 'One block on 8 (or 4) GPU slices.', action: 'Serves the workload, records timings, routes for the demo, quality items.', output: 'One raw record per block.', tradeoff: 'Raw records contain host names and answers, so they stay private.' },
      { id: 'raw', x: 430, y: 160, label: 'Raw records', sub: 'private', code: 'results/raw (not published)',
        input: 'Block results.', action: 'Stored per run; never published.', output: 'Input to checks and summaries.', tradeoff: 'Privacy first: hosts and evaluation answers are removed before anything leaves.' },
      { id: 'correct', x: 30, y: 270, label: 'Correctness checks', sub: 'equivalence, quality', code: 'expertflow/quality.py',
        input: 'Teacher-forced logits, generated text, benchmark items.', action: 'Compares policies to the primary path and the stock model within a measured noise floor; paired quality tests.', output: 'equivalence.json, quality.json.', tradeoff: 'Independent from speed: a fast policy that changes answers fails.' },
      { id: 'perf', x: 230, y: 270, label: 'Paired statistics', sub: 'freeze and gate', code: 'expertflow/select.py',
        input: 'Matched sets: every arm serves the same workload.', action: 'Paired bootstrap intervals, predeclared rules, automatic freeze; the sealed gate is lab/gate.py.', output: 'frozen.json, gate.json.', tradeoff: 'No tuning on sealed data; unfavorable results are kept.' },
      { id: 'report', x: 430, y: 380, label: 'Summary tables', sub: 'sanitized', code: 'expertflow/report.py',
        input: 'Raw records and check results.', action: 'Builds per-set tables with anonymous host labels.', output: 'results/summary/*.csv and *.json.', tradeoff: 'Tables keep per-run statistics, not every sample.' },
      { id: 'sitedata', x: 670, y: 50, label: 'Site data build', sub: 'site_data.py', code: 'expertflow/site_data.py', w: 300,
        input: 'Summary tables and the recorded demo.', action: 'Validates, shows "pending" for missing or invalid inputs, sanitizes replay events, writes JSON and downloads.', output: 'site/data/*.json, replay events.', tradeoff: 'Never invents a number; a privacy audit fails the build on host names.' },
      { id: 'figs', x: 670, y: 140, label: 'Static charts', sub: 'site_figures.py (matplotlib)', code: 'expertflow/site_figures.py', w: 300,
        input: 'Site data.', action: 'Draws SVG and PNG charts and stores the plotted values.', output: 'assets/figures/*.svg, *.png.', tradeoff: 'Static images load fast and are tested against the source tables.' },
      { id: 'pages', x: 670, y: 230, label: 'GitHub Pages', sub: 'static files, no server', code: '.github/workflows/pages.yml', w: 300, h: 50,
        input: 'site/dist.', action: 'Serves files under /ExpertFlow/.', output: 'This website.', tradeoff: 'No live model: everything is replayed or pre-computed.' },
      { id: 'browser', x: 670, y: 380, label: 'Your browser', sub: 'replay and charts', code: 'site/assets/js/replay.js', w: 300,
        input: 'JSON event files and images.', action: 'Replays the recording with one clock; renders tables and math.', output: 'What you see.', tradeoff: 'Recorded data only; illustrative parts are labeled.' },
    ],
    edges: [
      ['plan', 'jobs', 'flow'], ['jobs', 'runner', 'flow'], ['runner', 'raw', 'flow', 'down'], ['raw', 'correct', 'flow'], ['raw', 'perf', 'flow'],
      ['correct', 'report', 'flow'], ['perf', 'report', 'flow'], ['report', 'sitedata', 'control', null, 'summaries only'], ['sitedata', 'figs', 'flow', 'down'],
      ['figs', 'pages', 'flow', 'down'], ['pages', 'browser', 'flow', 'down'],
    ],
    follow: ['plan', 'jobs', 'runner', 'raw', 'correct', 'perf', 'report', 'sitedata', 'figs', 'pages', 'browser'],
  },
};

let view = 'engine';
let selected = null;
let followIdx = -1;

function size(n) { return { w: n.w || 160, h: n.h || 56 }; }
function center(n) { const s = size(n); return { x: n.x + s.w / 2, y: n.y + s.h / 2 }; }

function edgePath(a, b, mode) {
  const sa = size(a), sb = size(b);
  const ca = center(a), cb = center(b);
  if (mode === 'down' || mode === 'down2') {
    const x1 = ca.x, y1 = a.y + sa.h, x2 = cb.x, y2 = b.y;
    const my = (y1 + y2) / 2;
    return `M${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2 - 2}`;
  }
  if (mode === 'up') {
    const x1 = ca.x + 20, y1 = a.y, x2 = cb.x + 20, y2 = b.y + sb.h;
    return `M${x1} ${y1} C ${x1} ${y1 - 30}, ${x2} ${y2 + 30}, ${x2} ${y2 + 2}`;
  }
  if (mode === 'over') {
    const x1 = ca.x, y1 = a.y, x2 = cb.x, y2 = b.y;
    return `M${x1} ${y1} C ${x1} ${y1 - 44}, ${x2} ${y2 - 44}, ${x2} ${y2 - 2}`;
  }
  if (mode === 'under') {
    const x1 = ca.x, y1 = a.y + sa.h, x2 = cb.x, y2 = b.y + sb.h;
    return `M${x1} ${y1} C ${x1} ${y1 + 24}, ${x2} ${y2 + 24}, ${x2} ${y2 + 2}`;
  }
  if (mode === 'back') {
    const x1 = a.x, y1 = ca.y, x2 = cb.x - 20, y2 = b.y + sb.h;
    return `M${x1} ${y1} C ${x1 - 260} ${y1 + 40}, ${x2 - 80} ${y2 + 200}, ${x2 + 20} ${y2 + 2}`;
  }
  // horizontal or general: from right/left edge
  let x1, x2;
  if (cb.x >= ca.x) { x1 = a.x + sa.w; x2 = b.x; } else { x1 = a.x; x2 = b.x + sb.w; }
  const y1 = ca.y, y2 = cb.y;
  const mx = (x1 + x2) / 2;
  return `M${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2 + (cb.x >= ca.x ? -2 : 2)} ${y2}`;
}

function draw() {
  const V = VIEWS[view];
  const byId = Object.fromEntries(V.nodes.map((n) => [n.id, n]));
  const zones = V.zones.map((z) => `<rect class="zone" x="${z.x}" y="${z.y}" width="${z.w}" height="${z.h}"/><text class="zone-label" x="${z.x + 10}" y="${z.y + z.h - 8}">${esc(z.label)}</text>`).join('');
  const edges = V.edges.map(([a, b, kind, mode, label, pos]) => {
    const A = byId[a], B = byId[b];
    const d = edgePath(A, B, mode);
    const marker = kind === 'weights' ? 'url(#arr-w)' : 'url(#arr)';
    let lab = '';
    if (label) {
      const ca = center(A), cb = center(B);
      let lx = (ca.x + cb.x) / 2, ly = (ca.y + cb.y) / 2 - 6;
      if (mode === 'back') { lx = A.x - 150; ly = A.y + 96; }
      if (mode === 'over') { ly = Math.min(A.y, B.y) - 26; }
      if (mode === 'under') { ly = Math.max(A.y + size(A).h, B.y + size(B).h) + 20; }
      if (mode === 'up') { lx = ca.x + 26; ly = (A.y + B.y + size(B).h) / 2; }
      if (pos) { [lx, ly] = pos; }
      lab = `<text class="edge-label" x="${lx}" y="${ly}" text-anchor="middle">${esc(label)}</text>`;
    }
    return `<path class="edge ${kind}" d="${d}" marker-end="${marker}"/>${lab}`;
  }).join('');
  const nodes = V.nodes.map((n) => {
    const s = size(n);
    return `<g class="node${selected === n.id ? ' selected' : ''}" data-id="${n.id}" tabindex="0" role="button" aria-pressed="${selected === n.id}" aria-label="${esc(n.label)}: ${esc(n.sub)}">
      <rect x="${n.x}" y="${n.y}" width="${s.w}" height="${s.h}" rx="9"/>
      <text x="${n.x + s.w / 2}" y="${n.y + s.h / 2 - (n.sub ? 3 : -4)}" text-anchor="middle">${esc(n.label)}</text>
      ${n.sub ? `<text class="sub" x="${n.x + s.w / 2}" y="${n.y + s.h / 2 + 14}" text-anchor="middle">${esc(n.sub)}</text>` : ''}
    </g>`;
  }).join('');
  document.getElementById('arch-svg').innerHTML = `
    <svg viewBox="0 0 ${W} ${V.h}" role="group" aria-label="${esc(view)} architecture diagram">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#6b6b6b"/></marker>
        <marker id="arr-w" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#f47230"/></marker>
      </defs>
      ${zones}${edges}${nodes}
    </svg>`;
  document.querySelectorAll('#arch-svg .node').forEach((g) => {
    g.addEventListener('click', () => select(g.dataset.id));
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(g.dataset.id); } });
  });
  document.getElementById('arch-list').innerHTML = V.nodes.map((n) => `<h4 style="margin:12px 0 4px">${esc(n.label)}</h4>${detailHTML(n)}`).join('');
}

function detailHTML(n) {
  const link = n.code.startsWith('results/') ? `<code>${esc(n.code)}</code>` : `<a href="${GH}${n.code}"><code>${esc(n.code)}</code></a>`;
  return `<dl><dt>Input</dt><dd>${esc(n.input)}</dd><dt>Action</dt><dd>${esc(n.action)}</dd><dt>Output</dt><dd>${esc(n.output)}</dd><dt>Tradeoff</dt><dd>${esc(n.tradeoff)}</dd><dt>Code</dt><dd>${link}</dd></dl>`;
}

function select(id, fromFollow = false) {
  selected = id;
  const n = VIEWS[view].nodes.find((x) => x.id === id);
  document.getElementById('ad-title').textContent = n.label;
  document.getElementById('ad-hint').textContent = n.sub;
  document.getElementById('ad-body').outerHTML = `<div id="ad-body">${detailHTML(n)}</div>`;
  document.querySelectorAll('#arch-svg .node').forEach((g) => {
    const on = g.dataset.id === id;
    g.classList.toggle('selected', on);
    g.setAttribute('aria-pressed', String(on));
    g.classList.toggle('trace', fromFollow && on);
  });
  if (!fromFollow) { followIdx = -1; document.getElementById('arch-follow').textContent = view === 'request' ? 'Follow R1 step by step' : 'Walk through step by step'; document.getElementById('arch-follow-status').textContent = ''; }
}

function follow() {
  const seq = VIEWS[view].follow;
  followIdx = (followIdx + 1) % seq.length;
  select(seq[followIdx], true);
  const btn = document.getElementById('arch-follow');
  btn.textContent = followIdx === seq.length - 1 ? 'Start again' : 'Next step';
  document.getElementById('arch-follow-status').textContent = `Step ${followIdx + 1} of ${seq.length}`;
}

function setView(v) {
  view = v;
  selected = null;
  followIdx = -1;
  document.getElementById('arch-follow').textContent = view === 'request' ? 'Follow R1 step by step' : 'Walk through step by step';
  document.getElementById('arch-follow-status').textContent = '';
  document.getElementById('ad-title').textContent = 'Pick a component';
  document.getElementById('ad-hint').textContent = 'Click or tab to a box in the diagram.';
  document.getElementById('ad-body').outerHTML = '<dl id="ad-body"></dl>';
  const tab = document.querySelector(`#arch-tabs [data-view="${v}"]`);
  document.getElementById('arch-view').setAttribute('aria-labelledby', tab.id);
  draw();
}

document.getElementById('arch-tabs').addEventListener('tabchange', (e) => setView(e.detail.view));
document.getElementById('arch-follow').addEventListener('click', follow);
// keep the single panel visible regardless of tab hidden-toggling in common.js
new MutationObserver(() => { document.getElementById('arch-view').hidden = false; }).observe(document.getElementById('arch-view'), { attributes: true, attributeFilter: ['hidden'] });
draw();

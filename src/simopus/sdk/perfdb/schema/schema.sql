-- SimOpus PerfDB, schema version 23. Generated from the declarations in
-- simopus.sdk.perfdb.schema; do not edit. Regenerate with
--   python -m simopus.sdk.perfdb.schema.ddl
-- Requires SQLite >= 3.37 (STRICT tables) with the JSON functions.
PRAGMA application_id = 1397312848;
PRAGMA user_version = 23;

-- ===== tables

CREATE TABLE calibration (
	name TEXT NOT NULL, 
	value TEXT NOT NULL, 
	PRIMARY KEY (name), 
	CHECK (json_valid(value))
)
 STRICT;

CREATE TABLE gpu (
	name TEXT NOT NULL, 
	description TEXT NOT NULL, 
	PRIMARY KEY (name), 
	CHECK (json_valid(description))
)
 STRICT;

CREATE TABLE invocation (
	invocation_id INTEGER NOT NULL, 
	started_at TEXT NOT NULL, 
	command TEXT NOT NULL, 
	"plan" TEXT, 
	image TEXT, 
	source_revision TEXT, 
	PRIMARY KEY (invocation_id), 
	CONSTRAINT invocation_command CHECK (json_valid(command)), 
	CONSTRAINT invocation_plan CHECK (plan IS NULL OR json_valid(plan))
)
 STRICT;

CREATE TABLE kernel_source (
	name TEXT NOT NULL, 
	kind TEXT NOT NULL, 
	env TEXT, 
	PRIMARY KEY (name), 
	CONSTRAINT kernel_source_kind CHECK (kind IN ('operator_library', 'framework_module', 'profiler_component')), 
	CONSTRAINT kernel_source_env CHECK (env IS NULL OR json_type(env) = 'object'), 
	CONSTRAINT kernel_source_profiler_label CHECK (kind <> 'profiler_component' OR env IS NULL)
)
 STRICT;

CREATE TABLE op (
	name TEXT NOT NULL, 
	graph_op TEXT, 
	plan_op TEXT, 
	collected INTEGER NOT NULL, 
	row_name TEXT, 
	kernel_source_kind TEXT NOT NULL, 
	dispatch_exempt_reason TEXT NOT NULL, 
	dispatch_quant TEXT, 
	PRIMARY KEY (name), 
	CONSTRAINT op_collected CHECK (collected IN (0, 1)), 
	CONSTRAINT op_kernel_source_kind CHECK (kernel_source_kind IN ('operator_library', 'framework_module', 'profiler_component')), 
	CONSTRAINT op_rows_are_collected CHECK (row_name IS NULL OR collected = 1), 
	CONSTRAINT op_profiler_component CHECK (kernel_source_kind <> 'profiler_component' OR (collected = 1 AND row_name IS NOT NULL AND dispatch_exempt_reason <> '')), 
	UNIQUE (graph_op), 
	UNIQUE (plan_op)
)
 STRICT;

CREATE TABLE stack (
	stack_id INTEGER NOT NULL, 
	framework TEXT NOT NULL, 
	framework_build TEXT NOT NULL, 
	rocm TEXT NOT NULL, 
	pytorch TEXT, 
	aiter TEXT NOT NULL, 
	composable_kernel TEXT NOT NULL, 
	hipblaslt TEXT NOT NULL, 
	rccl TEXT NOT NULL, 
	amd_driver TEXT, 
	PRIMARY KEY (stack_id)
)
 STRICT;

CREATE TABLE dispatch (
	dispatch_id INTEGER NOT NULL, 
	op TEXT NOT NULL, 
	quant TEXT NOT NULL, 
	exec_mode TEXT, 
	default_kernel_source TEXT NOT NULL, 
	PRIMARY KEY (dispatch_id), 
	CONSTRAINT dispatch_default_is_collected FOREIGN KEY(dispatch_id, default_kernel_source) REFERENCES dispatch_source (dispatch_id, kernel_source) DEFERRABLE INITIALLY DEFERRED, 
	CONSTRAINT dispatch_exec_mode CHECK (exec_mode IS NULL OR exec_mode IN ('eager', 'cuda_graph')), 
	FOREIGN KEY(op) REFERENCES op (name)
)
 STRICT;

CREATE UNIQUE INDEX ux_dispatch_identity ON dispatch (op, quant, coalesce(exec_mode, ''));

CREATE TABLE op_exec_mode (
	op TEXT NOT NULL, 
	position INTEGER NOT NULL, 
	exec_mode TEXT NOT NULL, 
	PRIMARY KEY (op, position), 
	UNIQUE (op, exec_mode), 
	CONSTRAINT op_exec_mode_value CHECK (exec_mode IN ('eager', 'cuda_graph')), 
	FOREIGN KEY(op) REFERENCES op (name)
)
 STRICT;

CREATE TABLE op_field (
	op TEXT NOT NULL, 
	position INTEGER NOT NULL, 
	name TEXT NOT NULL, 
	value_type TEXT NOT NULL, 
	required INTEGER NOT NULL, 
	default_value TEXT, 
	override_value TEXT, 
	in_query_key INTEGER NOT NULL, 
	in_identity INTEGER NOT NULL, 
	in_token_count INTEGER NOT NULL, 
	PRIMARY KEY (op, position), 
	UNIQUE (op, name), 
	CONSTRAINT op_field_value_type CHECK (value_type IN ('int', 'float', 'str')), 
	CONSTRAINT op_field_flags CHECK (required IN (0, 1) AND in_query_key IN (0, 1) AND in_identity IN (0, 1) AND in_token_count IN (0, 1)), 
	CONSTRAINT op_field_required_has_no_default CHECK (required = 0 OR default_value IS NULL), 
	CONSTRAINT op_field_query_key_is_identity CHECK (in_query_key = 0 OR in_identity = 1), 
	CONSTRAINT op_field_default_value CHECK (default_value IS NULL OR json_valid(default_value)), 
	CONSTRAINT op_field_override_value CHECK (override_value IS NULL OR json_valid(override_value)), 
	FOREIGN KEY(op) REFERENCES op (name)
)
 STRICT;

CREATE TABLE op_fixed_field (
	op TEXT NOT NULL, 
	role TEXT NOT NULL, 
	position INTEGER NOT NULL, 
	name TEXT NOT NULL, 
	value TEXT NOT NULL, 
	PRIMARY KEY (op, role, position), 
	UNIQUE (op, role, name), 
	CONSTRAINT op_fixed_field_role CHECK (role IN ('filter', 'constant')), 
	CONSTRAINT op_fixed_field_value CHECK (json_valid(value)), 
	FOREIGN KEY(op) REFERENCES op (name)
)
 STRICT;

CREATE TABLE op_quant_alias (
	op TEXT NOT NULL, 
	quant TEXT NOT NULL, 
	position INTEGER NOT NULL, 
	dispatch_quant TEXT NOT NULL, 
	PRIMARY KEY (op, quant), 
	UNIQUE (op, position), 
	FOREIGN KEY(op) REFERENCES op (name)
)
 STRICT;

CREATE TABLE run (
	run_id INTEGER NOT NULL, 
	gpu TEXT NOT NULL, 
	status TEXT NOT NULL, 
	started_at TEXT NOT NULL, 
	ended_at TEXT, 
	stack_id INTEGER, 
	invocation_id INTEGER, 
	num_starts INTEGER DEFAULT 0 NOT NULL, 
	stdout TEXT, 
	stderr TEXT, 
	PRIMARY KEY (run_id), 
	CONSTRAINT run_status CHECK (status IN ('running', 'completed', 'failed')), 
	CONSTRAINT run_ended CHECK ((status = 'running') = (ended_at IS NULL)), 
	CONSTRAINT run_stack CHECK (status <> 'completed' OR stack_id IS NOT NULL), 
	FOREIGN KEY(gpu) REFERENCES gpu (name), 
	FOREIGN KEY(stack_id) REFERENCES stack (stack_id), 
	FOREIGN KEY(invocation_id) REFERENCES invocation (invocation_id)
)
 STRICT;

CREATE TABLE allreduce (
	run_id INTEGER NOT NULL, 
	tensor_dtype TEXT NOT NULL, 
	tp_size INTEGER NOT NULL, 
	size_bytes INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, tensor_dtype, tp_size, size_bytes), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE attn (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	attn_dtype TEXT NOT NULL, 
	kv_cache_dtype TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_heads INTEGER NOT NULL, 
	num_kv_heads INTEGER NOT NULL, 
	head_dim INTEGER NOT NULL, 
	phase TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, attn_dtype, kv_cache_dtype, exec_mode, num_heads, num_kv_heads, head_dim, phase, batch_size, prefix_len, extend_len), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE dispatch_source (
	dispatch_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	PRIMARY KEY (dispatch_id, position), 
	UNIQUE (dispatch_id, kernel_source), 
	FOREIGN KEY(dispatch_id) REFERENCES dispatch (dispatch_id), 
	FOREIGN KEY(kernel_source) REFERENCES kernel_source (name)
)
 STRICT;

CREATE TABLE ffn_block (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	quant TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	hidden_size INTEGER NOT NULL, 
	intermediate_size INTEGER NOT NULL, 
	tp_size INTEGER NOT NULL, 
	num_tokens INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, quant, exec_mode, hidden_size, intermediate_size, tp_size, num_tokens), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE fused_moe (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	quant TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_experts INTEGER NOT NULL, 
	num_experts_per_tok INTEGER NOT NULL, 
	hidden_size INTEGER NOT NULL, 
	moe_intermediate_size INTEGER NOT NULL, 
	moe_tp_size INTEGER NOT NULL, 
	moe_ep_size INTEGER NOT NULL, 
	distribution TEXT NOT NULL, 
	num_tokens INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, quant, exec_mode, num_experts, num_experts_per_tok, hidden_size, moe_intermediate_size, moe_tp_size, moe_ep_size, distribution, num_tokens), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE gemm (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	quant TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	m INTEGER NOT NULL, 
	n INTEGER NOT NULL, 
	k INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, quant, exec_mode, m, n, k), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE run_gpu_check (
	run_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	command TEXT NOT NULL, 
	exit_status INTEGER, 
	num_gpus INTEGER, 
	gpus_idle INTEGER, 
	error TEXT, 
	output TEXT NOT NULL, 
	PRIMARY KEY (run_id, position), 
	CONSTRAINT run_gpu_check_command CHECK (json_valid(command)), 
	CONSTRAINT run_gpu_check_gpus_idle CHECK (gpus_idle IN (0, 1)), 
	CONSTRAINT run_gpu_check_observed CHECK ((num_gpus IS NULL) = (gpus_idle IS NULL)), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 STRICT;

CREATE TABLE run_model (
	run_id INTEGER NOT NULL, 
	model_path TEXT NOT NULL, 
	PRIMARY KEY (run_id), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 STRICT;

CREATE TABLE run_worker (
	run_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	spec TEXT NOT NULL, 
	PRIMARY KEY (run_id, position), 
	CONSTRAINT run_worker_spec CHECK (json_valid(spec)), 
	FOREIGN KEY(run_id) REFERENCES run (run_id)
)
 STRICT;

CREATE TABLE dspark_run (
	run_id INTEGER NOT NULL, 
	tp_size INTEGER NOT NULL, 
	request_pool_capacity INTEGER NOT NULL, 
	sampler_capacity INTEGER NOT NULL, 
	padding_disabled INTEGER NOT NULL CHECK (padding_disabled IN (0, 1)), 
	has_cpu_seq_lens INTEGER NOT NULL CHECK (has_cpu_seq_lens IN (0, 1)), 
	acceptance_law TEXT NOT NULL, 
	supports_source_work INTEGER NOT NULL CHECK (supports_source_work IN (0, 1)), 
	PRIMARY KEY (run_id), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 STRICT;

CREATE TABLE kda_module (
	run_id INTEGER NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_heads INTEGER NOT NULL, 
	phase TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, exec_mode, num_heads, phase, batch_size, extend_len), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE mla_extend (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	kv_cache_dtype TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_heads INTEGER NOT NULL, 
	batch_size INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, kv_cache_dtype, exec_mode, num_heads, batch_size, prefix_len, extend_len), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE mla_module (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	kv_cache_dtype TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_heads INTEGER NOT NULL, 
	phase TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, kv_cache_dtype, exec_mode, num_heads, phase, batch_size, prefix_len, extend_len), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE mla_ragged_extend (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	kv_cache_dtype TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	num_heads INTEGER NOT NULL, 
	forward_mode TEXT NOT NULL CHECK (forward_mode IN ('EXTEND', 'MIXED')), 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, point), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE moe_module (
	run_id INTEGER NOT NULL, 
	exec_mode TEXT NOT NULL, 
	moe_tp_size INTEGER NOT NULL, 
	moe_ep_size INTEGER NOT NULL, 
	phase TEXT NOT NULL, 
	distribution TEXT NOT NULL, 
	num_tokens INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, exec_mode, moe_tp_size, moe_ep_size, phase, distribution, num_tokens), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE server_prompt (
	run_id INTEGER NOT NULL, 
	kernel_source TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	seq_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, kernel_source, batch_size, seq_len), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE server_run (
	server_run_id INTEGER NOT NULL, 
	run_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	attn_dtype TEXT NOT NULL, 
	kv_cache_dtype TEXT NOT NULL, 
	exec_mode TEXT NOT NULL, 
	tp_size INTEGER NOT NULL, 
	attention_dp_size INTEGER NOT NULL, 
	PRIMARY KEY (server_run_id), 
	UNIQUE (run_id, position), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 STRICT;

CREATE TABLE trace_run (
	trace_run_id INTEGER NOT NULL, 
	run_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	exec_mode TEXT NOT NULL, 
	tp_size INTEGER NOT NULL, 
	moe_ep_size INTEGER NOT NULL, 
	PRIMARY KEY (trace_run_id), 
	UNIQUE (run_id, position), 
	FOREIGN KEY(run_id) REFERENCES run_model (run_id)
)
 STRICT;

CREATE TABLE dspark_run_capture (
	run_id INTEGER NOT NULL, 
	capture_size INTEGER NOT NULL, 
	PRIMARY KEY (run_id, capture_size), 
	FOREIGN KEY(run_id) REFERENCES dspark_run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE dspark_work (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	phase TEXT NOT NULL CHECK (phase IN ('prefill', 'decode')), 
	PRIMARY KEY (run_id, point), 
	FOREIGN KEY(run_id) REFERENCES dspark_run (run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE mla_ragged_extend_request (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	PRIMARY KEY (run_id, point, position), 
	FOREIGN KEY(run_id, point) REFERENCES mla_ragged_extend (run_id, point)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE server_attn_module (
	server_run_id INTEGER NOT NULL, 
	layer_group TEXT NOT NULL, 
	phase TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (server_run_id, layer_group, phase, batch_size, prefix_len, extend_len), 
	FOREIGN KEY(server_run_id) REFERENCES server_run (server_run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE trace_decode (
	trace_run_id INTEGER NOT NULL, 
	component TEXT NOT NULL, 
	batch_size INTEGER NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (trace_run_id, component, batch_size), 
	FOREIGN KEY(trace_run_id) REFERENCES trace_run (trace_run_id)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE dspark_work_decode (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	target_seq_len_upper_bound INTEGER NOT NULL, 
	buffer_capacity INTEGER NOT NULL, 
	buffer_device_matches INTEGER NOT NULL CHECK (buffer_device_matches IN (0, 1)), 
	capture_size INTEGER NOT NULL, 
	target_attention_variant TEXT NOT NULL, 
	verify_plan_cpu_max_seq_len INTEGER, 
	PRIMARY KEY (run_id, point), 
	FOREIGN KEY(run_id, point) REFERENCES dspark_work (run_id, point)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE dspark_work_request (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	prefix_len INTEGER NOT NULL, 
	extend_len INTEGER NOT NULL, 
	max_new_tokens INTEGER NOT NULL, 
	PRIMARY KEY (run_id, point, position), 
	FOREIGN KEY(run_id, point) REFERENCES dspark_work (run_id, point)
)
 WITHOUT ROWID,
 STRICT;

CREATE TABLE dspark_work_segment (
	run_id INTEGER NOT NULL, 
	point INTEGER NOT NULL, 
	segment_kind TEXT NOT NULL, 
	latency_ms REAL NOT NULL CHECK (latency_ms >= 0), 
	PRIMARY KEY (run_id, point, segment_kind), 
	FOREIGN KEY(run_id, point) REFERENCES dspark_work (run_id, point)
)
 WITHOUT ROWID,
 STRICT;

-- ===== triggers of the operation registry

CREATE TRIGGER dispatch_source_insert BEFORE INSERT ON dispatch_source
BEGIN
  SELECT RAISE(ABORT, 'dispatch selects a kernel source that has no routing environment') WHERE (SELECT env FROM kernel_source WHERE name = NEW.kernel_source) IS NULL;
  SELECT RAISE(ABORT, 'dispatch selects a kernel source of another kind than the operation') WHERE (SELECT kind FROM kernel_source WHERE name = NEW.kernel_source) IS NOT (SELECT op.kernel_source_kind FROM dispatch JOIN op ON op.name = dispatch.op WHERE dispatch.dispatch_id = NEW.dispatch_id);
END;

CREATE TRIGGER dispatch_source_update BEFORE UPDATE ON dispatch_source
BEGIN
  SELECT RAISE(ABORT, 'dispatch selects a kernel source that has no routing environment') WHERE (SELECT env FROM kernel_source WHERE name = NEW.kernel_source) IS NULL;
  SELECT RAISE(ABORT, 'dispatch selects a kernel source of another kind than the operation') WHERE (SELECT kind FROM kernel_source WHERE name = NEW.kernel_source) IS NOT (SELECT op.kernel_source_kind FROM dispatch JOIN op ON op.name = dispatch.op WHERE dispatch.dispatch_id = NEW.dispatch_id);
END;

CREATE TRIGGER kernel_source_update BEFORE UPDATE OF kind, env ON kernel_source
WHEN EXISTS (SELECT 1 FROM dispatch_source WHERE kernel_source = OLD.name)
BEGIN
  SELECT RAISE(ABORT, 'dispatch selects a kernel source that has no routing environment') WHERE NEW.env IS NULL;
  SELECT RAISE(ABORT, 'dispatch selects a kernel source of another kind than the operation') WHERE NEW.kind IS NOT OLD.kind;
END;

CREATE TRIGGER op_update BEFORE UPDATE OF kernel_source_kind ON op
WHEN EXISTS (SELECT 1 FROM dispatch WHERE op = OLD.name)
BEGIN
  SELECT RAISE(ABORT, 'dispatch selects a kernel source of another kind than the operation') WHERE NEW.kernel_source_kind IS NOT OLD.kernel_source_kind;
END;

CREATE TRIGGER dispatch_update BEFORE UPDATE OF op ON dispatch
BEGIN
  SELECT RAISE(ABORT, 'dispatch selects a kernel source of another kind than the operation') WHERE (SELECT kernel_source_kind FROM op WHERE name = NEW.op) IS NOT (SELECT kernel_source_kind FROM op WHERE name = OLD.op);
END;

-- ===== views and triggers

CREATE VIEW collection_gemm AS
SELECT t.run_id, t.kernel_source, t.quant, t.exec_mode, t.m, t.n, t.k, t.latency_ms
FROM gemm t;

CREATE TRIGGER collection_gemm_insert INSTEAD OF INSERT ON collection_gemm
BEGIN
  INSERT INTO gemm (run_id, kernel_source, quant, exec_mode, m, n, k, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.quant, NEW.exec_mode, NEW.m, NEW.n, NEW.k, NEW.latency_ms);
END;

CREATE VIEW collection_ffn_block AS
SELECT t.run_id, t.kernel_source, t.quant, t.exec_mode, t.hidden_size, t.intermediate_size, t.tp_size, t.num_tokens, t.latency_ms
FROM ffn_block t;

CREATE TRIGGER collection_ffn_block_insert INSTEAD OF INSERT ON collection_ffn_block
BEGIN
  INSERT INTO ffn_block (run_id, kernel_source, quant, exec_mode, hidden_size, intermediate_size, tp_size, num_tokens, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.quant, NEW.exec_mode, NEW.hidden_size, NEW.intermediate_size, NEW.tp_size, NEW.num_tokens, NEW.latency_ms);
END;

CREATE VIEW collection_attn AS
SELECT t.run_id, t.kernel_source, t.attn_dtype, t.kv_cache_dtype, t.exec_mode, t.num_heads, t.num_kv_heads, t.head_dim, t.phase, t.batch_size, t.prefix_len, t.extend_len, t.latency_ms
FROM attn t;

CREATE TRIGGER collection_attn_insert INSTEAD OF INSERT ON collection_attn
BEGIN
  INSERT INTO attn (run_id, kernel_source, attn_dtype, kv_cache_dtype, exec_mode, num_heads, num_kv_heads, head_dim, phase, batch_size, prefix_len, extend_len, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.attn_dtype, NEW.kv_cache_dtype, NEW.exec_mode, NEW.num_heads, NEW.num_kv_heads, NEW.head_dim, NEW.phase, NEW.batch_size, NEW.prefix_len, NEW.extend_len, NEW.latency_ms);
END;

CREATE VIEW collection_fused_moe AS
SELECT t.run_id, t.kernel_source, t.quant, t.exec_mode, t.num_experts, t.num_experts_per_tok, t.hidden_size, t.moe_intermediate_size, t.moe_tp_size, t.moe_ep_size, t.distribution, t.num_tokens, t.latency_ms
FROM fused_moe t;

CREATE TRIGGER collection_fused_moe_insert INSTEAD OF INSERT ON collection_fused_moe
BEGIN
  INSERT INTO fused_moe (run_id, kernel_source, quant, exec_mode, num_experts, num_experts_per_tok, hidden_size, moe_intermediate_size, moe_tp_size, moe_ep_size, distribution, num_tokens, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.quant, NEW.exec_mode, NEW.num_experts, NEW.num_experts_per_tok, NEW.hidden_size, NEW.moe_intermediate_size, NEW.moe_tp_size, NEW.moe_ep_size, NEW.distribution, NEW.num_tokens, NEW.latency_ms);
END;

CREATE VIEW collection_allreduce AS
SELECT t.run_id, t.tensor_dtype, t.tp_size, t.size_bytes, t.latency_ms
FROM allreduce t;

CREATE TRIGGER collection_allreduce_insert INSTEAD OF INSERT ON collection_allreduce
BEGIN
  INSERT INTO allreduce (run_id, tensor_dtype, tp_size, size_bytes, latency_ms) VALUES (NEW.run_id, NEW.tensor_dtype, NEW.tp_size, NEW.size_bytes, NEW.latency_ms);
END;

CREATE VIEW collection_mla_module AS
SELECT t.run_id, m.model_path, t.kernel_source, t.kv_cache_dtype, t.exec_mode, t.num_heads, t.phase, t.batch_size, t.prefix_len, t.extend_len, t.latency_ms
FROM mla_module t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_mla_module_insert INSTEAD OF INSERT ON collection_mla_module
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_mla_module: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO mla_module (run_id, kernel_source, kv_cache_dtype, exec_mode, num_heads, phase, batch_size, prefix_len, extend_len, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.kv_cache_dtype, NEW.exec_mode, NEW.num_heads, NEW.phase, NEW.batch_size, NEW.prefix_len, NEW.extend_len, NEW.latency_ms);
END;

CREATE VIEW collection_mla_extend AS
SELECT t.run_id, m.model_path, t.kernel_source, t.kv_cache_dtype, t.exec_mode, t.num_heads, t.batch_size, t.prefix_len, t.extend_len, t.latency_ms
FROM mla_extend t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_mla_extend_insert INSTEAD OF INSERT ON collection_mla_extend
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_mla_extend: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO mla_extend (run_id, kernel_source, kv_cache_dtype, exec_mode, num_heads, batch_size, prefix_len, extend_len, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.kv_cache_dtype, NEW.exec_mode, NEW.num_heads, NEW.batch_size, NEW.prefix_len, NEW.extend_len, NEW.latency_ms);
END;

CREATE VIEW collection_kda_module AS
SELECT t.run_id, m.model_path, t.exec_mode, t.num_heads, t.phase, t.batch_size, t.extend_len, t.latency_ms
FROM kda_module t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_kda_module_insert INSTEAD OF INSERT ON collection_kda_module
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_kda_module: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO kda_module (run_id, exec_mode, num_heads, phase, batch_size, extend_len, latency_ms) VALUES (NEW.run_id, NEW.exec_mode, NEW.num_heads, NEW.phase, NEW.batch_size, NEW.extend_len, NEW.latency_ms);
END;

CREATE VIEW collection_trace_decode AS
SELECT r.run_id, m.model_path, r.position, r.exec_mode, r.tp_size, r.moe_ep_size, t.component, t.batch_size, t.latency_ms
FROM trace_decode t JOIN trace_run r USING (trace_run_id) JOIN run_model m USING (run_id);

CREATE TRIGGER collection_trace_decode_insert INSTEAD OF INSERT ON collection_trace_decode
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_trace_decode: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO trace_run (run_id, position, exec_mode, tp_size, moe_ep_size) SELECT NEW.run_id, NEW.position, NEW.exec_mode, NEW.tp_size, NEW.moe_ep_size WHERE NOT EXISTS (SELECT 1 FROM trace_run WHERE run_id = NEW.run_id AND position = NEW.position);
  SELECT RAISE(ABORT, 'collection_trace_decode: run-level columns differ within one start of the target') WHERE NOT EXISTS (SELECT 1 FROM trace_run WHERE run_id IS NEW.run_id AND position IS NEW.position AND exec_mode IS NEW.exec_mode AND tp_size IS NEW.tp_size AND moe_ep_size IS NEW.moe_ep_size);
  INSERT INTO trace_decode (trace_run_id, component, batch_size, latency_ms) VALUES ((SELECT trace_run_id FROM trace_run WHERE run_id = NEW.run_id AND position = NEW.position), NEW.component, NEW.batch_size, NEW.latency_ms);
END;

CREATE VIEW collection_server_attn_module AS
SELECT r.run_id, m.model_path, r.position, r.attn_dtype, r.kv_cache_dtype, r.exec_mode, r.tp_size, r.attention_dp_size, t.layer_group, t.phase, t.batch_size, t.prefix_len, t.extend_len, t.latency_ms
FROM server_attn_module t JOIN server_run r USING (server_run_id) JOIN run_model m USING (run_id);

CREATE TRIGGER collection_server_attn_module_insert INSTEAD OF INSERT ON collection_server_attn_module
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_server_attn_module: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO server_run (run_id, position, attn_dtype, kv_cache_dtype, exec_mode, tp_size, attention_dp_size) SELECT NEW.run_id, NEW.position, NEW.attn_dtype, NEW.kv_cache_dtype, NEW.exec_mode, NEW.tp_size, NEW.attention_dp_size WHERE NOT EXISTS (SELECT 1 FROM server_run WHERE run_id = NEW.run_id AND position = NEW.position);
  SELECT RAISE(ABORT, 'collection_server_attn_module: run-level columns differ within one start of the target') WHERE NOT EXISTS (SELECT 1 FROM server_run WHERE run_id IS NEW.run_id AND position IS NEW.position AND attn_dtype IS NEW.attn_dtype AND kv_cache_dtype IS NEW.kv_cache_dtype AND exec_mode IS NEW.exec_mode AND tp_size IS NEW.tp_size AND attention_dp_size IS NEW.attention_dp_size);
  INSERT INTO server_attn_module (server_run_id, layer_group, phase, batch_size, prefix_len, extend_len, latency_ms) VALUES ((SELECT server_run_id FROM server_run WHERE run_id = NEW.run_id AND position = NEW.position), NEW.layer_group, NEW.phase, NEW.batch_size, NEW.prefix_len, NEW.extend_len, NEW.latency_ms);
END;

CREATE VIEW collection_server_prompt AS
SELECT t.run_id, m.model_path, t.kernel_source, t.batch_size, t.seq_len, t.latency_ms
FROM server_prompt t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_server_prompt_insert INSTEAD OF INSERT ON collection_server_prompt
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_server_prompt: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO server_prompt (run_id, kernel_source, batch_size, seq_len, latency_ms) VALUES (NEW.run_id, NEW.kernel_source, NEW.batch_size, NEW.seq_len, NEW.latency_ms);
END;

CREATE VIEW collection_moe_module AS
SELECT t.run_id, m.model_path, t.exec_mode, t.moe_tp_size, t.moe_ep_size, t.phase, t.distribution, t.num_tokens, t.latency_ms
FROM moe_module t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_moe_module_insert INSTEAD OF INSERT ON collection_moe_module
BEGIN
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_moe_module: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO moe_module (run_id, exec_mode, moe_tp_size, moe_ep_size, phase, distribution, num_tokens, latency_ms) VALUES (NEW.run_id, NEW.exec_mode, NEW.moe_tp_size, NEW.moe_ep_size, NEW.phase, NEW.distribution, NEW.num_tokens, NEW.latency_ms);
END;

CREATE VIEW collection_mla_ragged_extend AS
SELECT t.run_id, m.model_path, t.point, t.kernel_source, t.kv_cache_dtype, t.exec_mode,
       t.num_heads, t.forward_mode,
       (SELECT json_group_array(json_array(prefix_len, extend_len))
          FROM (SELECT prefix_len, extend_len FROM mla_ragged_extend_request q
                 WHERE q.run_id = t.run_id AND q.point = t.point ORDER BY position)) AS requests,
       t.latency_ms
FROM mla_ragged_extend t JOIN run_model m USING (run_id);

CREATE TRIGGER collection_mla_ragged_extend_insert INSTEAD OF INSERT ON collection_mla_ragged_extend
BEGIN
  SELECT RAISE(ABORT, 'collection_mla_ragged_extend: a row needs its requests')
   WHERE NEW.requests IS NULL OR json_array_length(NEW.requests) = 0;
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_mla_ragged_extend: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO mla_ragged_extend (run_id, point, kernel_source, kv_cache_dtype, exec_mode,
                               num_heads, forward_mode, latency_ms)
  VALUES (NEW.run_id, NEW.point, NEW.kernel_source, NEW.kv_cache_dtype, NEW.exec_mode,
          NEW.num_heads, NEW.forward_mode, NEW.latency_ms);
  INSERT INTO mla_ragged_extend_request (run_id, point, position, prefix_len, extend_len)
  SELECT NEW.run_id, NEW.point, j.key, json_extract(j.value, '$[0]'),
         json_extract(j.value, '$[1]')
    FROM json_each(NEW.requests) j;
END;

CREATE VIEW collection_dspark_segment_prefill AS
SELECT g.run_id, m.model_path, r.tp_size, r.request_pool_capacity, r.sampler_capacity, r.padding_disabled, r.has_cpu_seq_lens, r.acceptance_law, r.supports_source_work,
       (SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture c
         WHERE c.run_id = g.run_id ORDER BY capture_size)) AS capture_sizes,
       g.point,
       (SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))
          FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request q
                 WHERE q.run_id = g.run_id AND q.point = g.point ORDER BY position)) AS requests,
       g.segment_kind, g.latency_ms
FROM dspark_work_segment g
JOIN dspark_work w USING (run_id, point)
JOIN dspark_run r USING (run_id)
JOIN run_model m USING (run_id)
WHERE w.phase = 'prefill';

CREATE TRIGGER collection_dspark_segment_prefill_insert INSTEAD OF INSERT ON collection_dspark_segment_prefill
BEGIN
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: a row needs its requests and captured sizes')
   WHERE NEW.requests IS NULL OR json_array_length(NEW.requests) = 0
      OR NEW.capture_sizes IS NULL OR json_array_length(NEW.capture_sizes) = 0;
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO dspark_run (run_id, tp_size, request_pool_capacity, sampler_capacity, padding_disabled, has_cpu_seq_lens, acceptance_law, supports_source_work) SELECT NEW.run_id, NEW.tp_size, NEW.request_pool_capacity, NEW.sampler_capacity, NEW.padding_disabled, NEW.has_cpu_seq_lens, NEW.acceptance_law, NEW.supports_source_work WHERE NOT EXISTS (SELECT 1 FROM dspark_run WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: run-level columns differ within one run') WHERE NOT EXISTS (SELECT 1 FROM dspark_run WHERE run_id IS NEW.run_id AND tp_size IS NEW.tp_size AND request_pool_capacity IS NEW.request_pool_capacity AND sampler_capacity IS NEW.sampler_capacity AND padding_disabled IS NEW.padding_disabled AND has_cpu_seq_lens IS NEW.has_cpu_seq_lens AND acceptance_law IS NEW.acceptance_law AND supports_source_work IS NEW.supports_source_work);
  INSERT INTO dspark_run_capture (run_id, capture_size)
  SELECT NEW.run_id, value FROM json_each(NEW.capture_sizes)
   WHERE NOT EXISTS (SELECT 1 FROM dspark_run_capture WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: captured sizes differ within one run')
   WHERE (SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture
       WHERE run_id = NEW.run_id ORDER BY capture_size))
      IS NOT (SELECT json_group_array(value) FROM
               (SELECT value FROM json_each(NEW.capture_sizes) ORDER BY value));
  INSERT INTO dspark_work (run_id, point, phase)
  SELECT NEW.run_id, NEW.point, 'prefill' WHERE NOT EXISTS
    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point);
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: the work has another phase') WHERE NOT EXISTS
    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point
       AND phase = 'prefill');
  INSERT INTO dspark_work_request (run_id, point, position, prefix_len, extend_len, max_new_tokens)
  SELECT NEW.run_id, NEW.point, key, json_extract(value, '$[0]'), json_extract(value, '$[1]'),
         json_extract(value, '$[2]') FROM json_each(NEW.requests)
   WHERE NOT EXISTS (SELECT 1 FROM dspark_work_request
                      WHERE run_id = NEW.run_id AND point = NEW.point);
  SELECT RAISE(ABORT, 'collection_dspark_segment_prefill: requests differ within one work')
   WHERE (SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))
       FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request
              WHERE run_id = NEW.run_id AND point = NEW.point ORDER BY position))
      IS NOT (SELECT json_group_array(json_array(json_extract(value, '$[0]'),
                json_extract(value, '$[1]'), json_extract(value, '$[2]')))
                FROM json_each(NEW.requests));
  INSERT INTO dspark_work_segment (run_id, point, segment_kind, latency_ms)
  VALUES (NEW.run_id, NEW.point, NEW.segment_kind, NEW.latency_ms);
END;

CREATE VIEW collection_dspark_segment_decode AS
SELECT g.run_id, m.model_path, r.tp_size, r.request_pool_capacity, r.sampler_capacity, r.padding_disabled, r.has_cpu_seq_lens, r.acceptance_law, r.supports_source_work,
       (SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture c
         WHERE c.run_id = g.run_id ORDER BY capture_size)) AS capture_sizes,
       g.point,
       (SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))
          FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request q
                 WHERE q.run_id = g.run_id AND q.point = g.point ORDER BY position)) AS requests,
       d.target_seq_len_upper_bound, d.buffer_capacity, d.buffer_device_matches, d.capture_size, d.target_attention_variant, d.verify_plan_cpu_max_seq_len,
       g.segment_kind, g.latency_ms
FROM dspark_work_segment g
JOIN dspark_work w USING (run_id, point)
JOIN dspark_work_decode d USING (run_id, point)
JOIN dspark_run r USING (run_id)
JOIN run_model m USING (run_id)
WHERE w.phase = 'decode';

CREATE TRIGGER collection_dspark_segment_decode_insert INSTEAD OF INSERT ON collection_dspark_segment_decode
BEGIN
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: a row needs its requests and captured sizes')
   WHERE NEW.requests IS NULL OR json_array_length(NEW.requests) = 0
      OR NEW.capture_sizes IS NULL OR json_array_length(NEW.capture_sizes) = 0;
  INSERT INTO run_model (run_id, model_path) SELECT NEW.run_id, NEW.model_path WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: model differs within one run') WHERE NOT EXISTS (SELECT 1 FROM run_model WHERE run_id IS NEW.run_id AND model_path IS NEW.model_path);
  INSERT INTO dspark_run (run_id, tp_size, request_pool_capacity, sampler_capacity, padding_disabled, has_cpu_seq_lens, acceptance_law, supports_source_work) SELECT NEW.run_id, NEW.tp_size, NEW.request_pool_capacity, NEW.sampler_capacity, NEW.padding_disabled, NEW.has_cpu_seq_lens, NEW.acceptance_law, NEW.supports_source_work WHERE NOT EXISTS (SELECT 1 FROM dspark_run WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: run-level columns differ within one run') WHERE NOT EXISTS (SELECT 1 FROM dspark_run WHERE run_id IS NEW.run_id AND tp_size IS NEW.tp_size AND request_pool_capacity IS NEW.request_pool_capacity AND sampler_capacity IS NEW.sampler_capacity AND padding_disabled IS NEW.padding_disabled AND has_cpu_seq_lens IS NEW.has_cpu_seq_lens AND acceptance_law IS NEW.acceptance_law AND supports_source_work IS NEW.supports_source_work);
  INSERT INTO dspark_run_capture (run_id, capture_size)
  SELECT NEW.run_id, value FROM json_each(NEW.capture_sizes)
   WHERE NOT EXISTS (SELECT 1 FROM dspark_run_capture WHERE run_id = NEW.run_id);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: captured sizes differ within one run')
   WHERE (SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture
       WHERE run_id = NEW.run_id ORDER BY capture_size))
      IS NOT (SELECT json_group_array(value) FROM
               (SELECT value FROM json_each(NEW.capture_sizes) ORDER BY value));
  INSERT INTO dspark_work (run_id, point, phase)
  SELECT NEW.run_id, NEW.point, 'decode' WHERE NOT EXISTS
    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: the work has another phase') WHERE NOT EXISTS
    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point
       AND phase = 'decode');
  INSERT INTO dspark_work_request (run_id, point, position, prefix_len, extend_len, max_new_tokens)
  SELECT NEW.run_id, NEW.point, key, json_extract(value, '$[0]'), json_extract(value, '$[1]'),
         json_extract(value, '$[2]') FROM json_each(NEW.requests)
   WHERE NOT EXISTS (SELECT 1 FROM dspark_work_request
                      WHERE run_id = NEW.run_id AND point = NEW.point);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: requests differ within one work')
   WHERE (SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))
       FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request
              WHERE run_id = NEW.run_id AND point = NEW.point ORDER BY position))
      IS NOT (SELECT json_group_array(json_array(json_extract(value, '$[0]'),
                json_extract(value, '$[1]'), json_extract(value, '$[2]')))
                FROM json_each(NEW.requests));
  INSERT INTO dspark_work_decode (run_id, point, target_seq_len_upper_bound, buffer_capacity, buffer_device_matches, capture_size, target_attention_variant, verify_plan_cpu_max_seq_len) SELECT NEW.run_id, NEW.point, NEW.target_seq_len_upper_bound, NEW.buffer_capacity, NEW.buffer_device_matches, NEW.capture_size, NEW.target_attention_variant, NEW.verify_plan_cpu_max_seq_len WHERE NOT EXISTS (SELECT 1 FROM dspark_work_decode WHERE run_id = NEW.run_id AND point = NEW.point);
  SELECT RAISE(ABORT, 'collection_dspark_segment_decode: decode facts differ within one work') WHERE NOT EXISTS (SELECT 1 FROM dspark_work_decode WHERE run_id IS NEW.run_id AND point IS NEW.point AND target_seq_len_upper_bound IS NEW.target_seq_len_upper_bound AND buffer_capacity IS NEW.buffer_capacity AND buffer_device_matches IS NEW.buffer_device_matches AND capture_size IS NEW.capture_size AND target_attention_variant IS NEW.target_attention_variant AND verify_plan_cpu_max_seq_len IS NEW.verify_plan_cpu_max_seq_len);
  INSERT INTO dspark_work_segment (run_id, point, segment_kind, latency_ms)
  VALUES (NEW.run_id, NEW.point, NEW.segment_kind, NEW.latency_ms);
END;

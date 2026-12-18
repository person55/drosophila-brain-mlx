# Graph Report - drosophila-brain-mlx  (2026-12-18)

## Corpus Check
- 113 files · ~125,694 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 3)

## Summary
- 1738 nodes · 4095 edges · 86 communities (79 shown, 7 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 196 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e417b336`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- experiment.py
- test_engines.py
- compile_pack.py
- Context
- core.py
- Stimulus Survey (Film Stimulus and Seven Others)
- soma_positions
- run
- run
- run
- test_experiment.py
- restoration.js
- web_learning.py
- validate_notebook.py
- mlx_core
- test_spike_record.py
- test_stimulus_flybrain.py
- test_verify_pack.py
- numpy
- body.js
- test_benchmark.py
- test_validate_notebook.py
- Recorder
- test_shuffle_pack.py
- pyarrow
- build_atlas.py
- test_web_api.py
- frame
- test_brian2.py
- pytest
- test_compile_pack.py
- experiment.js
- mlx_core
- app.js
- verify_web.py
- web_api.py
- argparse
- 초파리 연결망 개발과 실험 기록
- json
- lif
- GpuQueue
- FakeBackend
- Backend
- Handler
- MLX Optimisation Checklist
- pathlib
- numpy
- assemble
- control_demo.py
- WebServer
- exp02.py
- agent.sh
- CLAUDE.md
- engine_fused.py
- verify_exp02r.py
- 감각 경로별 후속 실험과 원문
- EXP-03-plan.md
- balance.js
- EXP-02R · 연결 복원과 판별 근거
- exp04.py
- 초파리 연결망에서 학습의 내부를 볼 수 있을까
- test_bench_brian2.py
- EXP-02 · 무엇을 근거로 자극을 판별하는가
- pyarrow_parquet
- FlyWire 3D · 구현 계약
- fetch_upstream.sh
- EXP-01 · 학습 전 연결망의 당 자극 반응
- DEVELOPMENT.md
- bench_brian2.py
- drosophila-brain-mlx
- EXP-03 · 가중치 25개 조합과 단맛·쓴맛·물의 상호작용
- exp03_sense.py
- parametrize
- test_exp03.py
- EXP-04 · 초파리의 걸음이 다음 감각 입력을 바꾸는가
- apng
- _check
- MaleCNS v1.0 Flat-Connectome Release (Janelia)
- test_stimulus_survey.py
- exp01
- verify_exp03.py
- probe_readout.py
- RUST-REVIEW.md
- 초파리 신경망의 연산적 탐색
- test_default_params_are_upstreams_in_si_units
- test_params_this_engine_cannot_run_raise

## God Nodes (most connected - your core abstractions)
1. `FakeBackend` - 46 edges
2. `fetch()` - 44 edges
3. `_error()` - 36 edges
4. `run()` - 25 edges
5. `run_exp()` - 25 edges
6. `Pack` - 24 edges
7. `Context` - 22 edges
8. `Handler` - 21 edges
9. `CheckLog` - 21 edges
10. `main()` - 21 edges

## Surprising Connections (you probably didn't know these)
- `decay_v and v0_term Constants (1 ulp Off When Printed)` --references--> `constants_f32()`  [INFERRED]
  docs/mlx-notes.md → src/lif/core.py
- `계산 및 표시` --references--> `run()`  [INFERRED]
  docs/WEB_API.md → src/lif/engine_fused.py
- `재현 조건과 해석 범위` --references--> `run_exp()`  [INFERRED]
  docs/EXP-01.md → src/lif/experiment.py
- `Trial Protocol (30 Trials x 1 s, Shared Seed 0)` --conceptually_related_to--> `run_exp()`  [INFERRED]
  docs/figures/control-demo.svg → src/lif/experiment.py
- `Pass Float Constants to Compiled Functions as Arguments` --references--> `run()`  [INFERRED]
  docs/mlx-notes.md → src/lif/engine_chunked.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Controlled Real vs Shuffled Wiring Comparison** — docs_figures_control_demo_trial_protocol, docs_figures_control_demo_degree_preserving_shuffle_control, docs_figures_control_demo_real_wiring, docs_figures_control_demo_shuffled_wiring, docs_figures_control_demo_input_arrival_check [EXTRACTED 1.00]
- **Four Parity-Gated Engine Lanes** — src_lif_engine_naive, src_lif_engine_chunked, src_lif_engine_metal, src_lif_engine_fused, readme_parity_gate [EXTRACTED 1.00]
- **Three Correctness Gates** — readme_parity_gate, readme_brian2_validation, readme_notebook_validation [EXTRACTED 1.00]
- **Three Findings from 22 s to 0.29 s per Biological Second** — readme_finding_dense_problem, readme_finding_load_imbalance, readme_finding_intermediate_materialisation [EXTRACTED 1.00]
- **Activity Film Rendering: Spike Bins and Soma Positions to Animated PNG** — src_lif_activity_film_spike_bins, src_lif_activity_film_soma_positions, src_lif_activity_film_view, src_lif_activity_film_frame, src_lif_activity_film_apng, docs_figures_activity_film [INFERRED 0.95]

## Communities (86 total, 7 thin omitted)

### Community 0 - "experiment.py"
Cohesion: 0.07
Nodes (23): Spiking Gathers at the Posterior Tip of the Ventral Nerve Cord, MaleCNS Name Resolution (Instance, Else Type), main(), load_pack(), Pack, _check_source(), _default_pack(), _lane() (+15 more)

### Community 1 - "test_engines.py"
Cohesion: 0.05
Nodes (34): pack(), plain_naive(), recorded(), relay(), run_lane(), _second_set(), silencing_case(), _spikes_per_chunk() (+26 more)

### Community 2 - "compile_pack.py"
Cohesion: 0.07
Nodes (28): Source-Major CSR Pack Format, build_csr(), check_edges(), check_id_mapping(), CheckLog, load_edges(), load_neurons(), main() (+20 more)

### Community 3 - "Context"
Cohesion: 0.06
Nodes (27): Context, active, c, conductance, diff, dst, id, index (+19 more)

### Community 4 - "core.py"
Cohesion: 0.09
Nodes (15): Brian2 2.10.1 Simulator (CeCILL-2.1), Brian2 (unless refractory) Write Shielding, Brian2 Spike-Time Gate (800-Neuron Subnetwork), Brian2-Preserving Tick Ordering, run(), as_pack(), build(), SubNet (+7 more)

### Community 5 - "Stimulus Survey (Film Stimulus and Seven Others)"
Cohesion: 0.17
Nodes (13): LB3a Water-Taste Neurons (ppk28), LB3b and LB3c Sweet-Sensing Taste Neurons (Gr64f-GAL4), Tastekin et al. Drosophila Taste-Feeding Connectome (bioRxiv 2025), Self-Sustaining Abdominal VNC State (A7 to A10), MaleCNS Sweet-Taste Activity Film, DNp01 Giant Fiber Neurons, JO-CM_R Johnston's Organ Neurons, LC4_R Visual Neurons (Vision Stimulus) (+5 more)

### Community 7 - "run"
Cohesion: 0.09
Nodes (11): constants_f32(), initial_state(), make_step(), step(), run(), encode(), fresh(), fresh() (+3 more)

### Community 8 - "run"
Cohesion: 0.19
Nodes (3): Course, drive_targets(), run()

### Community 9 - "run"
Cohesion: 0.08
Nodes (13): Dense Dispatch with Early Exits, Silencing Mask (silenced=), silenced_mask(), Feedback, run(), encode(), make_step(), step() (+5 more)

### Community 10 - "test_experiment.py"
Cohesion: 0.13
Nodes (5): experiment_file(), pack(), sets(), test_each_trial_is_the_engine_run_with_seed_plus_trial(), test_params_take_brian2_quantities()

### Community 11 - "restoration.js"
Cohesion: 0.18
Nodes (32): axisLimit(), byKind, compare(), add(), effect(), el(), fmt(), graph() (+24 more)

### Community 12 - "web_learning.py"
Cohesion: 0.19
Nodes (7): compute(), Learning, LearningUnavailable, read_weights(), ridge(), spikes_path(), train_counts()

### Community 13 - "validate_notebook.py"
Cohesion: 0.12
Nodes (9): code_cells(), compare(), Comparison, main(), prepare(), problems(), run_cells(), trial_counts() (+1 more)

### Community 14 - "mlx_core"
Cohesion: 0.13
Nodes (12): stimulus(), test_a_second_set_is_appended_and_leaves_the_first_sets_draws_alone(), test_a_stimulus_needs_non_negative_integer_targets_in_one_dimension(), test_a_stimulus_needs_one_bool_draw_per_tick_and_target(), test_a_stimulus_refuses_a_target_listed_twice(), test_an_empty_set_draws_nothing(), test_make_stimulus_for_refuses_a_neuron_in_both_sets(), test_make_stimulus_for_refuses_a_neuron_listed_twice_in_one_set() (+4 more)

### Community 15 - "test_spike_record.py"
Cohesion: 0.13
Nodes (10): _nonzero_events(), _submit(), test_cap_must_fit_an_mlx_shape(), test_chunks_are_offset_by_their_first_tick_and_sorted_across_chunks(), test_events_match_nonzero(), test_no_spikes_gives_an_empty_event_array(), test_overflow_names_the_chunk_and_a_full_cap_does_not_raise(), test_record_overflow_survives_pickling() (+2 more)

### Community 16 - "test_stimulus_flybrain.py"
Cohesion: 0.13
Nodes (9): _bernoulli(), _splitmix64(), test_a_rate_that_is_not_a_finite_non_negative_number_is_refused(), test_a_rate_that_would_need_more_than_one_draw_per_tick_is_refused(), test_flybrains_own_test_configuration_draws_where_it_does(), test_targets_follow_the_id_list_not_the_pack_order(), test_targets_refuses_a_pack_missing_a_sugar_grn(), test_the_sugar_drive_makes_the_input_spike_count_the_benchmark_reports() (+1 more)

### Community 17 - "test_verify_pack.py"
Cohesion: 0.18
Nodes (10): repack(), _sources(), test_a_count_that_disagrees_with_the_raw_table_is_caught(), test_a_destination_moved_between_two_rows_is_caught(), test_a_pack_that_matches_its_sources_verifies(), test_a_pack_whose_neurons_are_not_the_csv_neurons_is_caught(), test_a_raw_source_replaced_since_the_compile_is_caught(), test_an_array_that_no_longer_matches_its_manifest_hash_is_caught() (+2 more)

### Community 18 - "numpy"
Cohesion: 0.17
Nodes (13): _annotations(), _cloud(), test_a_frame_lights_the_pixel_of_the_neuron_that_spiked_and_nothing_when_none_did(), test_bins_must_be_whole_ticks_that_tile_the_run_and_spikes_must_lie_on_its_ticks(), test_half_a_turn_mirrors_the_picture_and_swaps_near_and_far(), test_soma_positions_are_in_pack_order_and_nan_where_the_table_has_none(), test_soma_positions_refuse_what_they_cannot_place(), test_spikes_are_counted_per_neuron_per_bin_on_whole_ticks() (+5 more)

### Community 19 - "body.js"
Cohesion: 0.14
Nodes (29): byId(), clamp(), createArena(), draw(), frame(), orbit(), reset(), scale() (+21 more)

### Community 20 - "test_benchmark.py"
Cohesion: 0.19
Nodes (8): run_benchmark(), test_a_run_length_below_one_is_refused_before_the_pack_is_read(), test_quick_and_ticks_cannot_be_combined(), test_results_file_keeps_the_wall_clock_seconds_of_every_run(), test_results_file_names_the_dataset(), test_results_file_names_the_stimulus_that_ran(), test_results_file_records_the_edge_split_of_each_kernel_lane(), test_results_go_to_the_repository_by_default_wherever_it_is_run_from()

### Community 21 - "test_validate_notebook.py"
Cohesion: 0.17
Nodes (12): _comparison(), _from_counts(), _notebook(), _spikes(), test_a_failing_cell_is_named_and_the_directory_is_restored(), test_code_cells_leave_out_cells_with_shell_commands_and_keep_the_order(), test_compare_gives_rates_and_the_z_of_their_difference_over_trials(), test_problems_flag_the_spikes_per_trial_the_readout_neuron_and_too_many_outliers() (+4 more)

### Community 23 - "test_shuffle_pack.py"
Cohesion: 0.25
Nodes (11): _csr(), _real_pack(), _shuffled(), test_a_table_that_is_not_source_major_csr_is_refused(), test_every_neuron_keeps_its_in_and_out_degree(), test_every_source_keeps_its_counts_so_its_sign_and_out_weight(), test_it_never_replaces_a_pack_that_is_not_shuffled(), test_repeats_left_after_the_last_round_are_refused() (+3 more)

### Community 24 - "pyarrow"
Cohesion: 0.31
Nodes (9): _annotations(), _pack(), test_a_name_selects_its_instance_else_every_neuron_of_its_type(), test_a_pack_loaded_from_a_string_path_finds_its_sidecar(), test_a_sidecar_that_does_not_match_its_pack_is_refused(), test_run_exp_resolves_names_from_the_malecns_sidecar(), test_the_sidecar_is_recorded_in_the_manifest_and_loads_with_the_pack(), test_the_table_lists_the_pack_neurons_in_pack_order() (+1 more)

### Community 25 - "build_atlas.py"
Cohesion: 0.18
Nodes (10): annotations(), body(), visit(), display(), local(), main(), output_polarity(), regions() (+2 more)

### Community 26 - "test_web_api.py"
Cohesion: 0.08
Nodes (21): atlas(), backend(), _draws(), exp02(), exp02r(), exp03(), exp04(), _manifest() (+13 more)

### Community 27 - "frame"
Cohesion: 0.13
Nodes (11): Orthographic View Turning Once About the CNS Long Axis, Blue Soma-Position Fog (Brain Above, Ventral Nerve Cord Below), Orange-to-White Spike Glow per 10 ms Bin, Time Label and Progress Bar (10 ms to 1000 ms), _blur(), draw_text(), frame(), _scene_rgb() (+3 more)

### Community 28 - "test_brian2.py"
Cohesion: 0.36
Nodes (4): _compare(), test_fused_spike_times_are_within_float32_rounding(), test_fused_spike_times_equal_brian2_until_float32_moves_one(), test_ref64_spike_times_equal_brian2()

### Community 29 - "pytest"
Cohesion: 0.39
Nodes (7): _figure(), _heights(), _row(), test_a_silent_row_still_has_an_axis(), test_rate_over_time_is_spikes_per_neuron_per_trial_per_second_of_bin(), test_rate_over_time_refuses_bins_that_do_not_tile_the_run_and_spikes_outside_it(), test_the_figure_has_one_bar_per_bin_and_a_y_axis_shared_within_each_row()

### Community 30 - "test_compile_pack.py"
Cohesion: 0.17
Nodes (6): test_it_refuses_a_directory_that_is_not_a_pack(), test_it_refuses_a_directory_whose_manifest_is_not_a_pack_manifest(), test_it_replaces_a_pack_in_place(), test_it_writes_a_pack_that_loads_back(), _write(), test_feedback_chunking_and_state()

### Community 31 - "experiment.js"
Cohesion: 0.24
Nodes (28): button(), chooseStage(), chooseTask(), describe(), describeRollback(), drawPlot(), el(), formatScore() (+20 more)

### Community 32 - "mlx_core"
Cohesion: 0.15
Nodes (6): csr_propagate Kernel Example, #pragma clang fp contract(off), mx.fast.metal_kernel API, flyBrain MLX Lane (CSR metal_kernel, One Thread per Source Neuron), _kernel_for(), RunResult

### Community 33 - "app.js"
Cohesion: 0.06
Nodes (81): advance(), blockOutput(), cellTypes, choose(), clamp(), colorRegions(), counters, describe() (+73 more)

### Community 34 - "verify_web.py"
Cohesion: 0.12
Nodes (14): brief(), check_run(), drive(), get(), index(), induced(), main(), attempt() (+6 more)

### Community 35 - "web_api.py"
Cohesion: 0.12
Nodes (10): _encoded_run(), _flywire_id(), _json_bytes(), _log(), main(), parse_run_query(), QueryError, RunQuery (+2 more)

### Community 36 - "argparse"
Cohesion: 0.14
Nodes (10): 재현 조건과 해석 범위, 계산 및 표시, Hub Drive (100 Highest Out-Degree Neurons at 150 Hz), MaleCNS Benchmark (2,000 Ticks, 100 Hubs, K=8), Second Stimulus Set (targets2= and rate2_hz=), _chip(), main(), make_stimulus() (+2 more)

### Community 37 - "초파리 연결망 개발과 실험 기록"
Cohesion: 0.15
Nodes (13): 3D 전환 검증, 가중치 균형과 감각 통합, 개발 전 상태, 검증 기록, 다음 작업을 나눠서 실행할 때, 먼저 실행하기, 병렬 개발 순서, 비교 기준 (+5 more)

### Community 38 - "json"
Cohesion: 0.15
Nodes (9): content_sha256(), main(), mc_sign(), read_flywire(), read_malecns(), reader_for(), Report, sha256_array() (+1 more)

### Community 39 - "lif"
Cohesion: 0.21
Nodes (5): pack(), stim(), test_a_chunked_lane_refuses_a_non_positive_chunk(), test_a_kernel_lane_refuses_a_non_positive_edge_split(), test_every_lane_refuses_a_negative_warmup()

### Community 40 - "GpuQueue"
Cohesion: 0.18
Nodes (3): Busy, GpuQueue, _Job

### Community 41 - "FakeBackend"
Cohesion: 0.12
Nodes (36): _error(), FakeBackend, fetch(), test_a_full_queue_answers_503_and_health_stays_responsive(), test_a_silence_id_missing_from_the_pack_answers_400(), test_atlas_files_are_served(), test_atlas_size_limit_and_missing_directory(), test_backend_failures_map_to_503_and_500_without_leaking_details() (+28 more)

### Community 42 - "Backend"
Cohesion: 0.13
Nodes (6): Backend, _clear_cache(), lif_constants(), _Loaded, PackUnavailable, silence_index()

### Community 44 - "MLX Optimisation Checklist"
Cohesion: 0.12
Nodes (12): MLX Optimisation Checklist, Chunked Steps with mx.async_eval, decay_v and v0_term Constants (1 ulp Off When Printed), 16-Op Chain vs Fused Kernel Microbenchmark (5.9x), FMA Contraction Probe (2^20 float32 Triples), Fused Elementwise Kernel (0.75 s to 0.29 s, 2.55x), MLX Issue #4503 and Fix PR #4511, print_float_constant (mlx/backend/common/compiled.h) (+4 more)

### Community 45 - "pathlib"
Cohesion: 0.11
Nodes (15): run(), check(), check_focus(), plan(), main(), run(), worker(), compute() (+7 more)

### Community 46 - "numpy"
Cohesion: 0.16
Nodes (15): report_module(), test_direction_and_threshold(), test_sign_and_holm(), analysis(), compare(), exact_sign(), holm(), main() (+7 more)

### Community 47 - "assemble"
Cohesion: 0.29
Nodes (3): assemble(), _induced_edges(), ResponseTooLarge

### Community 48 - "control_demo.py"
Cohesion: 0.13
Nodes (21): philshiu/Drosophila_brain_model Upstream Repository (MIT), Upstream example.ipynb and Its Five Result Files, Upstream model.py (Published Brian2 Model Code), Control Demo Figure (MN9, Real vs Shuffled Wiring), Binned Rate (Spikes per 20 ms Bin, in Hz), Input Arrival Check (Sugar GRNs 99.4 Hz), Real Wiring (MN9 67.3 Hz, 408 Neurons), 21 Right Sugar GRNs (100 Hz Poisson Drive) (+13 more)

### Community 50 - "exp02.py"
Cohesion: 0.08
Nodes (44): bernoulli(), _splitmix64(), targets(), test_archive_roundtrip_and_missing_first_spike(), test_disjoint_paired_protocol(), test_last_effective_stage_and_signed_restore(), test_neuron_table_and_confirmed_interventions(), test_readout_excludes_inputs_and_other_splits() (+36 more)

### Community 53 - "engine_fused.py"
Cohesion: 0.10
Nodes (15): mehrantsi/flyBrain Rust/Metal Engine (MIT), Local flyBrain Reference Build Without MuJoCo, male-cns-v1.0-superclass-non-null-known-nt Materialization, bench/results*.json Measured Numbers, FlyWire Benchmark Results (M4 Pro, 10,000 Ticks, Sugar Drive), Brian2 Code-Generation Target (cython 2.07 s vs numpy 8.38 s), ~7x Speedup over Brian2 (0.29 s vs 2.07 s per Biological Second), ~22 % Margin over flyBrain Rust/Metal (+7 more)

### Community 54 - "verify_exp02r.py"
Cohesion: 0.27
Nodes (8): timing(), correction(), counts_correct(), main(), read_events(), score(), signs(), verify_m()

### Community 55 - "감각 경로별 후속 실험과 원문"
Cohesion: 0.12
Nodes (17): 01 · 단맛과 물이 같은 경로를 쓸까, 02 · 더듬이의 두 입력이 왜 다른 반응을 만들까, 03 · 단맛과 촉각이 겹치면 무엇이 먼저 바뀔까, 04 · 접근하는 물체를 보면 멈출까 피할까, 05 · 구애음의 시간 간격에 선택적으로 반응할까, 06 · 허기와 냄새 강도는 어떻게 상호작용할까, 07 · 건조한 공기 정보가 어디까지 전달될까, 1. 한 연결이 과도하게 강화된 것일까 (+9 more)

### Community 56 - "EXP-03-plan.md"
Cohesion: 0.50
Nodes (3): A · 성능의 균형, B · 학습을 끈 감각 실험, EXP-03 실험 기준

### Community 57 - "balance.js"
Cohesion: 0.19
Nodes (23): addRow(), bar(), buttons(), cuts, drawTrace(), el(), groups, inference() (+15 more)

### Community 58 - "EXP-02R · 연결 복원과 판별 근거"
Cohesion: 0.25
Nodes (8): EXP-02R · 연결 복원과 판별 근거, 같은 뉴런에 들어오는 두 연결이 서로 반대 방향으로 작용했다, 검정 결과, 검증과 데이터, 로컬 재현, 복원한 연결과 실험 범위, 파일 안내, 판별 근거를 발화에서 따라가기

### Community 59 - "exp04.py"
Cohesion: 0.10
Nodes (10): arrays(), Body, Loop, digest(), export(), main(), replay(), run() (+2 more)

### Community 60 - "초파리 연결망에서 학습의 내부를 볼 수 있을까"
Cohesion: 0.22
Nodes (9): CB0434에서 비교할 수 있는 변화, 같은 발화 기록을 서로 다른 목적으로 읽기, 다음에 분리해서 해볼 실험, 로컬 재현, 어떤 질문까지 설명할 수 있나, 연구별 비교, 이 구조를 쓰는 이유, 초파리 연결망에서 학습의 내부를 볼 수 있을까 (+1 more)

### Community 61 - "test_bench_brian2.py"
Cohesion: 0.15
Nodes (4): clean_joblib(), test_an_installed_joblib_wins_over_the_stand_in(), test_the_provenance_line_names_the_target_that_will_run(), test_the_stand_in_supplies_the_three_names_upstream_imports()

### Community 62 - "EXP-02 · 무엇을 근거로 자극을 판별하는가"
Cohesion: 0.20
Nodes (10): 1. 한 뉴런이 무엇을 알려 주는가, 2. 처음 평가와 새 자극에서의 결과, 3. 조건과 학습을 어떻게 고정했는가, 4. 직접 확인하기, 5. 데이터와 검증, EXP-02 · 무엇을 근거로 자극을 판별하는가, 다음 검증, 무엇을 읽으면 잘 맞히는가 (+2 more)

### Community 63 - "pyarrow_parquet"
Cohesion: 0.12
Nodes (12): rows(), fetch(), main(), select_ids(), main(), atlas(), read(), main() (+4 more)

### Community 64 - "FlyWire 3D · 구현 계약"
Cohesion: 0.29
Nodes (7): FlyWire 3D · 구현 계약, 검증, 데이터, 데이터와 한계, 재생성, 화면 사용법과 검증 기록, 화면과 렌더러 사이의 계약

### Community 65 - "fetch_upstream.sh"
Cohesion: 0.33
Nodes (4): Upstream v630 Completeness CSV and Connectivity Parquet, data/pack/v630 FlyWire Pack (~114 MB), fetch(), fetch_upstream.sh script

### Community 66 - "EXP-01 · 학습 전 연결망의 당 자극 반응"
Cohesion: 0.40
Nodes (5): EXP-01 · 학습 전 연결망의 당 자극 반응, 기본 화면에서 보는 한 시행, 로컬 증거, 자극 빈도에 따른 원본 반응, 질문과 관찰

### Community 67 - "DEVELOPMENT.md"
Cohesion: 0.17
Nodes (7): EXP-02 웹 결과 형식, 전 뉴런 검색, 추가 검증, EXP-02R 웹 결과 형식, EXP-02R · 추가 확인 설계, 단일 시행, 초파리 연결망 웹 인터페이스

### Community 68 - "bench_brian2.py"
Cohesion: 0.24
Nodes (4): main(), peak_mb(), resolved_target(), stub_joblib()

### Community 69 - "drosophila-brain-mlx"
Cohesion: 0.21
Nodes (11): Accumulating Scatter Is .at[].add() (scatter_add), Apple MLX 0.32.2, Equal-Work Scatter Benchmark (1.1610 vs 1.1463 ms), .at[].add() on a Fixed Index Set, Making MLX Fast: Notes from One Real Workload, MLX Discussion #4512 Reply on Accumulating Scatter, Irregular Sparse Simulation Workload (127,400 Nodes, 14.7 M Edges), mlx-lif-engine (+3 more)

### Community 70 - "EXP-03 · 가중치 25개 조합과 단맛·쓴맛·물의 상호작용"
Cohesion: 0.22
Nodes (9): A. 두 가중치의 균형, B. 학습 전 감각 회로, EXP-03 · 가중치 25개 조합과 단맛·쓴맛·물의 상호작용, 맥미니에서 다시 확인하기, 먹이 이외의 감각을 함께 주면, 재현과 검증, 차단 후에도 남은 신호, 판별기가 바뀌면 (+1 more)

### Community 71 - "exp03_sense.py"
Cohesion: 0.27
Nodes (8): verify(), drive(), inputs(), model(), prepare(), edge(), row(), run()

### Community 72 - "parametrize"
Cohesion: 0.13
Nodes (14): test_applied_arguments(), test_bad_arguments_are_refused(), test_bad_silence_is_refused(), test_balance_serves_only_regular_files(), test_body_serves_only_a_regular_file(), test_experiment2_serves_only_a_regular_file(), test_learning_without_its_inputs_is_unavailable(), test_nothing_else_is_served() (+6 more)

### Community 73 - "test_exp03.py"
Cohesion: 0.23
Nodes (6): modules(), test_balance_splits_and_ties(), test_frozen_arms(), test_paired_nested_drive(), test_timing_separates_mn9_order_and_antenna(), test_transfer_equal_time_histogram()

### Community 74 - "EXP-04 · 초파리의 걸음이 다음 감각 입력을 바꾸는가"
Cohesion: 0.18
Nodes (9): EXP-04 · 초파리의 걸음이 다음 감각 입력을 바꾸는가, EXP-04 · 단일 개체의 운동과 감각 되먹임, Windows PC의 첫 작업, 감각과 운동을 연결한 방법, 같은 조건에서 신호 전달만 바꾸면, 근거와 해석 범위, 맥에서 재현하기, 성능과 검증 (+1 more)

### Community 75 - "apng"
Cohesion: 0.33
Nodes (5): Palette-Indexed Animated PNG (100 Frames, 80 ms Each, 251 Colours), apng(), _chunk(), _paeth_scanlines(), _chunks()

### Community 76 - "_check"
Cohesion: 0.31
Nodes (6): _check(), test_learning_from_the_recorded_experiment(), test_no_stimulus_run_keeps_the_22_anchors(), test_real_default_run(), test_shuffled_default_run(), test_silenced_run_blocks_outgoing_synapses_only_and_does_not_persist()

### Community 77 - "MaleCNS v1.0 Flat-Connectome Release (Janelia)"
Cohesion: 0.25
Nodes (12): CC BY 4.0 Licence (MaleCNS), FlyWire Non-Commercial Data Licence, FlyWire v630 Connectome, MaleCNS v1.0 Flat-Connectome Release (Janelia), Shiu et al. Whole-Brain Drosophila LIF Model (bioRxiv 2023), Activity Film: MaleCNS Spikes at Soma Positions (Animated PNG), Two Connectome Packs: FlyWire v630 vs MaleCNS v1.0, data/pack/male_cns_v1 MaleCNS Pack (+4 more)

### Community 78 - "test_stimulus_survey.py"
Cohesion: 0.22
Nodes (5): _stimulus(), test_course_counts_spikes_per_region_and_window_over_trials(), test_course_refuses_windows_that_do_not_tile_the_run_and_spikes_outside_it(), test_drive_targets_keep_run_exps_order_so_the_inputs_are_those_of_its_trials(), test_switch_off_ends_the_input_after_a_tick_and_keeps_the_rest()

### Community 79 - "exp01"
Cohesion: 0.25
Nodes (5): exp01(), _primal(), _spikes(), test_learning_never_reads_the_held_out_seeds(), test_learning_refits_on_growing_training_sets()

### Community 80 - "verify_exp03.py"
Cohesion: 0.47
Nodes (6): check_grid(), check_sense(), close(), read(), signs(), verify()

### Community 81 - "probe_readout.py"
Cohesion: 0.38
Nodes (3): counts(), fit(), main()

### Community 82 - "RUST-REVIEW.md"
Cohesion: 0.50
Nodes (3): Rust 도입 검토 · 2026-12-18, 검토 과정, 재현 방법

### Community 83 - "초파리 신경망의 연산적 탐색"
Cohesion: 0.67
Nodes (3): 데이터 원칙, 역할과 병렬 작업, 초파리 신경망의 연산적 탐색

### Community 85 - "test_default_params_are_upstreams_in_si_units"
Cohesion: 0.40
Nodes (3): test_default_params_are_upstreams_in_si_units(), test_rates_equal_upstreams_get_rate(), _upstream()

## Knowledge Gaps
- **35 isolated node(s):** `active`, `c`, `conductance`, `diff`, `dst` (+30 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 573 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EXP-01 · 학습 전 연결망의 당 자극 반응` connect `EXP-01 · 학습 전 연결망의 당 자극 반응` to `DEVELOPMENT.md`, `argparse`?**
  _High betweenness centrality (0.074) - this node is a cross-community bridge._
- **What connects `active`, `c`, `conductance` to the rest of the system?**
  _35 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `experiment.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07315233785822021 - nodes in this community are weakly interconnected._
- **Why does `재현 조건과 해석 범위` connect `argparse` to `experiment.py`, `EXP-01 · 학습 전 연결망의 당 자극 반응`?**
  _High betweenness centrality (0.074) - this node is a cross-community bridge._
- **Should `test_engines.py` be split into smaller, more focused modules?**
  _Cohesion score 0.053410893707033315 - nodes in this community are weakly interconnected._
- **Why does `run_exp()` connect `experiment.py` to `mlx_core`, `argparse`, `validate_notebook.py`, `numpy`, `control_demo.py`, `verify_exp03.py`, `Recorder`, `pyarrow`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Should `compile_pack.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06841046277665996 - nodes in this community are weakly interconnected._
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run offsets and stopping rules are independent of simulator startup."""

import argparse
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from robolab.core.logging import results as result_log
from robolab.core.utils.adaptive_sampling import count_task_episodes
from robolab.eval.run_utils import episode_ids_for_run, is_evaluation_complete, is_run_complete
from robolab.eval.runner import add_common_eval_args, run_evaluation


def results(ids, *, task='Task', success=False):
    return [{'env_name': task, 'episode': i, 'success': success} for i in ids]


def test_offset_maps_to_episode_ids():
    assert episode_ids_for_run(0, 2) == [0, 1]
    assert episode_ids_for_run(3, 2) == [6, 7]


def test_complete_run_requires_all_ids_for_the_same_task():
    saved = results([6]) + results([7], task='OtherTask')
    assert not is_run_complete(saved, 'Task', 3, 2)
    assert is_run_complete(saved + results([7]), 'Task', 3, 2)


def test_fixed_budget_checks_only_requested_range():
    options = dict(num_envs=2, num_runs=2, run_index_offset=3)
    assert not is_evaluation_complete(results([0, 1, 6, 7, 8, 10]), 'Task', **options)
    assert is_evaluation_complete(results([6, 7, 8, 9]), 'Task', **options)


def test_duplicate_rows_do_not_fill_missing_fixed_budget_episodes():
    assert not is_run_complete(results([0, 0]), 'Task', 0, 2)


def test_adaptive_resume_does_not_stop_after_default_first_run():
    assert not is_evaluation_complete(results([0]), 'Task', num_envs=1, num_runs=1, adaptive_max=100)


def test_adaptive_stops_at_maximum_and_ignores_other_tasks():
    options = dict(num_envs=1, num_runs=1, adaptive_max=3)
    saved = results([0, 1]) + results(range(10), task='OtherTask')
    assert not is_evaluation_complete(saved, 'Task', **options)
    assert is_evaluation_complete(saved + results([2]), 'Task', **options)


def test_adaptive_can_stop_at_precision_before_maximum():
    assert is_evaluation_complete(results(range(10), success=True), 'Task',
        num_envs=1, num_runs=1, adaptive_max=100, ci_pp_width=0.5)
    assert not is_evaluation_complete(results(range(10), success=True), 'Task',
        num_envs=1, num_runs=1, adaptive_max=100, ci_pp_width=0.01)


def test_adaptive_resume_finishes_partial_batch_before_checking_precision():
    assert not is_evaluation_complete(results(range(10), success=True), 'Task',
        num_envs=4, num_runs=1, adaptive_max=100, ci_pp_width=0.5)


def test_adaptive_rejects_nonzero_offset():
    with pytest.raises(ValueError, match='not supported with adaptive'):
        is_evaluation_complete([], 'Task', num_envs=1, num_runs=1, run_index_offset=1, adaptive_max=100)


@pytest.fixture
def runner_harness(monkeypatch, tmp_path):
    import robolab.constants as constants

    state = SimpleNamespace(saved=[], executed=[], headless=[])
    state.path = tmp_path / 'output' / 'test' / 'episode_results.jsonl'
    state.env = SimpleNamespace(close=Mock(), reset_eval_state=Mock(), recorder_manager=None,
                                sim=SimpleNamespace(has_gui=Mock(return_value=False)))
    state.client = SimpleNamespace(close=Mock())
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01), decimation=10, instruction='test',
                          _task_name='Task', _task_attributes=[])
    state.create_env = Mock(return_value=(state.env, cfg))

    def execute(**kwargs):
        state.executed.append(kwargs['episode'])
        state.headless.append(kwargs['headless'])
        assert len(state.executed) < 10, 'Runner failed to stop at its budget'
        size = state.env.num_envs
        return [dict(env_id=i, step=1, success=i < size - 1) for i in range(size)], [], {}

    def summarize(rows, **kwargs):
        state.saved = rows

    modules = {
        'robolab.core.environments.factory': {'get_envs': lambda **kwargs: ['Task']},
        'robolab.core.environments.runtime': {'create_env': state.create_env},
        'robolab.core.utils.print_utils': {'print_experiment_summary': lambda **kwargs: None},
        'robolab.eval.episode': {'run_episode': execute},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(constants, 'PACKAGE_DIR', str(tmp_path))
    monkeypatch.setattr(constants, 'set_output_dir', lambda folder: None)
    monkeypatch.setattr(constants, 'ENABLE_SUBTASK_PROGRESS_CHECKING', False)
    monkeypatch.setattr(result_log, 'summarize_experiment_results', summarize)
    monkeypatch.setattr('robolab.eval.summarize.load_demo_data', lambda *args: None)

    def run(*cli, legacy_headless=True):
        parser = argparse.ArgumentParser()
        add_common_eval_args(parser)
        args = parser.parse_args(['--task', 'Task', '--output-folder-name', 'test', *cli])
        args.device = 'cpu'
        state.env.num_envs = args.num_envs
        if state.saved and not state.path.exists():
            state.path.parent.mkdir(parents=True)
            result_log.save_episode_results_jsonl(state.path, state.saved)
        if legacy_headless:
            args.headless = True
        original_args = vars(args).copy()
        def make_client(received_args):
            assert received_args is args
            return state.client
        run_evaluation(args, policy='test', client_factory=make_client)
        assert vars(args) == original_args

    state.run = run
    return state


@pytest.mark.parametrize('has_gui', [False, True])
@pytest.mark.parametrize('gui_is_property', [False, True])
def test_runner_uses_actual_gui_state_without_legacy_headless_argument(runner_harness, has_gui, gui_is_property):
    h = runner_harness
    h.env.sim.has_gui = has_gui if gui_is_property else Mock(return_value=has_gui)
    h.run(legacy_headless=False)
    assert h.headless == [not has_gui]


def test_runner_resumes_adaptive_after_saved_first_batch(runner_harness):
    h = runner_harness
    h.saved = results([0])
    h.run('--num-episodes-adaptive', '3')
    assert h.executed == [1, 2]
    assert [row['episode'] for row in h.saved] == [0, 1, 2]
    h.env.close.assert_called_once()
    h.client.close.assert_called_once()


def test_runner_resumes_fixed_range_with_offset(runner_harness):
    h = runner_harness
    h.saved = results([4, 5])
    h.run('--num-envs', '2', '--num-runs', '2', '--run-index-offset', '2')
    assert h.executed == [3]
    assert [row['episode'] for row in h.saved] == [4, 5, 6, 7]


def test_runner_recovers_partial_batch_within_requested_range(runner_harness):
    h = runner_harness
    h.saved = results([4, 6, 7]) + results([4], task='OtherTask')
    cli = ('--num-envs', '2', '--num-runs', '2', '--run-index-offset', '2')
    h.run(*cli)
    assert h.executed == [2]
    assert sorted((r['episode'], r['success']) for r in h.saved if r['env_name'] == 'Task') == [
        (4, True), (5, False), (6, False), (7, False),
    ]
    assert count_task_episodes(h.saved, 'OtherTask') == (0, 1)
    assert result_log.load_jsonl(h.path) == h.saved
    h.run(*cli)
    assert h.executed == [2]


def test_adaptive_resume_counts_each_episode_once(runner_harness):
    h = runner_harness
    h.saved = results(range(9), success=True)
    h.run('--num-envs', '10', '--num-episodes-adaptive', '200')
    assert count_task_episodes(h.saved, 'Task') == (72, 80)
    assert [row['episode'] for row in result_log.load_jsonl(h.path)] == list(range(80))


def test_adaptive_resume_uses_latest_result_from_previous_restarts(runner_harness):
    h = runner_harness
    h.saved = results([0], success=True) + results([0, 1])
    h.run('--num-envs', '2', '--num-episodes-adaptive', '4')
    assert h.executed == [1]
    assert count_task_episodes(h.saved, 'Task') == (1, 4)
    assert result_log.load_jsonl(h.path) == h.saved


def test_rerun_keeps_results_written_by_another_worker(tmp_path):
    path = tmp_path / 'episode_results.jsonl'
    partial = results([0])
    result_log.save_episode_results_jsonl(path, partial)
    result_log.update_experiment_results(results([2, 3]), path, partial.copy())
    updated = result_log.update_experiment_results(results([0, 1], success=True), path, partial)
    assert result_log.load_jsonl(path) == updated
    assert sorted(updated, key=lambda row: row['episode']) == results([0, 1], success=True) + results([2, 3])


def test_interrupted_replacement_leaves_original_results_intact(tmp_path, monkeypatch):
    path = tmp_path / 'episode_results.jsonl'
    partial = results([0])
    result_log.save_episode_results_jsonl(path, partial)
    monkeypatch.setattr(result_log, 'save_episode_results_jsonl', Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        result_log.update_experiment_results(results([0, 1], success=True), path, partial)
    assert result_log.load_jsonl(path) == results([0])


def test_interrupted_first_write_does_not_swallow_next_episode(tmp_path):
    path = tmp_path / 'episode_results.jsonl'
    path.write_text('{"env_name":"Task","ep')
    _, saved = result_log.init_experiment(tmp_path)
    result_log.update_experiment_results(results([0])[0], path, saved)
    assert result_log.load_jsonl(path) == results([0])


@pytest.mark.parametrize('adaptive', [False, True])
def test_completed_task_skips_simulator_creation(runner_harness, adaptive):
    h = runner_harness
    h.saved = results([0, 1, 2])
    h.run(*(['--num-episodes-adaptive', '3'] if adaptive else ['--num-runs', '3']))
    h.create_env.assert_not_called()
    assert h.executed == []


def test_adaptive_precision_can_skip_simulator_creation(runner_harness):
    h = runner_harness
    h.saved = results(range(10), success=True)
    h.run('--num-episodes-adaptive', '100', '--ci-pp-width', '0.5')
    h.create_env.assert_not_called()


@pytest.mark.parametrize('cli, expected', [
    ((), None),
    (('--enable-gt-state',), True),
])
def test_runner_marks_results_from_gt_state_runs(runner_harness, cli, expected):
    h = runner_harness
    h.run('--num-runs', '2', *cli)
    assert [row.get('gt_state_enabled') for row in h.saved] == [expected, expected]

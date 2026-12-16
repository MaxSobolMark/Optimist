import pytest

from apps.planner_harness.rig_client import pacing


def _pacer(rtts_s=()) -> pacing.Pacer:
    pacer = pacing.Pacer(pacing.AsyncExecution(execution_horizon=30, sync_above_ms=900.0))
    for rtt_s in rtts_s:
        pacer.record(rtt_s)
    return pacer


def test_a_server_without_async_execution_metadata_runs_stop_and_go():
    assert pacing.AsyncExecution.from_metadata({"policy_backend": "dream"}) is None
    execution = pacing.AsyncExecution.from_metadata(
        {"async_execution": {"execution_horizon": 30, "sync_above_ms": 900}}
    )
    assert execution == pacing.AsyncExecution(30, 900.0)
    with pytest.raises(ValueError, match="positive"):
        pacing.AsyncExecution.from_metadata({"async_execution": {"execution_horizon": 0, "sync_above_ms": 900}})


def test_the_mode_follows_the_median_round_trip_so_one_slow_reply_does_not_flip_it():
    assert _pacer().mode == pacing.ASYNC
    assert _pacer([0.4, 0.4, 2.0]).mode == pacing.ASYNC
    assert _pacer([0.4, 2.0, 2.0]).mode == pacing.SYNC


def test_async_asks_so_the_reply_lands_as_the_horizon_runs_out():
    pacer = _pacer([0.4, 0.6])  # the shortest, 0.4 s, is 8 rows at 20 Hz
    assert not pacer.refill_due(executed_rows=21, remaining_rows=27, rate_hz=20.0)
    assert pacer.refill_due(executed_rows=22, remaining_rows=26, rate_hz=20.0)
    # Whatever the horizon says, the rows left must outlast the round trip and its margin.
    assert pacer.refill_due(executed_rows=0, remaining_rows=12, rate_hz=20.0)


def test_sync_runs_the_whole_chunk_before_asking():
    pacer = _pacer([2.0, 2.0, 2.0])
    assert not pacer.refill_due(executed_rows=47, remaining_rows=1, rate_hz=20.0)
    assert pacer.refill_due(executed_rows=48, remaining_rows=0, rate_hz=20.0)


def test_a_chunk_takes_over_past_the_rows_run_since_its_observation_never_past_wall_time():
    assert pacing.rows_to_skip(observed_s=10.0, now_s=10.4, moving_s=0.4, rate_hz=20.0) == 8
    # After a hold, the chunk resumes where the arms stopped.
    assert pacing.rows_to_skip(observed_s=10.0, now_s=10.4, moving_s=0.1, rate_hz=20.0) == 2
    assert pacing.rows_to_skip(observed_s=10.0, now_s=12.0, moving_s=0.0, rate_hz=20.0) == 0

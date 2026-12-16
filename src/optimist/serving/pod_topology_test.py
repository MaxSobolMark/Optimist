import types

import jax
import pytest

from optimist.serving import pod_topology as _pod_topology

_V4_64_HOSTS = (2, 2, 2)


def _boxes_by_workers(boxes):
    return {box.worker_ids: box for box in boxes}


def test_a_v4_64_has_twelve_two_host_and_six_four_host_boxes():
    boxes = _pod_topology.enumerate_worker_boxes(_V4_64_HOSTS)

    assert sorted(len(box.worker_ids) for box in boxes) == [2] * 12 + [4] * 6
    assert len({box.worker_ids for box in boxes}) == 18


def test_neighbouring_workers_form_boxes_with_their_process_bounds():
    boxes = _boxes_by_workers(_pod_topology.enumerate_worker_boxes(_V4_64_HOSTS))

    assert boxes[(4, 5)].process_bounds == (2, 1, 1)
    assert boxes[(4, 6)].process_bounds == (1, 2, 1)
    assert boxes[(0, 4)].process_bounds == (1, 1, 2)
    assert boxes[(4, 5, 6, 7)].process_bounds == (2, 2, 1)
    assert boxes[(0, 1, 4, 5)].process_bounds == (2, 1, 2)
    assert boxes[(0, 2, 4, 6)].process_bounds == (1, 2, 2)
    assert boxes[(4, 5, 6, 7)].origin == (0, 0, 1)


def test_hosts_that_are_not_contiguous_form_no_box_and_a_four_long_column_is_impossible():
    worker_sets = {box.worker_ids for box in _pod_topology.enumerate_worker_boxes(_V4_64_HOSTS)}

    assert (0, 3) not in worker_sets
    assert (4, 7) not in worker_sets
    assert (0, 1, 2, 4) not in worker_sets
    assert all(box.process_bounds != (1, 1, 4) for box in _pod_topology.enumerate_worker_boxes(_V4_64_HOSTS))
    assert _pod_topology.enumerate_worker_boxes((1, 1, 2), sizes=(4,)) == []


def test_a_box_lists_its_workers_in_task_id_order():
    boxes = _boxes_by_workers(_pod_topology.enumerate_worker_boxes(_V4_64_HOSTS))

    assert boxes[(1, 3, 5, 7)].worker_ids == (1, 3, 5, 7)
    assert boxes[(1, 3, 5, 7)].process_bounds == (1, 2, 2)
    custom = dict(_pod_topology.worker_coordinates_x_fastest((2, 1, 1)))
    swapped = {0: custom[1], 1: custom[0]}
    (box,) = _pod_topology.enumerate_worker_boxes((2, 1, 1), coordinates=swapped)
    assert box.worker_ids == (1, 0)


def test_the_listing_puts_boxes_with_this_worker_first_and_names_the_environment():
    boxes = _pod_topology.enumerate_worker_boxes(_V4_64_HOSTS)

    lines = _pod_topology.format_worker_boxes(boxes, this_worker=4, chips_per_process_bounds=(2, 2, 1))

    assert len(lines) == 18
    assert all("w4" in line for line in lines[:6])
    assert not any("w4" in line for line in lines[6:])
    assert (
        "box {w4,w5}: TPU_PROCESS_BOUNDS=2,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 CLOUD_TPU_TASK_ID: w4->0 w5->1"
        in lines
    )
    assert any(line.startswith("box {w4,w5,w6,w7}: TPU_PROCESS_BOUNDS=2,2,1") for line in lines)


def test_a_partial_worker_coordinate_map_is_a_clear_error():
    with pytest.raises(ValueError, match="every host of the"):
        _pod_topology.enumerate_worker_boxes((2, 1, 1), coordinates={0: (0, 0, 0)})


@pytest.mark.parametrize(
    "environment",
    [{}, {"TPU_PROCESS_BOUNDS": "2,2,1"}, {"TPU_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_ADDRESSES": "a:1,b:1"}],
)
def test_verifying_a_host_coordinate_refuses_to_initialize_jax_unless_confined_to_the_host(monkeypatch, environment):
    for name in ("TPU_PROCESS_BOUNDS", "TPU_PROCESS_ADDRESSES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(jax, "devices", lambda: pytest.fail("JAX must not be initialized when it could hang"))

    with pytest.raises(ValueError, match="TPU_PROCESS_BOUNDS=1,1,1"):
        _pod_topology.verify_host_coordinate({0: (0, 0, 0)}, 0, (2, 2, 1))


def test_a_confined_host_is_verified_against_its_first_chips_block(monkeypatch):
    monkeypatch.setenv("TPU_PROCESS_BOUNDS", "1,1,1")
    monkeypatch.delenv("TPU_PROCESS_ADDRESSES", raising=False)
    coordinates = _pod_topology.worker_coordinates_x_fastest((2, 2, 2))

    monkeypatch.setattr(jax, "devices", lambda: [types.SimpleNamespace(coords=(2, 0, 1))])
    assert _pod_topology.verify_host_coordinate(coordinates, 5, (2, 2, 1)) == "verified: w5 is host (1, 0, 1)."
    with pytest.raises(ValueError, match="--worker-coordinates"):
        _pod_topology.verify_host_coordinate(coordinates, 4, (2, 2, 1))


def test_tpu_metadata_and_coordinate_text_parse():
    assert _pod_topology.parse_tpu_env("A: 'b'\nC: \"d\"\nnot a pair\n") == {"A": "b", "C": "d"}
    assert _pod_topology.parse_bounds("2,2,2") == (2, 2, 2)
    assert _pod_topology.parse_worker_coordinates("0=0,0,0;1=1,0,0") == {0: (0, 0, 0), 1: (1, 0, 0)}
    for bad in ("2,2", "2,x,2", "0,1,1"):
        with pytest.raises(ValueError, match="Expected three integers"):
            _pod_topology.parse_bounds(bad)


def test_a_worker_listed_twice_in_the_coordinates_is_refused_rather_than_overwritten():
    with pytest.raises(ValueError, match=r"Worker 1 is listed more than once.*give each worker one entry"):
        _pod_topology.parse_worker_coordinates("0=0,0,0;1=1,0,0;1=0,1,0")

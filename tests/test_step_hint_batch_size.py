"""Tests for the batch sizes associated with workload step hints."""

import pytest

from algoperf.workloads import workloads

EXPECTED_BATCH_SIZES = {
  'cifar': 1024,
  'criteo1tb': 262_144,
  'fastmri': 32,
  'finewebedu_lm': 64,
  'imagenet_resnet': 1024,
  'imagenet_vit': 1024,
  'librispeech_conformer': 256,
  'librispeech_deepspeech': 256,
  'mnist': 64,
  'ogbg': 512,
  'wmt': 128,
}


@pytest.mark.parametrize('framework', ['jax', 'pytorch'])
@pytest.mark.parametrize('name', sorted(workloads.WORKLOADS))
def test_step_hint_batch_size(name, framework):
  info = workloads.WORKLOADS[name]
  path = (
    f'{workloads.BASE_WORKLOADS_DIR}{info["workload_path"]}_'
    f'{framework}/workload.py'
  )
  cls = workloads.import_workload(
    path, info['workload_class_name'], return_class=True
  )
  # Avoid initializing models or datasets, while still checking the resolved
  # property on every registered framework-specific and held-out class.
  workload = object.__new__(cls)
  base_name = workloads.get_base_workload_name(name)
  assert workload.step_hint_batch_size == EXPECTED_BATCH_SIZES[base_name]
  assert isinstance(workload.step_hint_batch_size, int)
  assert workload.step_hint_batch_size > 0

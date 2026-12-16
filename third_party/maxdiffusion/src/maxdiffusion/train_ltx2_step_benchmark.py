# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Measures LTX-2 transformer training step time on synthetic data.

Builds the transformer from a diffusers transformer config with random weights, shards it with the run
config's mesh and logical axis rules, and times full training steps (forward, backward and an AdamW
update) on synthetic video latents and text context. The model is video-only and only the video
flow-matching loss is computed. The text context stands in for the connectors' output, so the transformer
config must have `use_prompt_embeddings=False` (as LTX-2.5's does); token counts assume `patch_size == 1`.

Usage:
  python train_ltx2_step_benchmark.py --transformer_config transformer/config.json \
      --latent_frames 5 3 --latent_height 6 --latent_width 24 --global_batch_size 512 \
      CONFIG.yml key=value ...
Arguments other than the flags defined in `parse_args` are passed to pyconfig (the config file and overrides).
"""

import argparse
import functools
import json
import statistics
import sys
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from flax.linen import partitioning as nn_partitioning
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from maxdiffusion import max_logging
from maxdiffusion import max_utils
from maxdiffusion import pyconfig
from maxdiffusion.models.ltx2.transformer_ltx2 import LTX2VideoTransformer3DModel
from maxdiffusion.models.ltx2.transformer_ltx2 import first_latent_frame_keyframes_mask
from maxdiffusion.pipelines.ltx2.ltx2_pipeline import build_ltx2_transformer_kwargs


def parse_args(argv):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--transformer_config", required=True, help="Path to a diffusers LTX-2 transformer config.json.")
  parser.add_argument("--latent_frames", type=int, nargs="+", required=True, help="Latent frame counts to benchmark.")
  parser.add_argument("--latent_height", type=int, required=True)
  parser.add_argument("--latent_width", type=int, required=True)
  parser.add_argument("--text_length", type=int, default=1024, help="Text context length after the connectors.")
  parser.add_argument("--global_batch_size", type=int, required=True)
  parser.add_argument("--warmup_steps", type=int, default=3, help="Untimed steps, including the compiling one.")
  parser.add_argument("--timed_steps", type=int, default=10)
  parser.add_argument("--learning_rate", type=float, default=1e-5)
  parser.add_argument("--fps", type=float, default=24.0)
  parser.add_argument(
      "--peak_tflops_per_chip", type=float, default=None, help="If set, also report model FLOPs utilization."
  )
  return parser.parse_known_args(argv[1:])


def build_model(config, mesh: Mesh, transformer_config_path: str):
  """Builds the video-only transformer with sharded random parameters.

  Returns:
    `(graphdef, params, param_sharding, rest_of_state, abstract_model)`, where `abstract_model` is the
    shape-only model.
  """
  with open(transformer_config_path) as f:
    diffusers_transformer_config = json.load(f)
  diffusers_transformer_config["video_only"] = True
  model_kwargs = build_ltx2_transformer_kwargs(config, mesh, diffusers_transformer_config)

  def create_model():
    return LTX2VideoTransformer3DModel(**model_kwargs, rngs=nnx.Rngs(0))

  abstract_model = nnx.eval_shape(create_model)
  graphdef, abstract_params, _ = nnx.split(abstract_model, nnx.Param, ...)
  param_sharding = nn.logical_to_mesh_sharding(nnx.get_partition_spec(abstract_params), mesh, config.logical_axis_rules)

  @functools.partial(jax.jit, out_shardings=(param_sharding, None))
  def init_state():
    _, params, rest_of_state = nnx.split(create_model(), nnx.Param, ...)
    return params, rest_of_state

  params, rest_of_state = init_state()
  return graphdef, params, param_sharding, rest_of_state, abstract_model


def make_train_step(graphdef, rest_of_state, optimizer, num_frames: int, latent_height: int, latent_width: int, fps: float):
  """Returns a flow-matching training step `(params, opt_state, latents, text, text_mask, rng)` ->
  `(params, opt_state, loss)`."""

  def train_step(params, opt_state, latents, text, text_mask, rng):
    batch_size, num_tokens, _ = latents.shape
    noise_rng, sigma_rng = jax.random.split(rng)
    sigma = jax.random.uniform(sigma_rng, (batch_size,), dtype=jnp.float32)
    noise = jax.random.normal(noise_rng, latents.shape, dtype=latents.dtype)
    sigma_per_token = sigma[:, None, None].astype(latents.dtype)
    noisy_latents = (1 - sigma_per_token) * latents + sigma_per_token * noise
    velocity_target = (noise - latents).astype(jnp.float32)
    # The model takes both its timestep and its prompt-modulation sigma on the 0-1000 timestep scale.
    timestep = sigma * 1000.0

    def loss_fn(trainable_params):
      model = nnx.merge(graphdef, trainable_params, rest_of_state)
      keyframes_mask = None
      if model.use_keyframes_abs_pos_embedding:
        keyframes_mask = first_latent_frame_keyframes_mask(
            batch_size, num_tokens, latent_height, latent_width, model.patch_size, model.patch_size_t
        )
      velocity, _ = model(
          hidden_states=noisy_latents,
          audio_hidden_states=None,
          encoder_hidden_states=text,
          audio_encoder_hidden_states=None,
          timestep=timestep,
          sigma=timestep,
          encoder_attention_mask=text_mask,
          num_frames=num_frames,
          height=latent_height,
          width=latent_width,
          fps=fps,
          video_keyframes_mask=keyframes_mask,
          return_dict=False,
      )
      return jnp.mean((velocity.astype(jnp.float32) - velocity_target) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss

  return train_step


def benchmark_shape(
    args,
    config,
    mesh,
    graphdef,
    params,
    param_sharding,
    rest_of_state,
    abstract_model,
    optimizer,
    opt_state,
    num_frames: int,
):
  """Times training steps at `num_frames` latent frames; returns the updated parameters and optimizer state."""
  batch_sharding = NamedSharding(mesh, P(tuple(config.data_sharding)))
  num_tokens = num_frames * args.latent_height * args.latent_width

  @functools.partial(jax.jit, out_shardings=(batch_sharding, batch_sharding, batch_sharding))
  def synthetic_batch():
    latent_key, text_key = jax.random.split(jax.random.key(1))
    latents = jax.random.normal(
        latent_key, (args.global_batch_size, num_tokens, abstract_model.in_channels), dtype=config.activations_dtype
    )
    text = jax.random.normal(
        text_key,
        (args.global_batch_size, args.text_length, abstract_model.cross_attention_dim),
        dtype=config.activations_dtype,
    )
    text_mask = jnp.ones((args.global_batch_size, args.text_length), dtype=jnp.bool_)
    return latents, text, text_mask

  latents, text, text_mask = synthetic_batch()
  train_step = make_train_step(
      graphdef, rest_of_state, optimizer, num_frames, args.latent_height, args.latent_width, args.fps
  )
  jitted_step = jax.jit(train_step, out_shardings=(param_sharding, None, None), donate_argnums=(0, 1))

  step_times = []
  for step in range(args.warmup_steps + args.timed_steps):
    start = time.perf_counter()
    params, opt_state, loss = jitted_step(params, opt_state, latents, text, text_mask, jax.random.key(step))
    # Reading the loss waits for the step to finish, so the elapsed time covers device execution.
    loss_value = float(loss)
    elapsed = time.perf_counter() - start
    max_logging.log(f"frames={num_frames} step {step}: {elapsed:.3f}s loss={loss_value:.4f}")
    if step >= args.warmup_steps:
      step_times.append(elapsed)

  num_params = sum(x.size for x in jax.tree.leaves(params))
  median_step = statistics.median(step_times)
  # Approximate model FLOPs as 6 per parameter per video token (forward + backward). Attention score and value
  # products are omitted, and parameters that act on text tokens or once per sample are counted per video token.
  matmul_tflops_per_chip = 6 * num_params * args.global_batch_size * num_tokens / median_step / jax.device_count() / 1e12
  summary = (
      f"LTX2 STEP BENCHMARK params={num_params / 1e9:.2f}B latent_frames={num_frames} "
      f"tokens_per_sample={num_tokens} text_length={args.text_length} global_batch={args.global_batch_size} "
      f"devices={jax.device_count()} median_step_s={median_step:.3f} min_step_s={min(step_times):.3f} "
      f"samples_per_s={args.global_batch_size / median_step:.1f} matmul_tflops_per_chip={matmul_tflops_per_chip:.1f}"
  )
  if args.peak_tflops_per_chip:
    summary += f" mfu={matmul_tflops_per_chip / args.peak_tflops_per_chip:.3f}"
  max_logging.log(summary)
  return params, opt_state


def main(argv):
  args, pyconfig_argv = parse_args(argv)
  pyconfig.initialize([None, *pyconfig_argv])
  config = pyconfig.config
  mesh = Mesh(max_utils.create_device_mesh(config), config.mesh_axes)
  optimizer = optax.adamw(args.learning_rate, weight_decay=0.0, mu_dtype=jnp.bfloat16)
  with mesh, nn_partitioning.axis_rules(config.logical_axis_rules):
    graphdef, params, param_sharding, rest_of_state, abstract_model = build_model(config, mesh, args.transformer_config)
    largest_param = max(jax.tree.leaves(params), key=lambda x: x.size)
    max_logging.log(
        f"Initialized {sum(x.size for x in jax.tree.leaves(params)) / 1e9:.2f}B parameters; largest "
        f"{largest_param.shape} is sharded as {largest_param.sharding.spec}"
    )
    # Adam's moments are zeros with no data dependence on the parameters, so their sharding has to be given
    # explicitly or XLA replicates them on every chip.
    opt_state_sharding = optax.tree_map_params(
        optimizer,
        lambda _, sharding: sharding,
        jax.eval_shape(optimizer.init, params),
        param_sharding,
        transform_non_params=lambda _: NamedSharding(mesh, P()),
    )
    opt_state = jax.jit(optimizer.init, out_shardings=opt_state_sharding)(params)
    max_logging.log("Initialized optimizer state")
    for num_frames in args.latent_frames:
      params, opt_state = benchmark_shape(
          args,
          config,
          mesh,
          graphdef,
          params,
          param_sharding,
          rest_of_state,
          abstract_model,
          optimizer,
          opt_state,
          num_frames,
      )


if __name__ == "__main__":
  main(sys.argv)

"""
Authoritative Mixture-of-Transformers (MoT) architecture config for joint video + action backbones.

The frozen specs define each expert's token inputs, main-backbone attention
sources, outputs, and modulation; the engine assigns every expert token's rotary
position (`joint/engine.py`). `JointOutput` carries one `action_velocity`, so
validation allows at most one AdaLN flow expert, and at most one readout and one
velocity head per expert. Clean value experts may be several: each one's readout
is returned under its name.
"""

import dataclasses
import math
from typing import Literal, NamedTuple


# ─── expert specs ────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class MoTSourceSpec:
  """One main-backbone K/V source available to an expert.

  With `gradient="stop_gradient"` the expert reads the source features but the
  expert objective cannot shape them. The gradient is cut only where the expert
  consumes the source; other consumers remain live.

  Attributes:
    stream: Main-backbone token group supplying K/V: `"obs"` for observation
      tokens, `"action"` for candidate-action tokens (requires
      `candidate_action_token_layout="actions"`), or `"video"` for video
      tokens (present only when the forward carries `video_latents`). Video
      K/V is candidate-independent only when the forward's
      `video_action_eligibility_mask` is `None`; with the mask set, video
      tokens past the first main-backbone block carry a residual over every
      candidate's actions, so a `"video"` source would leak cross-candidate
      action content into the candidate-shared K/V. A `"video"` source needs
      main-backbone video K/V: a forward with `video_latents`, or a cache built
      with video latents (`precompute_main_backbone_kv(video_latents=...)` or
      `extend_observation_cache_with_video`). It fails on a flow-expert-only
      forward.
    gradient: `"live"` lets the expert objective shape the source features;
      `"stop_gradient"` cuts the gradient at the expert's consumption point.
  """

  stream: Literal["obs", "action", "video"] = "obs"
  gradient: Literal["live", "stop_gradient"] = "live"

  def __post_init__(self) -> None:
    if self.stream not in ("obs", "action", "video"):
      raise ValueError(f"unknown attention source: {self.stream!r} (supports: 'obs', 'action', 'video')")
    if self.gradient not in ("live", "stop_gradient"):
      raise ValueError(f"unknown source gradient mode: {self.gradient!r} (expected 'live' or 'stop_gradient')")


@dataclasses.dataclass(frozen=True)
class MoTCleanActionTokenInputSpec:
  """Clean continuous actions embedded as expert tokens.

  Actions remain continuous rather than being tokenized. The private embedder's
  final layer is zero-initialized, so its action tokens start at zero.

  For example, a clean value expert uses this input to score candidate actions
  with its own action embedder rather than the main backbone's action tokens.

  Attributes:
    name: Identifier recorded in the architecture config. Runtime routing is
      determined by this spec's type.
    embedder_hidden_dim_mult: Width multiplier for the embedder MLP's hidden
      layer, relative to the expert `hidden_dim`.
  """

  name: str = "actions"
  embedder_hidden_dim_mult: int = 4

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("token input name must be non-empty")
    if self.embedder_hidden_dim_mult <= 0:
      raise ValueError(f"embedder_hidden_dim_mult must be positive, got {self.embedder_hidden_dim_mult}")


@dataclasses.dataclass(frozen=True)
class MoTNoisedActionTokenInputSpec:
  """Noised continuous actions embedded as tokens for a flow expert.

  The representation matches `MoTCleanActionTokenInputSpec`, with one embedded
  token per action-horizon step. Its distinct type lets validation require a
  noised input for a flow expert. `MoTFlowExpert` does not zero-initialize the
  embedder's final layer, and reads velocity from these token positions.

  Attributes:
    name: Identifier recorded in the architecture config. Runtime routing is
      determined by this spec's type.
    embedder_hidden_dim_mult: Width multiplier for the embedder MLP's hidden
      layer, relative to the expert `hidden_dim`.
  """

  name: str = "noised_actions"
  embedder_hidden_dim_mult: int = 4

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("token input name must be non-empty")
    if self.embedder_hidden_dim_mult <= 0:
      raise ValueError(f"embedder_hidden_dim_mult must be positive, got {self.embedder_hidden_dim_mult}")


@dataclasses.dataclass(frozen=True)
class MoTSharedActionTokenInputSpec:
  """Clean action tokens obtained from the main backbone's action embedder.

  A zero-initialized linear layer projects the shared action embedding from
  `num_heads * head_dim` to the expert's `hidden_dim`, so the action-token
  contribution starts at zero. This input is valid only for clean experts and
  requires `candidate_action_token_layout="actions"` (the main backbone's
  readout-free action embedder). Its gradient policy is
  independent of the expert's attention-source gradient policies.

  Attributes:
    name: Identifier recorded in the architecture config. Runtime routing is
      determined by this spec's type.
    gradient: `"live"` lets the expert objective shape the main-backbone action
      embedder; `"stop_gradient"` cuts the gradient where the expert consumes
      the shared action tokens.
  """

  name: str = "actions"
  gradient: Literal["live", "stop_gradient"] = "live"

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("token input name must be non-empty")
    if self.gradient not in ("live", "stop_gradient"):
      raise ValueError(f"unknown shared action token gradient mode: {self.gradient!r}")


@dataclasses.dataclass(frozen=True)
class MoTReadoutSpec:
  """A learned query token appended to every candidate action.

  The token is zero-initialized. Its normalized final-layer state becomes the
  expert's named readout.

  Attributes:
    name: Identifier recorded in the architecture config; must be unique among
      the expert's outputs. Outputs are returned under the expert's name
      (`JointOutput.expert_readouts`), not this one; a forward on which one
      value expert ran also returns its readout as `JointOutput.readout_features`.
  """

  name: str = "readout"

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("readout name must be non-empty")


@dataclasses.dataclass(frozen=True)
class MoTVelocityHeadSpec:
  """A flow expert's action-velocity output.

  A linear head maps final noised-action token states from `hidden_dim` to the
  action dimension supplied to the model constructor.

  Attributes:
    name: Identifier recorded in the architecture config; must be unique among
      the expert's outputs. Outputs are returned unkeyed
      (`JointOutput.action_velocity`).
  """

  name: str = "velocity"

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("velocity head name must be non-empty")


@dataclasses.dataclass(frozen=True)
class MoTTimestepConditioningSpec:
  """Diffusion-timestep conditioning for a flow expert.

  Attributes:
    freq_dim: Frequency dimension of the flow expert's sinusoidal timestep
      embedding.
  """

  freq_dim: int = 256

  def __post_init__(self) -> None:
    if self.freq_dim <= 0:
      raise ValueError(f"timestep conditioning freq_dim must be positive, got {self.freq_dim}")
    if self.freq_dim % 2:
      raise ValueError(f"timestep conditioning freq_dim must be even, got {self.freq_dim}")


@dataclasses.dataclass(frozen=True)
class MoTProprioPrefixSpec:
  """A flow expert's proprioception and its history as clean tokens ahead of each candidate's noised chunk.

  One token embeds the current proprioception and one token per lag embeds the proprioception that many seconds
  earlier, each through a two-layer MLP with a hidden width of `encoder_hidden_dim` (one MLP for the current vector,
  one shared by the lags). The tokens run with the clean diffusion timestep like a clean action prefix and are
  excluded from the velocity output. Each holds the robot's pose at one moment, so it sits at that moment's time
  (`joint/engine.py`): the current token at the current frame and a lag's token that many seconds before it. A lag
  whose history reaches before the start of the episode is flagged as padded: it is zeroed before the embedding and
  hidden from attention.

  Attributes:
    current_dim: Width of the current proprioception vector.
    lag_dim: Width of the proprioception vector of one lag.
    lag_seconds: Seconds before the current time of each lag, most recent first: positive, finite and strictly
      increasing. Its length is the number of lag tokens.
    encoder_hidden_dim: Hidden width of both embedding MLPs.
    order: The order of the proprio tokens. `"by_lag"` puts the current token first, then the lags from the most
      recent to the oldest (the order of `lag_seconds`). `"chronological"` puts the lags from the oldest to the most
      recent, then the current token, which is the last clean token before the chunk. The rows of the expert's
      `proprio_prefix_lags` and `proprio_prefix_lags_is_pad` inputs are in token order: row `i` is the lag at
      `lag_seconds[i]` for `"by_lag"` and at `lag_seconds[num_lags - 1 - i]` for `"chronological"`.
  """

  current_dim: int
  lag_dim: int
  lag_seconds: tuple[float, ...]
  encoder_hidden_dim: int
  order: Literal["by_lag", "chronological"] = "by_lag"

  def __post_init__(self) -> None:
    if not isinstance(self.lag_seconds, tuple):
      raise TypeError(f"lag_seconds must be a tuple, got {type(self.lag_seconds).__name__}")
    for name, value in (
        ("current_dim", self.current_dim),
        ("lag_dim", self.lag_dim),
        ("encoder_hidden_dim", self.encoder_hidden_dim),
    ):
      if value <= 0:
        raise ValueError(f"proprio prefix {name} must be positive, got {value}")
    if not self.lag_seconds:
      raise ValueError("proprio prefix needs at least one lag in lag_seconds")
    lags_are_positive = all(math.isfinite(lag) and lag > 0 for lag in self.lag_seconds)
    lags_are_increasing = all(recent < older for recent, older in zip(self.lag_seconds, self.lag_seconds[1:]))
    if not (lags_are_positive and lags_are_increasing):
      raise ValueError(f"lag_seconds must be finite, positive and strictly increasing, got {self.lag_seconds}")
    if self.order not in ("by_lag", "chronological"):
      raise ValueError(f"unknown proprio prefix order: {self.order!r} (supports: 'by_lag', 'chronological')")

  @property
  def num_lags(self) -> int:
    return len(self.lag_seconds)

  @property
  def num_tokens(self) -> int:
    """Tokens per candidate action: the current-proprioception token and one token per lag."""
    return 1 + self.num_lags

  @property
  def token_seconds_before_now(self) -> tuple[float, ...]:
    """Seconds before the current time of each token, in token order."""
    if self.order == "by_lag":
      return (0.0, *self.lag_seconds)
    return (*reversed(self.lag_seconds), 0.0)

  @property
  def current_token_index(self) -> int:
    """Index of the current-proprioception token among the proprio tokens."""
    return 0 if self.order == "by_lag" else self.num_lags

  @property
  def lag_token_index(self) -> int:
    """Index of the first lag token among the proprio tokens."""
    return 1 if self.order == "by_lag" else 0


class MoTSegmentOffsets(NamedTuple):
  """Start offsets of the segments of one candidate action's expert tokens, in token order.

  The order is the clean-prefix steps, the proprio tokens (the current-proprioception token and the proprioception
  lags, in the order of `MoTProprioPrefixSpec.order`), the action chunk, the readouts. A segment the expert does not
  have is empty. Every consumer of the token layout reads these offsets, so none of them re-derives where a segment
  starts.

  Attributes:
    clean_prefix: Start of the clean action-prefix steps (always 0).
    proprio: Start of the proprio tokens, which ends the clean-prefix steps.
    proprio_current: Start of the current-proprioception token, a single token when the expert has a proprio
      prefix. It precedes the lags for `order="by_lag"` and follows them for `order="chronological"`.
    proprio_lags: Start of the lag tokens, one per lag when the expert has a proprio prefix.
    chunk: Start of the action chunk; the number of leading clean tokens.
    readouts: Start of the readout tokens, which ends the chunk.
    total: Tokens per candidate action.
  """

  clean_prefix: int
  proprio: int
  proprio_current: int
  proprio_lags: int
  chunk: int
  readouts: int
  total: int


@dataclasses.dataclass(frozen=True)
class MoTExpertSpec:
  """One named expert.

  Attributes:
    name: Unique expert identifier used for runtime input lookup and
      diagnostics.
    hidden_dim: The expert's residual width.
    ffn_dim: The inner width of the expert's feed-forward block.
    attention_sources: Main-backbone K/V sources available to the expert's
      self-attention. With `()`, self-attention uses only the expert's tokens.
      Observation and video K/V are shared by every candidate action; action
      K/V is candidate-specific.
    token_inputs: The expert's optional action-token input: clean or shared for
      a value expert, and noised for a flow expert.
    readouts: Readout query token appended to each candidate action, or `()`.
    velocity_heads: Flow expert's velocity head, or `()`.
    modulation: `"clean"` (timestep-free value reader) or `"adaln"`
      (diffusion-timestep flow expert).
    timestep_conditioning: The flow expert's diffusion-timestep conditioning
      spec; required for `"adaln"`, must be `None` for `"clean"`.
    expert_specific_cross_attention: Whether the expert builds its own
      cross-attention over privately projected text and optional proprioception.
    num_layers: Number of leading main-backbone blocks this expert joins. Expert
      layer `i` pairs with main-backbone block `i` for `i < num_layers`; after its
      last layer the expert's tokens pass through the remaining blocks unchanged
      and the readout/velocity head consumes them. `None` uses the full backbone depth. The bound
      against the backbone depth is checked at model construction, where that
      depth is known.
    action_horizon: Number of leading steps of each candidate action chunk the
      expert embeds as its private action tokens, at most the backbone's
      action horizon. `None` uses the backbone's action horizon. Only an
      expert with a `MoTCleanActionTokenInputSpec` input may set it: a flow
      expert predicts velocity for the full chunk, shared action tokens come
      from the main backbone at full length, and a readout-only expert embeds
      no action tokens. The bound against the backbone horizon is checked at
      model construction.
    clean_prefix_steps: Number of past action steps (the action history) a flow expert reads, clean, ahead of
      each candidate's noised chunk: steps `-clean_prefix_steps - 1 .. -2`, encoded like the chunk's steps. Step -1,
      the action that arrived at the current pose, is left out because every step is encoded relative to that pose.
      The prefix shares the action embedder, sits at those steps' times (`joint/engine.py`), runs at the clean
      diffusion timestep, hides its padded steps from attention and is excluded from the velocity output. 0 disables
      it.
    proprio_prefix: The flow expert's proprioception as clean tokens, or `None` (see `MoTProprioPrefixSpec`). They
      follow the clean action-prefix steps and lead the noised chunk. Such an expert reads proprioception only
      through these tokens: it builds no vector proprioception encoder and takes no backbone-proprio fallback.
    polyak_target_of: Name of the clean expert this one is a slowly updated copy of, for bootstrapped value
      targets. Such an expert has that expert's architecture and starts as its copy; its parameters live under
      `mot_target_experts`. The trainer must keep them out of the optimizer, stop gradients at the target's
      readout, and call `JointDiTBase.polyak_update_target_experts` after each step; the backbone does none of these.

  Each candidate action is represented by the leading clean tokens (`num_leading_clean_tokens`), one token per step
  of the expert's action horizon, when an action-token input is configured, followed by its
  readout token. For a readout-only clean expert, the configured attention
  sources provide its features. With an 'action' source they convey action
  content and runtime actions set the candidate count; without one the expert
  reads no actions (`reads_actions`), runs without them and has one candidate.
  An expert must define at least one observable output.
  """

  name: str
  hidden_dim: int
  ffn_dim: int
  attention_sources: (
      tuple[()]
      | tuple[MoTSourceSpec]
      | tuple[MoTSourceSpec, MoTSourceSpec]
      | tuple[MoTSourceSpec, MoTSourceSpec, MoTSourceSpec]
  ) = (MoTSourceSpec(),)
  token_inputs: (
      tuple[()] | tuple[MoTCleanActionTokenInputSpec | MoTNoisedActionTokenInputSpec | MoTSharedActionTokenInputSpec]
  ) = (MoTCleanActionTokenInputSpec(),)
  readouts: tuple[()] | tuple[MoTReadoutSpec] = (MoTReadoutSpec(),)
  velocity_heads: tuple[()] | tuple[MoTVelocityHeadSpec] = ()
  modulation: Literal["clean", "adaln"] = "clean"
  timestep_conditioning: MoTTimestepConditioningSpec | None = None
  expert_specific_cross_attention: bool = True
  num_layers: int | None = None
  action_horizon: int | None = None
  clean_prefix_steps: int = 0
  proprio_prefix: MoTProprioPrefixSpec | None = None
  polyak_target_of: str | None = None

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("expert name must be non-empty")
    if self.polyak_target_of is not None and self.modulation != "clean":
      raise ValueError(f"expert {self.name!r}: only a clean expert can be a Polyak target")
    if self.hidden_dim <= 0 or self.ffn_dim <= 0:
      raise ValueError(f"expert {self.name!r}: hidden_dim/ffn_dim must be positive")
    if self.num_layers is not None and self.num_layers <= 0:
      raise ValueError(f"expert {self.name!r}: num_layers must be positive when set, got {self.num_layers}")
    if self.action_horizon is not None and self.action_horizon <= 0:
      raise ValueError(f"expert {self.name!r}: action_horizon must be positive when set, got {self.action_horizon}")
    if len(self.token_inputs) > 1:
      raise ValueError(f"expert {self.name!r}: at most one token input, got {len(self.token_inputs)}")
    if not self.token_inputs:
      if self.modulation != "clean":
        raise ValueError(
            f"expert {self.name!r}: a readout-only expert must use clean modulation "
            f"(got modulation={self.modulation!r})"
        )
      if not self.attention_sources:
        raise ValueError(
            f"expert {self.name!r}: a readout-only expert requires an attention source because it has no token input"
        )
    if len(self.readouts) > 1:
      raise ValueError(f"expert {self.name!r}: at most one readout is supported, got {len(self.readouts)}")
    if len(self.velocity_heads) > 1:
      raise ValueError(f"expert {self.name!r}: at most one velocity head is supported, got {len(self.velocity_heads)}")
    output_names = [readout.name for readout in self.readouts] + [head.name for head in self.velocity_heads]
    if len(set(output_names)) != len(output_names):
      raise ValueError(f"expert {self.name!r} has duplicate output (readout/velocity) names: {output_names}")
    source_token_groups = [source.stream for source in self.attention_sources]
    if len(set(source_token_groups)) != len(source_token_groups):
      raise ValueError(f"expert {self.name!r} has duplicate attention source streams: {source_token_groups}")
    if self.modulation not in ("clean", "adaln"):
      raise ValueError(f"unknown modulation: {self.modulation!r} (expected 'clean' or 'adaln')")
    token_input = self.token_inputs[0] if self.token_inputs else None
    if self.modulation == "adaln":
      if self.timestep_conditioning is None:
        raise ValueError(f"flow expert {self.name!r} (modulation='adaln') requires timestep_conditioning")
      if not self.velocity_heads:
        raise ValueError(f"flow expert {self.name!r} (modulation='adaln') requires at least one velocity head")
      if self.readouts:
        raise ValueError(f"flow expert {self.name!r} (modulation='adaln') cannot have readout tokens")
      if isinstance(token_input, MoTSharedActionTokenInputSpec):
        raise ValueError(
            f"flow expert {self.name!r} (modulation='adaln') cannot take a shared (base) action token input"
        )
      if not isinstance(token_input, MoTNoisedActionTokenInputSpec):
        raise ValueError(f"flow expert {self.name!r} (modulation='adaln') requires a noised token input")
    else:
      if self.timestep_conditioning is not None:
        raise ValueError(f"expert {self.name!r}: modulation='clean' requires timestep_conditioning=None")
      if isinstance(token_input, MoTNoisedActionTokenInputSpec):
        raise ValueError(f"clean expert {self.name!r} cannot take a noised token input (use modulation='adaln')")
      if self.velocity_heads:
        raise ValueError(f"clean expert {self.name!r} cannot have velocity heads (use modulation='adaln')")
      if not self.readouts:
        raise ValueError(f"clean expert {self.name!r} is empty because it has no readout token")
    # A clean action-token input implies clean modulation: the AdaLN branch above requires a noised input.
    if self.action_horizon is not None and not isinstance(token_input, MoTCleanActionTokenInputSpec):
      raise ValueError(f"expert {self.name!r}: action_horizon can only shorten a clean expert's private action tokens")
    if self.clean_prefix_steps < 0:
      raise ValueError(f"expert {self.name!r}: clean_prefix_steps must be non-negative, got {self.clean_prefix_steps}")
    if self.clean_prefix_steps and self.modulation != "adaln":
      raise ValueError(
          f"expert {self.name!r}: clean_prefix_steps needs a flow expert (modulation='adaln'), "
          f"got modulation={self.modulation!r}"
      )
    if self.proprio_prefix is not None:
      if not isinstance(self.proprio_prefix, MoTProprioPrefixSpec):
        raise TypeError(
            f"expert {self.name!r}: proprio_prefix must be a MoTProprioPrefixSpec, got {type(self.proprio_prefix)}"
        )
      if self.modulation != "adaln":
        raise ValueError(
            f"expert {self.name!r}: proprio_prefix needs a flow expert (modulation='adaln'), "
            f"got modulation={self.modulation!r}"
        )

  @property
  def num_readout_tokens(self) -> int:
    """Number of learned readout tokens appended per candidate action."""
    return len(self.readouts)

  @property
  def reads_actions(self) -> bool:
    """Whether the expert takes action content, through a token input or an 'action' attention source. A clean
    expert that does needs the forward's `actions`. A readout-only expert without an 'action' source does not: it
    scores what its sources show (the observation, the future video) rather than a candidate action, and has a
    single candidate."""
    return bool(self.token_inputs) or any(source.stream == "action" for source in self.attention_sources)

  @property
  def num_leading_clean_tokens(self) -> int:
    """Number of clean tokens (action-prefix steps and proprio-prefix tokens) that lead each candidate's chunk."""
    proprio_prefix_tokens = 0 if self.proprio_prefix is None else self.proprio_prefix.num_tokens
    return self.clean_prefix_steps + proprio_prefix_tokens

  def segment_offsets(self, action_horizon: int) -> MoTSegmentOffsets:
    """Return where each segment of one candidate action's tokens starts.

    Args:
      action_horizon: The expert's resolved horizon: `self.action_horizon` when
        set, otherwise the backbone's.
    """
    chunk_start = self.num_leading_clean_tokens
    readouts_start = chunk_start + (action_horizon if self.token_inputs else 0)
    if self.proprio_prefix is None:
      proprio_current = proprio_lags = self.clean_prefix_steps
    else:
      proprio_current = self.clean_prefix_steps + self.proprio_prefix.current_token_index
      proprio_lags = self.clean_prefix_steps + self.proprio_prefix.lag_token_index
    return MoTSegmentOffsets(
        clean_prefix=0,
        proprio=self.clean_prefix_steps,
        proprio_current=proprio_current,
        proprio_lags=proprio_lags,
        chunk=chunk_start,
        readouts=readouts_start,
        total=readouts_start + len(self.readouts),
    )

  def tokens_per_candidate_action(self, action_horizon: int) -> int:
    """Return the number of leading clean, action and readout tokens for one candidate action.

    Args:
      action_horizon: The expert's resolved horizon: `self.action_horizon` when
        set, otherwise the backbone's.
    """
    return self.segment_offsets(action_horizon).total


@dataclasses.dataclass(frozen=True)
class MoTSpec:
  """Ordered experts in a Mixture-of-Transformers backbone.

  `JointOutput` carries one `action_velocity`, so at most one AdaLN flow expert is allowed. Several clean experts may
  run side by side; `JointOutput.expert_readouts` carries each one's readout under its name, and
  `JointOutput.readout_features` the readout of a forward in which exactly one clean expert ran.

  Attributes:
    experts: Uniquely named expert specs.
  """

  experts: tuple[MoTExpertSpec, ...]

  def __post_init__(self) -> None:
    if not self.experts:
      raise ValueError("MoTSpec requires at least one expert")
    expert_names = [expert.name for expert in self.experts]
    if len(set(expert_names)) != len(expert_names):
      raise ValueError(f"duplicate expert names: {expert_names}")
    experts_by_name = {expert.name: expert for expert in self.experts}
    for expert in self.experts:
      if expert.polyak_target_of is None:
        continue
      online_expert = experts_by_name.get(expert.polyak_target_of)
      if online_expert is None or online_expert.polyak_target_of is not None:
        raise ValueError(
            f"expert {expert.name!r}: polyak_target_of={expert.polyak_target_of!r} must name an expert of this spec "
            "that is not itself a Polyak target"
        )
      if dataclasses.replace(expert, name=online_expert.name, polyak_target_of=None) != online_expert:
        raise ValueError(
            f"expert {expert.name!r} must have the architecture of {online_expert.name!r}, the expert it follows"
        )
    num_adaln = sum(1 for expert in self.experts if expert.modulation == "adaln")
    if num_adaln > 1:
      raise ValueError(f"at most one adaln (flow/action) expert is supported, got {num_adaln}")

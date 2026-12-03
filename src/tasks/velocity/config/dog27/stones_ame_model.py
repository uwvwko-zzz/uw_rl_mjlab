"""State-conditioned map attention for RSL-RL's separate actor and critic models."""

import warnings
from copy import deepcopy

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from torch import nn
from torch._dynamo.exc import BackendCompilerFailed, Unsupported
from torch.nn import functional as F

from .mdp.stones_ame import SCAN_SHAPE, SCAN_SIZE

MAP_GROUP = "elevation"
EMBED_DIM = 64
NUM_HEADS = 16


class AmePPO(PPO):
  """Configure the AME encoder for RSL-RL's BF16 update path."""

  def __init__(self, *args, device="cpu", use_mixed_precision=True, compile_encoder=True, **kwargs):
    enable_bf16 = False
    if use_mixed_precision and torch.device(device).type == "cuda":
      with torch.cuda.device(device):
        enable_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    super().__init__(*args, device=device, use_mixed_precision=enable_bf16, **kwargs)
    if enable_bf16 and compile_encoder:
      for model in (self.actor, self.critic):
        if isinstance(model, AmeModel):
          model.compile_map_encoder()


class MapEncoder(nn.Module):
  def __init__(self, proprio_dim):
    super().__init__()
    height, width = SCAN_SHAPE
    size_x, size_y = SCAN_SIZE
    y, x = torch.meshgrid(
      torch.linspace(-size_y / 2, size_y / 2, height),
      torch.linspace(-size_x / 2, size_x / 2, width),
      indexing="ij",
    )
    self.register_buffer("xy", torch.stack((x, y))[None], persistent=False)
    self.cnn = nn.Sequential(
      nn.Conv2d(3, 16, kernel_size=5, padding=2, stride=2),
      nn.ReLU(),
      nn.BatchNorm2d(16),
      nn.Conv2d(16, EMBED_DIM, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(EMBED_DIM),
    ).to(memory_format=torch.channels_last)
    self.query = nn.Linear(proprio_dim, EMBED_DIM)
    self.attention = nn.MultiheadAttention(EMBED_DIM, num_heads=NUM_HEADS, batch_first=True)

  def _attend(self, query: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    # Project the single query to key space, and project values after pooling.
    # A per-head key bias adds a constant across positions, which cancels in softmax.
    query_weight, key_weight, value_weight = self.attention.in_proj_weight.chunk(3, dim=0)
    bias = self.attention.in_proj_bias
    assert bias is not None
    query_bias, _, value_bias = bias.chunk(3)
    num_heads = self.attention.num_heads
    head_dim = self.attention.head_dim
    query_heads = F.linear(query, query_weight, query_bias).unflatten(-1, (num_heads, head_dim))
    key_weight = key_weight.view(num_heads, head_dim, -1)
    score_queries = torch.einsum("bhd,hdc->bhc", query_heads, key_weight)
    # Each projected head is a query over the same unprojected terrain tokens.
    terrain = tokens.unsqueeze(1)
    pooled = F.scaled_dot_product_attention(
      score_queries.unsqueeze(1), terrain, terrain, scale=head_dim**-0.5
    ).squeeze(1)
    value_weight = value_weight.view(num_heads, head_dim, -1)
    heads = torch.einsum("bhc,hdc->bhd", pooled, value_weight).flatten(1)
    return self.attention.out_proj(heads + value_bias.to(dtype=heads.dtype))

  def forward(self, proprio: torch.Tensor, height_map: torch.Tensor) -> torch.Tensor:
    coords = self.xy.expand(height_map.shape[0], -1, -1, -1)
    xyz = torch.cat((coords, height_map), dim=1).contiguous(memory_format=torch.channels_last)
    tokens = self.cnn(xyz).flatten(2).transpose(1, 2)
    encoded = self._attend(self.query(proprio), tokens)
    return torch.cat((proprio, encoded), dim=-1)


class AmeModel(MLPModel):
  """An MLP head on proprioception and a 64-dimensional terrain summary."""

  def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
    groups = list(obs_groups[obs_set])
    expected_shape = (1, *SCAN_SHAPE)
    if MAP_GROUP not in groups or tuple(obs[MAP_GROUP].shape[1:]) != expected_shape:
      raise ValueError(f"AME requires the '{MAP_GROUP}' observation with shape [batch, {expected_shape}].")
    proprio_groups = [group for group in groups if group != MAP_GROUP]
    super().__init__(obs, {**obs_groups, obs_set: proprio_groups}, obs_set, output_dim, **kwargs)
    self.map_encoder = MapEncoder(self.obs_dim)
    self._compiled_encoder = None

  def compile_map_encoder(self) -> None:
    # Compile the bound forward method so the original module owns all weights.
    self._compiled_encoder = torch.compile(self.map_encoder.forward, fullgraph=True, dynamic=False)

  def _get_latent_dim(self) -> int:
    return self.obs_dim + EMBED_DIM

  def get_latent(self, obs, masks=None, hidden_state=None):
    proprio = super().get_latent(obs, masks, hidden_state)
    height_map = obs[MAP_GROUP]
    if self._compiled_encoder is not None and self.training and torch.is_grad_enabled() and torch.is_autocast_enabled():
      try:
        return self._compiled_encoder(proprio, height_map)
      except (BackendCompilerFailed, Unsupported) as exc:
        self._compiled_encoder = None
        warnings.warn(f"AME encoder compilation failed. Using eager execution. {exc}", stacklevel=2)
    return self.map_encoder(proprio, height_map)

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    return AmeExport(self, verbose)

  def as_jit(self) -> nn.Module:
    return AmeExport(self)


class AmeExport(nn.Module):
  """Deterministic policy taking separate proprioception and height inputs."""

  def __init__(self, model: AmeModel, verbose: bool = False):
    super().__init__()
    self.verbose = verbose
    self.obs_dim = model.obs_dim
    self.height_shape = (1, *SCAN_SHAPE)
    self.obs_normalizer = deepcopy(model.obs_normalizer)
    self.map_encoder = deepcopy(model.map_encoder)
    self.mlp = deepcopy(model.mlp)
    distribution = model.distribution
    self.output = distribution.as_deterministic_output_module() if distribution is not None else nn.Identity()

  def forward(self, obs: torch.Tensor, height_map: torch.Tensor) -> torch.Tensor:
    features = self.map_encoder(self.obs_normalizer(obs), height_map)
    return self.output(self.mlp(features))

  @torch.jit.export
  def reset(self) -> None:
    pass

  def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(1, self.obs_dim), torch.zeros(1, *self.height_shape)

  @property
  def input_names(self) -> list[str]:
    return ["obs", "height_map"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import itertools
import math
from typing import Union

# ==============================================================================
# 1. Global Context & Naming State
# ==============================================================================
_var_counter = itertools.count()
_current_frame_range: tuple[FrameBound, FrameBound] | None = None
_default_warp_matrix: list[list[float]] | None = None


def _fresh_var(prefix: str = "buf") -> str:
  return f"{prefix}_{next(_var_counter)}"


def set_warp_matrix(matrix) -> None:
  """Sets the global 3x3 perspective matrix used by all subsequent warp(img) calls."""
  global _default_warp_matrix
  _default_warp_matrix = [
      [float(matrix[r][c]) for c in range(3)] for r in range(3)
  ]


# ==============================================================================
# 2. Core IR Nodes & Operator Overloading
# ==============================================================================
ScalarOrNode = Union["Node", "ScalarIndex", int, float]
FrameBound = Union[int, "Node", "ScalarIndex"]


def _compute_max_frames(
    start_f: FrameBound, end_f: FrameBound, *sources: ScalarOrNode
) -> int:
  if isinstance(start_f, int) and isinstance(end_f, int):
    return max(1, end_f - start_f)
  if isinstance(end_f, int):
    return max(1, end_f)
  for src in sources:
    if isinstance(src, InputImage):
      return src.total_frames
    if isinstance(src, Node) and not src.is_scalar:
      return src.max_frames
  raise ValueError(
      "Cannot infer buffer capacity when end_frame is a dynamic scalar node "
      "and no reference InputImage or 2D frame node is present."
  )


class Node:
  var_name: str
  width: int
  height: int
  start_frame: FrameBound
  end_frame: FrameBound
  max_frames: int
  is_scalar: bool = False

  def __hash__(self) -> int:
    return id(self)

  def __getitem__(self, frame_idx: int) -> ScalarIndex:
    if not self.is_scalar:
      raise TypeError("Frame indexing is only supported on scalar nodes.")
    if not isinstance(frame_idx, int):
      raise TypeError("Frame index must be a constant integer.")
    return ScalarIndex(node=self, frame_idx=frame_idx)

  # Arithmetic
  def __add__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("add", self, other)

  def __radd__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("add", other, self)

  def __sub__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("sub", self, other)

  def __rsub__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("sub", other, self)

  def __mul__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("mul", self, other)

  def __rmul__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("mul", other, self)

  def __truediv__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("div", self, other)

  def __rtruediv__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("div", other, self)

  # Bitwise / Logical
  def __or__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("or", self, other)

  def __ror__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("or", other, self)

  def __and__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("and", self, other)

  def __rand__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("and", other, self)

  def __xor__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("xor", self, other)

  def __rxor__(self, other: ScalarOrNode) -> PointwiseNode:
    return PointwiseNode("xor", other, self)

  # Comparisons
  def __gt__(self, other: ScalarOrNode) -> CompareNode:
    return CompareNode(">", self, other)

  def __ge__(self, other: ScalarOrNode) -> CompareNode:
    return CompareNode(">=", self, other)

  def __lt__(self, other: ScalarOrNode) -> CompareNode:
    return CompareNode("<", self, other)

  def __le__(self, other: ScalarOrNode) -> CompareNode:
    return CompareNode("<=", self, other)

  def __eq__(self, other: ScalarOrNode) -> CompareNode:  # type: ignore[override]
    return CompareNode("==", self, other)

  def __ne__(self, other: ScalarOrNode) -> CompareNode:  # type: ignore[override]
    return CompareNode("!=", self, other)


@dataclass(frozen=True)
class ScalarIndex:
  node: Node
  frame_idx: int


@dataclass(eq=False)
class InputImage(Node):
  name: str
  height: int
  width: int
  total_frames: int
  path: str | None = None
  warp_matrix: list[list[float]] | None = None
  var_name: str = field(init=False)
  start_frame: int = field(default=0, init=False)
  end_frame: int = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    self.var_name = self.name
    self.end_frame = self.total_frames
    self.max_frames = self.total_frames
    if self.warp_matrix is not None:
      self.warp_matrix = [
          [float(self.warp_matrix[r][c]) for c in range(3)] for r in range(3)
      ]


@dataclass(eq=False)
class FrameIndex(Node):
  """Symbolic node representing the current loop index `f` inside frame_range."""

  var_name: str = field(default="f", init=False)
  width: int = field(default=1, init=False)
  height: int = field(default=1, init=False)
  is_scalar: bool = field(default=True, init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(default=1, init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "FrameIndex must be created inside 'with frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range


@dataclass(eq=False)
class StateNode(Node):
  """Persistent single-frame (height x width) GPU buffer carried across frames."""

  init_value: float = 0.0
  width: int = 640
  height: int = 480
  var_name: str = field(default_factory=lambda: _fresh_var("state"), init=False)
  start_frame: int = field(default=0, init=False)
  end_frame: int = field(default=1, init=False)
  max_frames: int = field(default=1, init=False)
  _assignments: list[StateAssignNode] = field(default_factory=list, init=False)

  def assign(self, expr: Node) -> StateAssignNode:
    node = StateAssignNode(target=self, value=expr)
    self._assignments.append(node)
    return node

@dataclass(eq=False)
class StateAssignNode(Node):
  """Writes `value` back into the persistent `target` StateNode on each frame."""

  target: StateNode
  value: Node
  var_name: str = field(init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(default=1, init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "StateNode.assign() must be called inside 'with frame_range(start,"
          " end)'"
      )
    self.var_name = self.target.var_name
    self.width, self.height = self.target.width, self.target.height
    self.start_frame, self.end_frame = _current_frame_range


@dataclass(eq=False)
class FillNode(Node):
  value: float
  width: int
  height: int
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "zeros()/ones()/full() must be called inside 'with frame_range(start,"
          " end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    if isinstance(self.start_frame, int) and isinstance(self.end_frame, int):
      self.max_frames = max(1, self.end_frame - self.start_frame)
    elif isinstance(self.end_frame, int):
      self.max_frames = max(1, self.end_frame)
    else:
      raise ValueError(
          "zeros()/ones()/full() requires a static integer end frame when"
          " no reference image is given."
      )


@dataclass(eq=False)
class PointwiseNode(Node):
  op: str
  left: ScalarOrNode
  right: ScalarOrNode
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          f"Operation '{self.op}' must be called inside 'with"
          " frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.width, self.height, self.is_scalar = _infer_shape(
        self.left, self.right
    )
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.left, self.right
    )


@dataclass(eq=False)
class CompareNode(Node):
  op: str
  left: ScalarOrNode
  right: ScalarOrNode
  var_name: str = field(default_factory=lambda: _fresh_var("mask"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          f"Comparison '{self.op}' must be called inside 'with"
          " frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.width, self.height, self.is_scalar = _infer_shape(
        self.left, self.right
    )
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.left, self.right
    )


@dataclass(eq=False)
class WhereNode(Node):
  cond: Node
  x: ScalarOrNode
  y: ScalarOrNode
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "where() must be called inside 'with frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.width, self.height, self.is_scalar = _infer_shape(
        self.cond, self.x, self.y
    )
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.cond, self.x, self.y
    )


@dataclass(eq=False)
class WarpNode(Node):
  source: Node
  matrix: list[list[float]] | None = None
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "warp() must be called inside 'with frame_range(start, end)'"
      )
    if self.matrix is None:
      if (
          isinstance(self.source, InputImage)
          and self.source.warp_matrix is not None
      ):
        self.matrix = self.source.warp_matrix
      else:
        self.matrix = _default_warp_matrix
    else:
      self.matrix = [
          [float(self.matrix[r][c]) for c in range(3)] for r in range(3)
      ]

    self.width, self.height = self.source.width, self.source.height
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


@dataclass(eq=False)
class GaussianLaplaceNode(Node):
  source: Node
  sigma: float = 1.0
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "gaussian_laplace() must be called inside 'with frame_range(start,"
          " end)'"
      )
    self.width, self.height = self.source.width, self.source.height
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


@dataclass(eq=False)
class GaussianGradientMagnitudeNode(Node):
  source: Node
  sigma: float = 1.0
  var_name: str = field(default_factory=lambda: _fresh_var("buf"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "gaussian_gradient_magnitude() must be called inside 'with"
          " frame_range(start, end)'"
      )
    self.width, self.height = self.source.width, self.source.height
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


@dataclass(eq=False)
class ThresholdNode(Node):
  source: Node
  var_name: str = field(
      default_factory=lambda: _fresh_var("thresh"), init=False
  )
  width: int = field(default=1, init=False)
  height: int = field(default=1, init=False)
  is_scalar: bool = field(default=True, init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "threshold() must be called inside 'with frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


@dataclass(eq=False)
class DigitizeNode(Node):
  source: Node
  thresh: ScalarOrNode
  var_name: str = field(default_factory=lambda: _fresh_var("dig"), init=False)
  width: int = field(init=False)
  height: int = field(init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "digitize() must be called inside 'with frame_range(start, end)'"
      )
    self.width, self.height = self.source.width, self.source.height
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source, self.thresh
    )


@dataclass(eq=False)
class ReduceNode(Node):
  op: str
  source: Node
  var_name: str = field(default_factory=lambda: _fresh_var("red"), init=False)
  width: int = field(default=1, init=False)
  height: int = field(default=1, init=False)
  is_scalar: bool = field(default=True, init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          f"array_{self.op}() must be called inside 'with frame_range(start,"
          " end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


@dataclass(eq=False)
class LabelNode(Node):
  source: Node
  var_name: str = field(default_factory=lambda: _fresh_var("lbl"), init=False)
  width: int = field(default=1, init=False)
  height: int = field(default=1, init=False)
  is_scalar: bool = field(default=True, init=False)
  start_frame: FrameBound = field(init=False)
  end_frame: FrameBound = field(init=False)
  max_frames: int = field(init=False)

  def __post_init__(self):
    if _current_frame_range is None:
      raise RuntimeError(
          "label() must be called inside 'with frame_range(start, end)'"
      )
    self.start_frame, self.end_frame = _current_frame_range
    self.max_frames = _compute_max_frames(
        self.start_frame, self.end_frame, self.source
    )


def _infer_shape(*items: ScalarOrNode) -> tuple[int, int, bool]:
  w, h, has_2d = 1, 1, False
  for item in items:
    if isinstance(item, Node) and not item.is_scalar:
      if has_2d and (item.width != w or item.height != h):
        raise ValueError(
            f"Shape mismatch: ({h}, {w}) vs ({item.height}, {item.width})"
        )
      w, h, has_2d = item.width, item.height, True
  return w, h, not has_2d


# ==============================================================================
# 3. User-Facing DSL Functions & Context Manager
# ==============================================================================
@contextmanager
def frame_range(start: FrameBound, end: FrameBound):
  global _current_frame_range
  for bound in (start, end):
    if isinstance(bound, Node) and not bound.is_scalar:
      raise ValueError(
          "frame_range() bounds must be ints or scalar Nodes (e.g. array_min,"
          " threshold)."
      )
  prev = _current_frame_range
  _current_frame_range = (start, end)
  try:
    yield FrameIndex()
  finally:
    _current_frame_range = prev


def state(
    init_value: float = 0.0, height: int = 480, width: int = 640
) -> StateNode:
  return StateNode(init_value=float(init_value), width=width, height=height)


def full(
    value: float, height: int = 480, width: int = 640
) -> FillNode:
  return FillNode(value=float(value), width=width, height=height)


def zeros(height: int = 480, width: int = 640) -> FillNode:
  return FillNode(value=0.0, width=width, height=height)


def ones(height: int = 480, width: int = 640) -> FillNode:
  return FillNode(value=1.0, width=width, height=height)


def warp(img: Node, matrix=None) -> WarpNode:
  return WarpNode(source=img, matrix=matrix)


def gaussian_laplace(img: Node, sigma: float = 1.0) -> GaussianLaplaceNode:
  return GaussianLaplaceNode(source=img, sigma=sigma)


def gaussian_gradient_magnitude(
    img: Node, sigma: float = 1.0
) -> GaussianGradientMagnitudeNode:
  return GaussianGradientMagnitudeNode(source=img, sigma=sigma)


def threshold(img: Node) -> ThresholdNode:
  return ThresholdNode(source=img)


def digitize(img: Node, thresh: ScalarOrNode) -> DigitizeNode:
  return DigitizeNode(source=img, thresh=thresh)


def array_min(img: Node) -> ReduceNode:
  return ReduceNode(op="min", source=img)


def array_max(img: Node) -> ReduceNode:
  return ReduceNode(op="max", source=img)


def label(img: Node) -> LabelNode:
  return LabelNode(source=img)


def add(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("add", a, b)


def subtract(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("sub", a, b)


def multiply(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("mul", a, b)


def divide(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("div", a, b)


def maximum(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("max", a, b)


def minimum(a: ScalarOrNode, b: ScalarOrNode) -> PointwiseNode:
  return PointwiseNode("min", a, b)


def where(cond: Node, x: ScalarOrNode, y: ScalarOrNode = 0.0) -> WhereNode:
  return WhereNode(cond=cond, x=x, y=y)


# ==============================================================================
# 4. SciPy-Exact 1D Gaussian Filter Weights Precomputation
# ==============================================================================
def _gaussian_kernel1d(
    sigma: float, order: int = 0, truncate: float = 4.0
) -> list[float]:
  radius = int(truncate * float(sigma) + 0.5)
  sigma2 = sigma * sigma
  x = list(range(-radius, radius + 1))
  phi_x = [math.exp(-0.5 / sigma2 * (v * v)) for v in x]
  s = sum(phi_x)
  phi_x = [v / s for v in phi_x]

  if order == 0:
    return phi_x
  elif order == 1:
    return [-v / sigma2 * p for v, p in zip(x, phi_x)]
  elif order == 2:
    return [(v * v - sigma2) / (sigma2 * sigma2) * p for v, p in zip(x, phi_x)]
  else:
    raise ValueError(f"Unsupported Gaussian derivative order: {order}")


# ==============================================================================
# 5. Topological Graph Traversal
# ==============================================================================
def get_order(
    outputs: list[Node],
) -> tuple[list[InputImage], list[StateNode], list[Node]]:
  visited: set[int] = set()
  inputs: list[InputImage] = []
  states: list[StateNode] = []
  steps: list[Node] = []

  def visit(obj: ScalarOrNode | FrameBound):
    if isinstance(obj, ScalarIndex):
      visit(obj.node)
      return
    if not isinstance(obj, Node):
      return
    obj_id = id(obj)
    if obj_id in visited:
      return
    visited.add(obj_id)

    if isinstance(obj, FrameIndex):
      return
    if isinstance(obj, InputImage):
      inputs.append(obj)
      return
    if isinstance(obj, StateNode):
      states.append(obj)
      for assign_node in obj._assignments:
        visit(assign_node)
      return

    visit(obj.start_frame)
    visit(obj.end_frame)

    if isinstance(obj, StateAssignNode):
      visit(obj.target)
      visit(obj.value)
    elif isinstance(
        obj,
        (
            WarpNode,
            GaussianLaplaceNode,
            GaussianGradientMagnitudeNode,
            ThresholdNode,
            ReduceNode,
            LabelNode,
        ),
    ):
      visit(obj.source)
    elif isinstance(obj, DigitizeNode):
      visit(obj.source)
      visit(obj.thresh)
    elif isinstance(obj, (PointwiseNode, CompareNode)):
      visit(obj.left)
      visit(obj.right)
    elif isinstance(obj, WhereNode):
      visit(obj.cond)
      visit(obj.x)
      visit(obj.y)

    steps.append(obj)

  for out in outputs:
    visit(out)
  return inputs, states, steps


# ==============================================================================
# 6. Warp Matrix & Graph Grouping Helpers
# ==============================================================================
def _invert_3x3(m: list[list[float]]) -> list[list[float]]:
  """Pure-Python 3x3 matrix inversion."""
  a, b, c = m[0]
  d, e, f = m[1]
  g, h, i = m[2]
  det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
  if abs(det) < 1e-12:
    raise ValueError("Perspective transformation matrix is singular.")
  inv_det = 1.0 / det
  return [
      [
          (e * i - f * h) * inv_det,
          (c * h - b * i) * inv_det,
          (b * f - c * e) * inv_det,
      ],
      [
          (f * g - d * i) * inv_det,
          (a * i - c * g) * inv_det,
          (c * d - a * f) * inv_det,
      ],
      [
          (d * h - e * g) * inv_det,
          (b * g - a * h) * inv_det,
          (a * e - b * d) * inv_det,
      ],
  ]


def _collect_warp_matrices(
    steps: list[Node],
) -> tuple[
    dict[tuple[float, ...], tuple[str, list[float]]], dict[WarpNode, str]
]:
  """Deduplicates 3x3 warp matrices and computes their 9-element inverse."""
  tables: dict[tuple[float, ...], tuple[str, list[float]]] = {}
  node_to_var: dict[WarpNode, str] = {}

  identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

  for step in steps:
    if isinstance(step, WarpNode):
      if step.matrix is None:
        key = tuple(identity)
        inv_flat = identity
      else:
        mat = [[float(step.matrix[r][c]) for c in range(3)] for r in range(3)]
        key = tuple(val for row in mat for val in row)
        inv_m = _invert_3x3(mat)
        inv_flat = [val for row in inv_m for val in row]

      if key not in tables:
        tables[key] = (_fresh_var("warp_src"), inv_flat)
      node_to_var[step] = tables[key][0]

  return tables, node_to_var


def _bound_key(bound: FrameBound):
  """Hashable key for itertools.groupby that never triggers Node.__eq__."""
  if isinstance(bound, int):
    return ("int", bound)
  if isinstance(bound, ScalarIndex):
    return ("idx", id(bound.node), bound.frame_idx)
  return ("node", id(bound))


# ==============================================================================
# 7. CUDA Code Generator
# ==============================================================================
_OP_ENUM = {
    "add": "OP_ADD",
    "sub": "OP_SUB",
    "mul": "OP_MUL",
    "div": "OP_DIV",
    "max": "OP_MAX",
    "min": "OP_MIN",
    "or": "OP_OR",
    "and": "OP_AND",
    "xor": "OP_XOR",
}
_CMP_ENUM = {
    ">": "CMP_GT",
    ">=": "CMP_GE",
    "<": "CMP_LT",
    "<=": "CMP_LE",
    "==": "CMP_EQ",
    "!=": "CMP_NE",
}


def _bound_c_expr(
    bound: FrameBound, bound_vars: dict[tuple[Node, int], str]
) -> str:
  if isinstance(bound, int):
    return str(bound)
  if isinstance(bound, ScalarIndex):
    return bound_vars[(bound.node, bound.frame_idx)]
  assert isinstance(bound, Node)
  return bound_vars[(bound, 0)]


def _operand_expr(
    val: ScalarOrNode,
    frame_elems: int,
    const_map: dict[float, str],
    bound_vars: dict[tuple[Node, int], str],
    frame_idx_var: str,
) -> str:
  if isinstance(val, FrameIndex):
    return frame_idx_var
  if isinstance(val, StateNode):
    return val.var_name
  if isinstance(val, ScalarIndex):
    return f"{val.node.var_name} + {val.frame_idx}"
  if isinstance(val, Node):
    stride = 1 if val.is_scalar else frame_elems
    start_expr = _bound_c_expr(val.start_frame, bound_vars)
    return f"{val.var_name} + (f - ({start_expr})) * {stride}"
  return const_map[float(val)]


def _operand_stride(val: ScalarOrNode) -> int:
  if isinstance(val, Node) and not val.is_scalar:
    return 1
  return 0


def _collect_constants(steps: list[Node]) -> dict[float, str]:
  consts: dict[float, str] = {}

  def register(val: ScalarOrNode):
    if isinstance(val, (int, float)) and not isinstance(val, bool):
      fval = float(val)
      if fval not in consts:
        consts[fval] = _fresh_var("const")

  for step in steps:
    if isinstance(step, (PointwiseNode, CompareNode)):
      register(step.left)
      register(step.right)
    elif isinstance(step, WhereNode):
      register(step.x)
      register(step.y)
    elif isinstance(step, DigitizeNode):
      register(step.thresh)

  return consts


def _collect_gaussian_weights(
    steps: list[Node],
) -> dict[tuple[float, int], tuple[str, list[float]]]:
  weights_map: dict[tuple[float, int], tuple[str, list[float]]] = {}

  def register(sigma: float, order: int):
    key = (float(sigma), order)
    if key not in weights_map:
      w = _gaussian_kernel1d(sigma, order)
      weights_map[key] = (_fresh_var(f"w_o{order}"), w)

  for step in steps:
    if isinstance(step, GaussianLaplaceNode):
      register(step.sigma, 0)
      register(step.sigma, 2)
    elif isinstance(step, GaussianGradientMagnitudeNode):
      register(step.sigma, 0)
      register(step.sigma, 1)

  return weights_map


def _uses_frame_index(steps: list[Node]) -> bool:
  for step in steps:
    if isinstance(step, (PointwiseNode, CompareNode)) and (
        isinstance(step.left, FrameIndex) or isinstance(step.right, FrameIndex)
    ):
      return True
    if isinstance(step, WhereNode) and (
        isinstance(step.x, FrameIndex) or isinstance(step.y, FrameIndex)
    ):
      return True
    if isinstance(step, DigitizeNode) and isinstance(step.thresh, FrameIndex):
      return True
  return False


def generate_cuda(outputs: dict[str, Node]) -> str:
  output_nodes = list(outputs.values())
  output_set = set(output_nodes)
  inputs, states, steps = get_order(output_nodes)

  for out_name, node in outputs.items():
    node.var_name = out_name

  const_map = _collect_constants(steps)
  weights_map = _collect_gaussian_weights(steps)
  warp_tables, warp_node_to_var = _collect_warp_matrices(steps)
  needs_frame_idx = _uses_frame_index(steps)

  img_w = inputs[0].width if inputs else 640
  img_h = inputs[0].height if inputs else 480

  params = [f"const float* {inp.var_name}" for inp in inputs]
  for wvar, _ in warp_tables.values():
    params.append(f"const int* {wvar}")
  params += [f"float* {out_name}" for out_name in outputs.keys()]

  lines = [
      f"#define IMG_WIDTH {img_w}",
      f"#define IMG_HEIGHT {img_h}",
      '#include "src/kernels.cuh"',
      "#include <cstdio>",
      "#include <fstream>",
      "#include <iostream>",
      "#include <string>",
      "#include <vector>",
      "",
      f'extern "C" void run_pipeline({", ".join(params)}) {{',
      "    Workspace ws;",
      "    ws.allocate();",
      "",
  ]

  temp_buffers: list[str] = []
  frame_idx_var = _fresh_var("d_frame_idx")

  if needs_frame_idx:
    lines.append(f"    float* {frame_idx_var};")
    lines.append(f"    cudaMalloc(&{frame_idx_var}, sizeof(float));")
    temp_buffers.append(frame_idx_var)
    lines.append("")

  # 1. Upload literal scalar constants to device
  for val, cname in const_map.items():
    lines.append(f"    float h_{cname} = {val}f;")
    lines.append(f"    float* {cname};")
    lines.append(f"    cudaMalloc(&{cname}, sizeof(float));")
    lines.append(
        f"    cudaMemcpy({cname}, &h_{cname}, sizeof(float),"
        " cudaMemcpyHostToDevice);"
    )
    temp_buffers.append(cname)
  if const_map:
    lines.append("")

  # 2. Upload precomputed 1D Gaussian filter tap tables
  for (sigma, order), (wname, taps_list) in weights_map.items():
    c_vals = ", ".join(f"{v:.8f}f" for v in taps_list)
    n_taps = len(taps_list)
    lines.append(f"    const float h_{wname}[{n_taps}] = {{{c_vals}}};")
    lines.append(f"    float* {wname};")
    lines.append(f"    cudaMalloc(&{wname}, {n_taps} * sizeof(float));")
    lines.append(
        f"    cudaMemcpy({wname}, h_{wname}, {n_taps} * sizeof(float),"
        " cudaMemcpyHostToDevice);"
    )
    temp_buffers.append(wname)
  if weights_map:
    lines.append("")

  # 3. Allocate and initialize persistent StateNodes
  for st in states:
    if st not in output_set:
      lines.append(f"    float* {st.var_name};")
      lines.append(
          f"    cudaMalloc(&{st.var_name}, {st.width * st.height} *"
          " sizeof(float));"
      )
      temp_buffers.append(st.var_name)
    lines.append(f"    fill({st.var_name}, {st.init_value}f);")
  if states:
    lines.append("")

  # 4. Allocate intermediate buffers
  for step in steps:
    if isinstance(step, StateAssignNode):
      continue
    if step not in output_set:
      elems_per_frame = 1 if step.is_scalar else (step.width * step.height)
      total_elems = step.max_frames * elems_per_frame
      lines.append(f"    float* {step.var_name};")
      lines.append(
          f"    cudaMalloc(&{step.var_name}, {total_elems} * sizeof(float));"
      )
      temp_buffers.append(step.var_name)
  lines.append("")

  # 5. Group consecutive steps sharing (start_frame, end_frame) safely
  bound_vars: dict[tuple[Node, int], str] = {}

  def ensure_bound_downloaded(bound: FrameBound) -> str:
    if isinstance(bound, int):
      return str(bound)
    key = (
        (bound.node, bound.frame_idx)
        if isinstance(bound, ScalarIndex)
        else (bound, 0)
    )
    if key not in bound_vars:
      node, f_idx = key
      h_float = _fresh_var("h_bound_f")
      h_int = _fresh_var("h_bound")
      lines.append(f"    float {h_float} = 0.0f;")
      lines.append(
          f"    cudaMemcpy(&{h_float}, {node.var_name} + {f_idx},"
          " sizeof(float), cudaMemcpyDeviceToHost);"
      )
      lines.append(f"    int {h_int} = static_cast<int>({h_float});")
      bound_vars[key] = h_int
    return bound_vars[key]

  grouped_steps = []
  for _, grp in itertools.groupby(
      steps, key=lambda s: (_bound_key(s.start_frame), _bound_key(s.end_frame))
  ):
    step_list = list(grp)
    grouped_steps.append(
        (step_list[0].start_frame, step_list[0].end_frame, step_list)
    )

  for start_f, end_f, group in grouped_steps:
    c_start = ensure_bound_downloaded(start_f)
    c_end = ensure_bound_downloaded(end_f)
    lines.append(f"    for (int f = {c_start}; f < {c_end}; ++f) {{")
    if needs_frame_idx:
      lines.append("        float h_f = static_cast<float>(f);")
      lines.append(
          f"        cudaMemcpy({frame_idx_var}, &h_f, sizeof(float),"
          " cudaMemcpyHostToDevice);"
      )

    for step in group:
      frame_elems = step.width * step.height
      dst_stride = 1 if step.is_scalar else frame_elems
      dst_ptr = f"{step.var_name} + (f - ({c_start})) * {dst_stride}"

      if isinstance(step, StateAssignNode):
        val_elems = step.value.width * step.value.height
        val_ptr = _operand_expr(
            step.value, val_elems, const_map, bound_vars, frame_idx_var
        )
        lines.append(
            f"        cudaMemcpy({step.target.var_name}, {val_ptr},"
            f" {frame_elems} * sizeof(float), cudaMemcpyDeviceToDevice);"
        )

      elif isinstance(step, FillNode):
        lines.append(f"        fill({dst_ptr}, {step.value}f);")

      elif isinstance(step, WarpNode):
        src_ptr = _operand_expr(
            step.source, frame_elems, const_map, bound_vars, frame_idx_var
        )
        wvar = warp_node_to_var[step]
        lines.append(
            f"        warp_kernel<<<PIXEL_BLOCKS, BLOCK>>>({src_ptr},"
            f" {wvar}, {dst_ptr});"
        )

      elif isinstance(step, GaussianLaplaceNode):
        src_ptr = _operand_expr(
            step.source, frame_elems, const_map, bound_vars, frame_idx_var
        )
        w0_name, w0_taps = weights_map[(float(step.sigma), 0)]
        w2_name, _ = weights_map[(float(step.sigma), 2)]
        lines.append(
            f"        gaussian_laplace({src_ptr}, {w0_name}, {w2_name},"
            f" {len(w0_taps)}, ws, {dst_ptr});"
        )

      elif isinstance(step, GaussianGradientMagnitudeNode):
        src_ptr = _operand_expr(
            step.source, frame_elems, const_map, bound_vars, frame_idx_var
        )
        w0_name, w0_taps = weights_map[(float(step.sigma), 0)]
        w1_name, _ = weights_map[(float(step.sigma), 1)]
        lines.append(
            f"        gaussian_gradient_magnitude({src_ptr}, {w0_name},"
            f" {w1_name}, {len(w0_taps)}, ws, {dst_ptr});"
        )

      elif isinstance(step, ThresholdNode):
        src_elems = step.source.width * step.source.height
        src_ptr = _operand_expr(
            step.source, src_elems, const_map, bound_vars, frame_idx_var
        )
        lines.append(f"        otsu_threshold({src_ptr}, ws, {dst_ptr});")

      elif isinstance(step, ReduceNode):
        src_elems = step.source.width * step.source.height
        src_ptr = _operand_expr(
            step.source, src_elems, const_map, bound_vars, frame_idx_var
        )
        idx = 0 if step.op == "min" else 1
        lines.append(
            f"        minmax({src_ptr}, nullptr, ws, ws.otsu_minmax, nullptr);"
        )
        lines.append(
            f"        cudaMemcpy({dst_ptr}, ws.otsu_minmax + {idx},"
            " sizeof(float), cudaMemcpyDeviceToDevice);"
        )

      elif isinstance(step, LabelNode):
        src_elems = step.source.width * step.source.height
        src_ptr = _operand_expr(
            step.source, src_elems, const_map, bound_vars, frame_idx_var
        )
        lines.append(
            f"        float_to_int_mask_kernel<<<PIXEL_BLOCKS, BLOCK>>>({src_ptr},"
            " ws.labels);"
        )
        lines.append("        label(ws.labels, ws, ws.part_cnt);")
        lines.append(
            f"        int_to_float_scalar_kernel<<<1, 1>>>(ws.part_cnt, {dst_ptr});"
        )

      elif isinstance(step, PointwiseNode):
        a_expr = _operand_expr(
            step.left, frame_elems, const_map, bound_vars, frame_idx_var
        )
        b_expr = _operand_expr(
            step.right, frame_elems, const_map, bound_vars, frame_idx_var
        )
        sa, sb = _operand_stride(step.left), _operand_stride(step.right)
        lines.append(
            f"        pointwise_kernel<<<PIXEL_BLOCKS, BLOCK>>>({a_expr}, {sa},"
            f" {b_expr}, {sb}, {dst_ptr}, {_OP_ENUM[step.op]});"
        )

      elif isinstance(step, CompareNode):
        a_expr = _operand_expr(
            step.left, frame_elems, const_map, bound_vars, frame_idx_var
        )
        b_expr = _operand_expr(
            step.right, frame_elems, const_map, bound_vars, frame_idx_var
        )
        sa, sb = _operand_stride(step.left), _operand_stride(step.right)
        lines.append(
            f"        compare_kernel<<<PIXEL_BLOCKS, BLOCK>>>({a_expr}, {sa},"
            f" {b_expr}, {sb}, {dst_ptr}, {_CMP_ENUM[step.op]});"
        )

      elif isinstance(step, WhereNode):
        cond_ptr = _operand_expr(
            step.cond, frame_elems, const_map, bound_vars, frame_idx_var
        )
        x_expr = _operand_expr(
            step.x, frame_elems, const_map, bound_vars, frame_idx_var
        )
        y_expr = _operand_expr(
            step.y, frame_elems, const_map, bound_vars, frame_idx_var
        )
        sx, sy = _operand_stride(step.x), _operand_stride(step.y)
        lines.append(
            f"        where_kernel<<<PIXEL_BLOCKS, BLOCK>>>({cond_ptr},"
            f" {x_expr}, {sx}, {y_expr}, {sy}, {dst_ptr});"
        )

      elif isinstance(step, DigitizeNode):
        src_ptr = _operand_expr(
            step.source, frame_elems, const_map, bound_vars, frame_idx_var
        )
        thresh_expr = _operand_expr(
            step.thresh, frame_elems, const_map, bound_vars, frame_idx_var
        )
        lines.append(
            f"        digitize_kernel<<<PIXEL_BLOCKS, BLOCK>>>({src_ptr},"
            f" {thresh_expr}, {dst_ptr});"
        )

    lines.append("    }\n")

  for buf in temp_buffers:
    lines.append(f"    cudaFree({buf});")
  lines.append("    ws.free();")
  lines.append("}")

  # 6. Generate standalone main() with file I/O, GPU warp build, and timing
  lines.extend([
      "",
      (
          "static void load_txt(const std::string& path, std::vector<float>&"
          " buf) {"
      ),
      
      "    std::ifstream in(path);",
      "    if (!in) {",
      (
          '        std::cerr << "Failed to open input file: " << path <<'
          ' "\\n";'
      ),
      "        std::exit(1);",
      "    }",
      "    for (size_t i = 0; i < buf.size() && (in >> buf[i]); ++i) {}",
      "}",
      "",
      (
          "static void save_txt(const std::string& path, const"
          " std::vector<float>& buf, int width, int height) {"
      ),
      "    std::ofstream out(path);",
      "    if (!out) {",
      (
          '        std::cerr << "Failed to open output file: " << path <<'
          ' "\\n";'
      ),
      "        std::exit(1);",
      "    }",
      "    size_t frame_elems = static_cast<size_t>(width) * height;",
      "    for (size_t i = 0; i < buf.size(); ++i) {",
      "        out << buf[i];",
      "        if ((i + 1) % width == 0) {",
      '            out << "\\n";',
      (
          "            if (frame_elems > 1 && (i + 1) % frame_elems == 0 &&"
          " (i + 1) < buf.size()) {"
      ),
      '                out << "\\n";',
      "            }",
      "        } else {",
      '            out << " ";',
      "        }",
      "    }",
      "}",
      "",
            "static void load_bin(const std::string& path, std::vector<float>& buf) {",
      "    std::ifstream in(path, std::ios::binary);",
      "    if (!in) {",
      '        std::cerr << "Failed to open binary input file: " << path << "\\n";',
      "        std::exit(1);",
      "    }",
      "    in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(float));",
      "}",
      "int main() {",
  ])
  call_args = []

  for inp in inputs:
    total_elems = inp.total_frames * inp.width * inp.height
    if inp.path:
      lines.append(
          f"    std::vector<float> h_{inp.var_name}({total_elems}, 0.0f);"
      )
      loader = "load_bin" if inp.path.endswith(".bin") else "load_txt"
      lines.append(f'    {loader}("{inp.path}", h_{inp.var_name});')
    else:
      lines.append(
          f"    std::vector<float> h_{inp.var_name}({total_elems}, 2.0f);"
      )
    lines.append(f"    float* d_{inp.var_name};")
    lines.append(
        f"    cudaMalloc(&d_{inp.var_name}, {total_elems} * sizeof(float));"
    )
    lines.append(
        f"    cudaMemcpy(d_{inp.var_name}, h_{inp.var_name}.data(),"
        f" {total_elems} * sizeof(float), cudaMemcpyHostToDevice);"
    )
    call_args.append(f"d_{inp.var_name}")
    lines.append("")

  if warp_tables:
    lines.extend([
        "    int64_t* d_y_trans;",
        "    int64_t* d_x_trans;",
        "    float* d_inv_m;",
        "    cudaMalloc(&d_y_trans, FRAME_SIZE * sizeof(int64_t));",
        "    cudaMalloc(&d_x_trans, FRAME_SIZE * sizeof(int64_t));",
        "    cudaMalloc(&d_inv_m, 9 * sizeof(float));",
        "",
    ])

    for wvar, inv_flat in warp_tables.values():
      c_inv = ", ".join(f"{v:.8f}f" for v in inv_flat)
      lines.extend([
          f"    const float h_inv_{wvar}[9] = {{{c_inv}}};",
          (
              f"    cudaMemcpy(d_inv_m, h_inv_{wvar}, 9 * sizeof(float),"
              " cudaMemcpyHostToDevice);"
          ),
          f"    int* d_{wvar};",
          f"    cudaMalloc(&d_{wvar}, FRAME_SIZE * sizeof(int));",
          (
              "    perspective_coords_kernel<<<PIXEL_BLOCKS, BLOCK>>>(d_inv_m,"
              " d_y_trans, d_x_trans);"
          ),
          (
              "    build_warp_kernel<<<PIXEL_BLOCKS, BLOCK>>>(d_y_trans,"
              f" d_x_trans, d_{wvar});"
          ),
          "",
      ])
      call_args.append(f"d_{wvar}")

    lines.extend([
        "    cudaFree(d_y_trans);",
        "    cudaFree(d_x_trans);",
        "    cudaFree(d_inv_m);",
        "",
    ])

  for out_name, out_node in outputs.items():
    elems_per_frame = (
        1 if out_node.is_scalar else (out_node.width * out_node.height)
    )
    total_elems = out_node.max_frames * elems_per_frame
    lines.append(f"    std::vector<float> h_{out_name}({total_elems}, 0.0f);")
    lines.append(f"    float* d_{out_name};")
    lines.append(
        f"    cudaMalloc(&d_{out_name}, {total_elems} * sizeof(float));"
    )
    lines.append(
        f"    cudaMemset(d_{out_name}, 0, {total_elems} * sizeof(float));"
    )
    call_args.append(f"d_{out_name}")
    lines.append("")

  lines.extend([
      "    cudaEvent_t start, stop;",
      "    cudaEventCreate(&start);",
      "    cudaEventCreate(&stop);",
      "",
      "    cudaEventRecord(start);",
      f'    run_pipeline({", ".join(call_args)});',
      "    cudaEventRecord(stop);",
      "    cudaEventSynchronize(stop);",
      "",
      "    float elapsed_ms = 0.0f;",
      "    cudaEventElapsedTime(&elapsed_ms, start, stop);",
      "    cudaEventDestroy(start);",
      "    cudaEventDestroy(stop);",
      "",
  ])

  for out_name, out_node in outputs.items():
    elems_per_frame = (
        1 if out_node.is_scalar else (out_node.width * out_node.height)
    )
    total_elems = out_node.max_frames * elems_per_frame
    lines.append(
        f"    cudaMemcpy(h_{out_name}.data(), d_{out_name}, {total_elems} *"
        " sizeof(float), cudaMemcpyDeviceToHost);"
    )
    lines.append(
        f'    save_txt("{out_name}.txt", h_{out_name}, {out_node.width},'
        f" {out_node.height});"
    )
    lines.append(
        f'    printf("Saved {out_name}.txt (first value: %f)\\n",'
        f" h_{out_name}[0]);"
    )
    lines.append(f"    cudaFree(d_{out_name});")

  for wvar, _ in warp_tables.values():
    lines.append(f"    cudaFree(d_{wvar});")

  for inp in inputs:
    lines.append(f"    cudaFree(d_{inp.var_name});")

  lines.append(
      '    printf("run_pipeline GPU time: %.3f ms\\n", elapsed_ms);'
  )
  lines.append("    return 0;\n}")
  return "\n".join(lines)
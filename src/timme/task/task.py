"""Base training task abstraction.

This module provides the base TrainingTask class that encapsulates a complete
forward pass including loss computation. Tasks return a dictionary with loss
components and outputs for logging.
"""

import logging
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from timm.utils.model import get_state_dict, unwrap_model
from timm.utils.model_ema import ModelEmaV3

from timme.arch import ImageEncoder, clean_state_dict

from .eval_task import EvalTask


_logger = logging.getLogger(__name__)


def _cast_block_buffers(block: nn.Module, dtype: torch.dtype) -> None:
    """Match derived buffers such as EVA's fixed K bias to FSDP2 compute, leaving running stats alone."""
    for module in block.modules():
        for name, buf in module.named_buffers(recurse=False):
            if name in module._non_persistent_buffers_set and buf.is_floating_point():
                setattr(module, name, buf.to(dtype))


class _TaskEma(ModelEmaV3):
    """Run timm's EMA (including BF16 stochastic rounding) on matching local shards."""

    def _lerp_all_(self, ema_values: List[torch.Tensor], model_values: List[torch.Tensor], weight: float) -> None:
        if hasattr(self.module, 'unshard'):
            ema_values = [v.to_local() if hasattr(v, 'to_local') else v for v in ema_values]
            model_values = [v.to_local() if hasattr(v, 'to_local') else v for v in model_values]
        super()._lerp_all_(ema_values, model_values, weight)


class TrainingTask(nn.Module):
    """Base class for training tasks.

    A training task encapsulates a complete forward pass including loss computation.
    Tasks return a dictionary containing the training loss and other components for logging.

    The returned dictionary must contain:
        - 'loss': The training loss for backward pass (required)
        - 'output': Model output/logits for metric computation (recommended)
        - Other task-specific loss components for logging (optional)

    Args:
        device: Device for task tensors/buffers (defaults to cpu)
        dtype: Dtype for task tensors/buffers (defaults to torch default)
        verbose: Enable info logging

    Example:
        >>> task = SomeTask(model, criterion, device=torch.device('cuda'))
        >>>
        >>> # Prepare for distributed training (if needed)
        >>> if distributed:
        >>>     task.prepare_distributed(device_ids=[local_rank])
        >>>
        >>> # Training loop
        >>> result = task(input, target)
        >>> result['loss'].backward()
    """

    def __init__(
            self,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            verbose: bool = True,
    ):
        super().__init__()
        self.device = device if device is not None else torch.device('cpu')
        self.dtype = dtype if dtype is not None else torch.get_default_dtype()
        self.verbose = verbose
        self.fsdp_enabled = False
        self._fsdp_param_dtype = None

    def _apply(self, fn, *args, **kwargs):
        """Keep self.device and self.dtype in sync with any module conversion.

        Covers .to(), .half(), .cuda() etc. and conversions applied via a parent module.
        """
        dummy = fn(torch.empty(0, device=self.device, dtype=self.dtype))
        result = super()._apply(fn, *args, **kwargs)  # pass through, no `recurse` arg in older PyTorch
        self.device = dummy.device
        self.dtype = dummy.dtype
        return result

    def prepare_distributed(
            self,
            device_ids: Optional[list] = None,
            **ddp_kwargs,
    ) -> 'TrainingTask':
        """Prepare task for distributed training.

        This method wraps trainable components in DistributedDataParallel (DDP)
        while leaving non-trainable components (like frozen teacher models) unwrapped.

        Should be called after task initialization but before training loop.

        Args:
            device_ids: List of device IDs for DDP (e.g., [local_rank])
            **ddp_kwargs: Additional arguments passed to DistributedDataParallel

        Returns:
            self (for method chaining)

        Example:
            >>> task = LogitDistillationTask(student, teacher, criterion)
            >>> task.compile()
            >>> task.prepare_distributed(device_ids=[args.local_rank])
        """
        trainable_module = self.get_trainable_module()
        if trainable_module is not None and trainable_module is not self:
            from torch.nn.parallel import DistributedDataParallel as DDP

            self.trainable_module = DDP(trainable_module, device_ids=device_ids, **ddp_kwargs)
        return self

    def _parallel_roots(self) -> Iterator[nn.Module]:
        yield self.get_trainable_module()
        if self.has_ema():
            yield self.get_trainable_module(ema=True).module

    @staticmethod
    def _get_fsdp_shard_modules(model: nn.Module) -> List[nn.Module]:
        """Use the same encoder blocks for compilation and sharding, leaving task heads at the root."""
        return [
            block for encoder in model.modules() if isinstance(encoder, ImageEncoder)
            for block in getattr(encoder, 'blocks', ())
        ]

    def compile_blocks(self, **compile_kwargs) -> None:
        """Compile blocks in place, keeping checkpoint replay and distributed hooks outside the graph."""
        compile_kwargs.setdefault('dynamic', False)
        compile_kwargs.setdefault('fullgraph', True)
        for model in self._parallel_roots():
            blocks = self._get_fsdp_shard_modules(model)
            if not blocks:
                raise ValueError("Compile strategy 'blocks' requires an encoder with blocks.")
            for block in blocks:
                block.compile(**compile_kwargs)
            if self.verbose:
                _logger.info(f'Compiled {len(blocks)} encoder blocks.')

    def prepare_fsdp(
            self,
            compile_kwargs: Optional[Dict[str, Any]] = None,
            param_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Compile then shard encoder blocks and root, with matching student and EMA layouts."""
        try:
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        except ImportError as exc:
            raise RuntimeError('FSDP2 requires torch.distributed.fsdp.fully_shard.') from exc

        if compile_kwargs is not None:
            self.compile_blocks(**compile_kwargs)
        policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32 if param_dtype else None)
        for model in self._parallel_roots():
            # Unlike DDP, fully_shard takes each rank's local slice of the initial weights.
            for tensor in model.state_dict().values():
                torch.distributed.broadcast(tensor, src=0)
            blocks = self._get_fsdp_shard_modules(model)
            for block in blocks:
                if param_dtype is not None:
                    _cast_block_buffers(block, param_dtype)
                fully_shard(block, mp_policy=policy)
            fully_shard(model, mp_policy=policy, reshard_after_forward=model is not self.trainable_module)
            if self.verbose:
                _logger.info(f'FSDP2 sharded {len(blocks)} blocks and root with {policy}.')

        self.fsdp_enabled = True
        self._fsdp_param_dtype = param_dtype

    @contextmanager
    def evaluation(self, use_ema: bool = True) -> Iterator[Tuple[EvalTask, Optional[torch.dtype]]]:
        """Yield the eval task and any input dtype override for the duration of validation.

        Feature extraction can bypass the trainable root's forward. Gather its parameters here and
        restore the shards before checkpointing. Encoder blocks still gather one at a time.
        """
        ema = use_ema and self.has_ema()
        eval_task = self.get_eval_task(use_ema=ema)
        dtype = self.get_trainable_module(ema=True).dtype if ema else None
        if not self.fsdp_enabled:
            yield eval_task, dtype
            return

        root = unwrap_model(self.get_trainable_module(ema=ema))
        root.unshard()
        try:
            yield eval_task, self._fsdp_param_dtype or dtype
        finally:
            root.reshard()

    def _maybe_disable_ddp_dynamo_optimizer(self, module: Optional[nn.Module] = None) -> bool:
        """Disable Dynamo's DDP optimizer for DDP + activation checkpointing.

        PyTorch 2.9 and 2.11 can fail in this combination. Keep this close to
        compile() so programmatic task use gets the same protection as apps.
        """
        module = module if module is not None else self.get_trainable_module()
        try:
            from torch.nn.parallel import DistributedDataParallel as DDP
        except ImportError:
            return False
        if not isinstance(module, DDP):
            return False

        raw_module = unwrap_model(module)
        uses_grad_checkpointing = any(
            bool(getattr(m, 'grad_checkpointing', False))
            for m in raw_module.modules()
        )
        if not uses_grad_checkpointing:
            return False

        try:
            import torch._dynamo as dynamo
        except ImportError:
            return False
        if not hasattr(dynamo.config, 'optimize_ddp') or not dynamo.config.optimize_ddp:
            return False

        dynamo.config.optimize_ddp = False
        if self.verbose:
            _logger.info(
                'Disabled Dynamo DDP optimizer for torch.compile + DDP + grad checkpointing.'
            )
        return True

    def compile(
            self,
            backend: str = 'inductor',
            mode: Optional[str] = None,
            **compile_kwargs,
    ) -> Optional[nn.Module]:
        """Compile hot task components in their current wrapper state.

        Subclasses should compile the train/eval modules that do the tensor
        work, not the outer task wrapper. The return value is the eval-facing
        compiled module/callable used by validation and checkpoint export.
        """
        trainable_module = self.get_trainable_module()
        if trainable_module is None or trainable_module is self:
            return None
        self._maybe_disable_ddp_dynamo_optimizer(trainable_module)
        self.trainable_module = torch.compile(
            trainable_module,
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        self.eval_model = self.trainable_module
        return self.trainable_module

    def get_trainable_module(
            self,
            ema: bool = False,
            use_ema: Optional[bool] = None,
    ) -> Optional[nn.Module]:
        """Return the module that owns trainable parameters."""
        if use_ema is not None:
            ema = use_ema and self.has_ema()
        if ema:
            return getattr(self, 'trainable_module_ema', None)
        return getattr(self, 'trainable_module', self)

    def setup_ema(
            self,
            decay: float = 0.9999,
            use_warmup: bool = False,
            warmup: Optional[bool] = None,
            device: Optional[torch.device] = None,
            **kwargs,
    ) -> nn.Module:
        """Create an EMA copy of the trainable module."""
        if warmup is not None:
            use_warmup = warmup
        self.trainable_module_ema = _TaskEma(
            self.get_trainable_module(),
            decay=decay,
            use_warmup=use_warmup,
            device=device,
            **kwargs,
        )
        return self.trainable_module_ema

    def has_ema(self) -> bool:
        """Return whether this task has an EMA trainable module."""
        return self.get_trainable_module(ema=True) is not None

    def compile_ema(
            self,
            backend: str = 'inductor',
            mode: Optional[str] = None,
            **compile_kwargs,
    ) -> Optional[nn.Module]:
        """Compile the EMA eval model if one has been created."""
        if not self.has_ema():
            return None
        self.eval_model_ema = torch.compile(
            self.get_eval_model(ema=True),
            backend=backend,
            mode=mode,
            **compile_kwargs,
        )
        return self.eval_model_ema

    def update_ema(self, step: Optional[int] = None) -> None:
        """Update EMA state from the current trainable module."""
        if self.has_ema():
            self.get_trainable_module(ema=True).update(unwrap_model(self.get_trainable_module()), step=step)

    def get_clip_parameters(self, exclude_head: bool = False):
        """Return parameters to use for gradient clipping."""
        trainable_module = self.get_trainable_module()
        if exclude_head:
            return [p for p in trainable_module.parameters()][:-2]
        return trainable_module.parameters()

    def get_eval_model(self, module: Optional[nn.Module] = None, ema: bool = False) -> Optional[nn.Module]:
        """Return the eval model/callable used for validation.

        Checkpoint state_dict handling uses unwrap_model separately so DDP and
        compiled wrappers do not leak into saved keys.
        """
        if module is None:
            eval_attr = 'eval_model_ema' if ema else 'eval_model'
            if hasattr(self, eval_attr):
                return getattr(self, eval_attr)
            module = self.get_trainable_module(ema=ema)
        return module

    def get_task_state(self, module: Optional[nn.Module] = None, ema: bool = False) -> Dict[str, Any]:
        """Return task-owned state outside the eval model state_dict."""
        return {}

    def load_task_state(
            self,
            state: Optional[Dict[str, Any]],
            strict: bool = True,
            module: Optional[nn.Module] = None,
            ema: bool = False,
    ) -> None:
        """Load task-owned state outside the eval model state_dict."""
        return None

    def _module_state_dict(self, module: nn.Module, unwrap_fn=unwrap_model) -> Dict[str, Any]:
        if not self.fsdp_enabled:
            return get_state_dict(module, unwrap_fn)
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        return get_model_state_dict(unwrap_fn(module), options=options)

    def _load_module_state_dict(self, module: nn.Module, state: Dict[str, Any], strict: bool) -> None:
        if not self.fsdp_enabled:
            module.load_state_dict(state, strict=strict)
            return
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

        options = StateDictOptions(full_state_dict=True, strict=strict)
        set_model_state_dict(module, state, options=options)

    def get_checkpoint_state(
            self,
            ema: bool = False,
            unwrap_fn=unwrap_model,
    ) -> Dict[str, Any]:
        """Return checkpoint state entries owned by this task."""
        eval_model = self.get_eval_model(ema=ema)
        if eval_model is None:
            return {}

        model_key = 'state_dict_ema' if ema else 'state_dict'
        task_key = 'task_state_ema' if ema else 'task_state'
        task_state = self.get_task_state(ema=ema)

        state = {model_key: clean_state_dict(self._module_state_dict(eval_model, unwrap_fn))}
        if task_state:
            state[task_key] = task_state
        return state

    def load_checkpoint_state(
            self,
            state_dict: Dict[str, Any],
            task_state: Optional[Dict[str, Any]] = None,
            ema: bool = False,
            strict: bool = True,
    ) -> None:
        """Load model and task-owned checkpoint entries."""
        eval_model = self.get_eval_model(ema=ema)
        if eval_model is None:
            if ema:
                raise RuntimeError("Cannot load EMA checkpoint state before setup_ema().")
            raise RuntimeError("Cannot load checkpoint state without an eval model.")
        self._load_module_state_dict(unwrap_model(eval_model), clean_state_dict(state_dict), strict)
        self.load_task_state(task_state, strict=strict, ema=ema)

    @contextmanager
    def _fsdp_no_sync(self, module: nn.Module) -> Iterator[None]:
        module.set_requires_gradient_sync(False)
        try:
            yield
        finally:
            module.set_requires_gradient_sync(True)

    def no_sync(self):
        """Return a no-sync context for gradient accumulation.

        Defer gradient reduction until the last microbatch for both DDP and FSDP2.
        Non-distributed tasks use a no-op context.
        """
        module = self.get_trainable_module()
        if self.fsdp_enabled:
            return self._fsdp_no_sync(module)
        if module is not None and module is not self and hasattr(module, 'no_sync'):
            return module.no_sync()
        return nullcontext()

    def forward(
            self,
            input: torch.Tensor,
            target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Perform forward pass and compute loss.

        Args:
            input: Input tensor [B, C, H, W]
            target: Target labels [B]

        Returns:
            Dictionary with at least 'loss' key containing the training loss
        """
        raise NotImplementedError

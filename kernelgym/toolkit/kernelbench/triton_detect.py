import copy
import hashlib
import torch
import threading
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

from torch.utils._python_dispatch import TorchDispatchMode

def _call_inference_no_grad(run: Callable, *args, **kwargs):
    # 避免梯度与 Autocast 干扰检测
    with torch.inference_mode():
        return run(*args, **kwargs)


def _call_inference_with_grad(run: Callable, *args, **kwargs):
    # 避免梯度与 Autocast 干扰检测
    # with torch.inference_mode() is not enough, because torch.compile will check grad
    # avoid some tricky issues like grad check in torch.compile
    with torch.enable_grad():
        return run(*args, **kwargs)


def _call_inference(run: Callable, *args, **kwargs):
    """向后兼容：默认使用 no-grad 行为。"""
    return _call_inference_no_grad(run, *args, **kwargs)

def _resolve_triton_jitfunction():
    """尝试获取 Triton 的 JITFunction 类型；失败时返回 None。"""
    try:
        from triton.runtime.jit import JITFunction  # type: ignore
        return JITFunction
    except Exception:
        return None

def _resolve_triton_autotunedkernel():
    try:
        from triton.runtime.autotuner import AutotunedKernel  # type: ignore
        return AutotunedKernel
    except Exception:
        return None

def _resolve_triton_autotuner():
    """尝试获取 Triton 的 Autotuner 类，用于 @triton.autotune 装饰器包装对象。"""
    for mod_path, name in [
        ("triton.autotune", "Autotuner"),
        ("triton.runtime.autotuner", "Autotuner"),
    ]:
        try:
            m = __import__(mod_path, fromlist=[name])
            obj = getattr(m, name, None)
            if obj is not None:
                return obj
        except Exception:
            continue
    return None

def _resolve_triton_cudakernel():
    # 不同版本路径可能变化，这里尽量多尝试
    for mod_path, name in [
        ("triton.runtime.driver", "CUDAKernel"),
        ("triton.backends.nvidia.driver", "CUDAKernel"),
        ("triton.backends.cuda.driver", "CUDAKernel"),
        ("triton.runtime.code_cache", "CUDAKernel"),
    ]:
        try:
            m = __import__(mod_path, fromlist=[name])
            return getattr(m, name, None)
        except Exception:
            continue
    return None

def _resolve_triton_backend_kernels(candidates):
    """同时解析多个后端内核类，返回找到的类列表。"""
    found = []
    for mod_path, name in candidates:
        try:
            m = __import__(mod_path, fromlist=[name])
            cls = getattr(m, name, None)
            if cls is not None:
                found.append(cls)
        except Exception:
            continue
    return found

def _get_kernel_name(obj: Any, _depth: int = 0) -> str:
    # 多策略解析 kernel 名称
    try:
        fn_obj = getattr(obj, "fn", None)
        if fn_obj is not None:
            name = getattr(fn_obj, "__name__", None) or getattr(fn_obj, "kernel_name", None)
            if name:
                return str(name)
    except Exception:
        pass
    if _depth < 2:
        try:
            kernel_obj = getattr(obj, "kernel", None)
            if kernel_obj is not None and kernel_obj is not obj:
                name = _get_kernel_name(kernel_obj, _depth + 1)
                if name and name != "unknown":
                    return str(name)
        except Exception:
            pass
    for attr in ("name", "kernel_name", "cache_key"):
        try:
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val:
                return val
        except Exception:
            pass
    try:
        return obj.__class__.__name__
    except Exception:
        return "unknown"


class TritonKernelLaunchHook:
    """上下文管理器：临时 Hook Triton 的可能入口以捕获 kernel 名称。"""

    def __init__(self):
        self._JITFunction = None
        self._AutotunedKernel = None
        self._Autotuner = None
        self._CUDAKernel = None
        self._CUDAKernel_classes = []
        self._HIPKernel_classes = []
        self._KernelInterface_classes = []
        self._Launcher_classes = []
        self._orig_methods: List[Tuple[Any, str, Any]] = []
        self._lock = threading.Lock()
        self.captured: List[str] = []
        self._enabled = False

    def _append_capture(self, name: str, grid: Any, fn_or_obj: Any):
        try:
            module = None
            filename = None
            try:
                module = getattr(fn_or_obj, "__module__", None)
            except Exception:
                pass
            try:
                code = getattr(fn_or_obj, "__code__", None)
                if code is not None:
                    filename = getattr(code, "co_filename", None)
            except Exception:
                pass
            info_extra = []
            if module:
                info_extra.append(f"module={module}")
            if filename:
                info_extra.append(f"file={filename}")
            extra = (" "+" ".join(info_extra)) if info_extra else ""
            with self._lock:
                self.captured.append(f"{name} grid={grid}{extra}")
        except Exception:
            # 兜底，至少记录名称和 grid
            try:
                with self._lock:
                    self.captured.append(f"{name} grid={grid}")
            except Exception:
                pass

    def _patch_method(self, cls: Any, method_name: str, wrapper_factory: Callable[[Any], Callable]):
        try:
            orig = getattr(cls, method_name, None)
            if orig is None:
                return
            # 避免重复打补丁
            if getattr(orig, "_kb_patched", False):
                return
            wrapped = wrapper_factory(orig)
            setattr(wrapped, "_kb_patched", True)
            setattr(cls, method_name, wrapped)
            self._orig_methods.append((cls, method_name, orig))
        except Exception:
            pass

    def _get_grid_from_obj(self, obj: Any):
        for attr in ("grid", "launch_grid", "grid_fn", "launch_grid_fn"):
            try:
                val = getattr(obj, attr, None)
                if val is not None:
                    return val
            except Exception:
                continue
        return None

    def _wrap_call_with_grid(
        self,
        name_obj_getter: Optional[Callable[[Any], Any]] = None,
        grid_from_args: bool = False,
        grid_from_obj: bool = False,
    ):
        def _factory(orig):
            def _patched(obj, *args, **kwargs):
                try:
                    name_obj = name_obj_getter(obj) if name_obj_getter else obj
                    name = _get_kernel_name(name_obj)
                    grid = kwargs.get("grid", None)
                    if grid is None and grid_from_obj:
                        grid = self._get_grid_from_obj(obj)
                    if grid is None and grid_from_args and len(args) >= 1:
                        grid = args[0]
                    self._append_capture(name, grid, name_obj)
                except Exception:
                    pass
                return orig(obj, *args, **kwargs)
            return _patched
        return _factory

    def _wrap_getitem(self, name_obj_getter: Optional[Callable[[Any], Any]] = None):
        def _factory(orig):
            def _patched(obj, grid):
                launcher = orig(obj, grid)
                name_obj = name_obj_getter(obj) if name_obj_getter else obj
                name = _get_kernel_name(name_obj)
                def _wrapper(*a, **k):
                    self._append_capture(name, grid, name_obj)
                    return launcher(*a, **k)
                setattr(_wrapper, "_kb_patched", True)
                return _wrapper
            return _patched
        return _factory

    def __enter__(self):
        self._JITFunction = _resolve_triton_jitfunction()
        self._AutotunedKernel = _resolve_triton_autotunedkernel()
        self._Autotuner = _resolve_triton_autotuner()
        self._CUDAKernel = _resolve_triton_cudakernel()
        # 同时解析多个后端类，尽量全覆盖
        self._CUDAKernel_classes = _resolve_triton_backend_kernels([
            ("triton.runtime.driver", "CUDAKernel"),
            ("triton.backends.nvidia.driver", "CUDAKernel"),
            ("triton.backends.cuda.driver", "CUDAKernel"),
            ("triton.runtime.code_cache", "CUDAKernel"),
        ])
        self._HIPKernel_classes = _resolve_triton_backend_kernels([
            ("triton.backends.amd.driver", "HIPKernel"),
            ("triton.backends.rocm.driver", "HIPKernel"),
        ])
        self._KernelInterface_classes = _resolve_triton_backend_kernels([
            ("triton.runtime.jit", "KernelInterface"),
            ("triton.runtime.jit", "Kernel"),
            ("triton.runtime.jit", "CompiledKernel"),
        ])
        self._Launcher_classes = _resolve_triton_backend_kernels([
            ("triton.runtime.launcher", "Launcher"),
            ("triton.runtime.launcher", "KernelLauncher"),
            ("triton.runtime.launcher", "KernelLauncherBase"),
        ])

        # 1) JITFunction 路径
        jf = self._JITFunction
        if jf is not None:
            # hook 旧版的 launch
            def wrap_launch(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(obj)
                    grid = kwargs.get("grid", None)
                    if grid is None and len(args) >= 1:
                        grid = args[0]
                    self._append_capture(name, grid, getattr(obj, "fn", obj))
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(jf, "launch", wrap_launch)
            self._patch_method(jf, "run", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))

            # 直接调用: kernel(..., grid=...)
            def wrap_call(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(obj)
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, getattr(obj, "fn", obj))
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(jf, "__call__", wrap_call)

            # 下标调用: kernel[grid](...)
            def wrap_getitem(orig):
                def _patched(obj, grid):
                    launcher = orig(obj, grid)
                    name = _get_kernel_name(obj)
                    def _wrapper(*a, **k):
                        self._append_capture(name, grid, getattr(obj, "fn", obj))
                        return launcher(*a, **k)
                    setattr(_wrapper, "_kb_patched", True)
                    return _wrapper
                return _patched
            self._patch_method(jf, "__getitem__", wrap_getitem)

        # 2) AutotunedKernel 可能直接作为装饰器返回对象
        ak = self._AutotunedKernel
        if ak is not None:
            def wrap_ak_call(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(getattr(obj, "fn", obj))
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, getattr(obj, "fn", obj))
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(ak, "__call__", wrap_ak_call)
            self._patch_method(ak, "run", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))
            self._patch_method(ak, "launch", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
                grid_from_args=True,
            ))

            def wrap_ak_getitem(orig):
                def _patched(obj, grid):
                    launcher = orig(obj, grid)
                    name = _get_kernel_name(getattr(obj, "fn", obj))
                    def _wrapper(*a, **k):
                        self._append_capture(name, grid, getattr(obj, "fn", obj))
                        return launcher(*a, **k)
                    setattr(_wrapper, "_kb_patched", True)
                    return _wrapper
                return _patched
            self._patch_method(ak, "__getitem__", wrap_ak_getitem)

        # 2.5) Autotuner 包装器（较新版本的 @triton.autotune）
        at = self._Autotuner
        if at is not None:
            def wrap_at_call(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(getattr(obj, "fn", obj))
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, getattr(obj, "fn", obj))
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(at, "__call__", wrap_at_call)
            self._patch_method(at, "run", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))
            self._patch_method(at, "launch", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
                grid_from_args=True,
            ))

            def wrap_at_getitem(orig):
                def _patched(obj, grid):
                    launcher = orig(obj, grid)
                    name = _get_kernel_name(getattr(obj, "fn", obj))
                    def _wrapper(*a, **k):
                        self._append_capture(name, grid, getattr(obj, "fn", obj))
                        return launcher(*a, **k)
                    setattr(_wrapper, "_kb_patched", True)
                    return _wrapper
                return _patched
            self._patch_method(at, "__getitem__", wrap_at_getitem)

        # 3) 低层 CUDAKernel（若存在）
        ck = self._CUDAKernel
        if ck is not None:
            def wrap_ck_call(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(obj)
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, obj)
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(ck, "__call__", wrap_ck_call)
            self._patch_method(ck, "run", self._wrap_call_with_grid())
            self._patch_method(ck, "launch", self._wrap_call_with_grid(
                grid_from_args=True,
            ))

        # 3.5) 多路径 CUDAKernel 类（尽量全覆盖）
        for ck_cls in self._CUDAKernel_classes:
            def wrap_ck_call_gen(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(obj)
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, obj)
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(ck_cls, "__call__", wrap_ck_call_gen)
            self._patch_method(ck_cls, "run", self._wrap_call_with_grid())
            self._patch_method(ck_cls, "launch", self._wrap_call_with_grid(
                grid_from_args=True,
            ))

        # 3.6) HIPKernel（AMD/ROCm 后端）
        for hk_cls in self._HIPKernel_classes:
            def wrap_hk_call_gen(orig):
                def _patched(obj, *args, **kwargs):
                    name = _get_kernel_name(obj)
                    grid = kwargs.get("grid", None)
                    self._append_capture(name, grid, obj)
                    return orig(obj, *args, **kwargs)
                return _patched
            self._patch_method(hk_cls, "__call__", wrap_hk_call_gen)
            self._patch_method(hk_cls, "run", self._wrap_call_with_grid())
            self._patch_method(hk_cls, "launch", self._wrap_call_with_grid(
                grid_from_args=True,
            ))

        # 4) KernelInterface/Kernel 等抽象类（覆盖可能的其他内核入口）
        for ki_cls in self._KernelInterface_classes:
            self._patch_method(ki_cls, "__call__", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))
            self._patch_method(ki_cls, "run", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))
            self._patch_method(ki_cls, "launch", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "fn", o),
                grid_from_args=True,
            ))
            self._patch_method(ki_cls, "__getitem__", self._wrap_getitem(
                name_obj_getter=lambda o: getattr(o, "fn", o),
            ))

        # 5) Launcher（若 grid 预先缓存，也能捕获）
        for launcher_cls in self._Launcher_classes:
            self._patch_method(launcher_cls, "__call__", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "kernel", o),
                grid_from_obj=True,
            ))
            self._patch_method(launcher_cls, "launch", self._wrap_call_with_grid(
                name_obj_getter=lambda o: getattr(o, "kernel", o),
                grid_from_obj=True,
            ))

        self._enabled = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._enabled:
            return
        # 恢复所有被打补丁的方法
        for cls, method_name, orig in reversed(self._orig_methods):
            try:
                setattr(cls, method_name, orig)
            except Exception:
                pass
        self._orig_methods.clear()
        self._enabled = False


def detect_triton_usage(
    fn_or_model: Union[Callable[..., Any], torch.nn.Module],
    *args: Any,
    warmup: int = 1,
    steps: int = 1,
    use_cuda: Optional[bool] = True,
    return_matches: bool = False,
    profile_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Union[bool, Tuple[bool, List[str]]]:
    """
    检测一次/多次前向调用中是否真正调用了 Triton kernel（通过 Hook Triton 的运行入口实现）。

    参数:
      - fn_or_model: 可调用对象，或 nn.Module。若为 nn.Module，内部会用 inference_mode() 调用其 forward。
      - *args, **kwargs: 传给可调用对象/模型 forward 的参数。
      - warmup: 预热次数（建议 >=1，用于触发 JIT/编译，避免只记录编译阶段）。
      - steps: 记录次数（建议 1-3）。
      - use_cuda: 是否在调用后同步 CUDA（只影响稳定性，不影响 Hook）。
      - return_matches: 是否返回捕获到的 Triton kernel 名称（附带 grid）。
      - profile_kwargs: 兼容旧接口，忽略。

    返回:
      - 若 return_matches=False: 返回 bool，指示是否检测到 Triton Kernel。
      - 若 return_matches=True: 返回 (bool, List[str])，第二项为捕获到的 kernel 描述去重列表（按字典序）。

    说明:
      - 仅能检测 Triton 自定义 kernel，不包含 ATen/cuBLAS/cuDNN 等内核名称。
    """
    def _run_detection(run_callable: Callable[..., Any]) -> Tuple[bool, List[str]]:
        # 预热，触发可能的 JIT/编译与缓存
        for _ in range(max(0, int(warmup))):
            _ = run_callable(*args, **kwargs)
            if (use_cuda is None and torch.cuda.is_available()) or (use_cuda is True):
                torch.cuda.synchronize()

        with TritonKernelLaunchHook() as hook:
            for _ in range(max(1, int(steps))):
                _ = run_callable(*args, **kwargs)
                if (use_cuda is None and torch.cuda.is_available()) or (use_cuda is True):
                    torch.cuda.synchronize()

        matched = sorted(set(hook.captured))
        used = len(matched) > 0
        return used, matched

    # 捕获 Triton kernel 启动
    try:
        import triton  # noqa: F401 仅用于确认 Triton 存在
    except Exception:
        return (False, []) if return_matches else False

    if isinstance(fn_or_model, torch.nn.Module):
        run_callable_no_grad = lambda *a, **k: _call_inference_no_grad(fn_or_model, *a, **k)
        run_callable_with_grad = lambda *a, **k: _call_inference_with_grad(fn_or_model, *a, **k)
    else:
        run_callable_no_grad = fn_or_model
        run_callable_with_grad = fn_or_model

    used_no_grad, matches_no_grad = _run_detection(run_callable_no_grad)
    used_with_grad, matches_with_grad = _run_detection(run_callable_with_grad)

    used = used_no_grad and used_with_grad
    all_matches = sorted(set(matches_no_grad) | set(matches_with_grad))

    if return_matches:
        return used, all_matches
    return used


def detect_triton_usage_for_module(
    model: torch.nn.Module,
    *inputs: Any,
    warmup: int = 1,
    steps: int = 1,
    use_cuda: Optional[bool] = None,
    return_matches: bool = False,
    profile_kwargs: Optional[Dict[str, Any]] = None,
    **forward_kwargs: Any,
) -> Union[bool, Tuple[bool, List[str]]]:
    """
    便捷封装：直接传入 nn.Module 与其 forward 的输入参数。
    """
    # model.eval()
    return detect_triton_usage(
        model, *inputs,
        warmup=warmup,
        steps=steps,
        use_cuda=use_cuda,
        return_matches=return_matches,
        profile_kwargs=profile_kwargs,
        **forward_kwargs,
    )


class TritonKernelAblationHook:
    """Temporarily turn Triton launch entry points into recorded no-ops."""

    def __init__(self, protected_storage_ptrs: Optional[set[int]] = None):
        self._orig_methods: List[Tuple[Any, str, Any]] = []
        self._patched: set[Tuple[int, str]] = set()
        self.captured: List[str] = []
        self.protected_storage_ptrs = set(protected_storage_ptrs or ())
        self.poisoned_tensor_count = 0

    def _poison_unprotected_tensors(self, value: Any) -> None:
        with torch.no_grad():
            for tensor in _iter_tensors(value):
                try:
                    storage_ptr = int(tensor.untyped_storage().data_ptr())
                    if not storage_ptr or storage_ptr in self.protected_storage_ptrs:
                        continue
                    if tensor.is_floating_point() or tensor.is_complex():
                        tensor.fill_(float("nan"))
                    elif tensor.dtype == torch.bool:
                        tensor.logical_not_()
                    else:
                        tensor.fill_(torch.iinfo(tensor.dtype).max)
                    self.poisoned_tensor_count += 1
                except Exception:
                    continue

    def _patch_method(self, cls: Any, method_name: str):
        if cls is None:
            return
        key = (id(cls), method_name)
        if key in self._patched:
            return
        try:
            orig = getattr(cls, method_name, None)
            if orig is None:
                return

            def _no_op(obj, *args, **kwargs):
                self.captured.append(_get_kernel_name(getattr(obj, "fn", obj)))
                self._poison_unprotected_tensors((args, kwargs))
                return None

            setattr(cls, method_name, _no_op)
            self._orig_methods.append((cls, method_name, orig))
            self._patched.add(key)
        except Exception:
            return

    def __enter__(self):
        classes = [
            _resolve_triton_jitfunction(),
            _resolve_triton_autotunedkernel(),
            _resolve_triton_autotuner(),
            _resolve_triton_cudakernel(),
        ]
        classes.extend(_resolve_triton_backend_kernels([
            ("triton.runtime.driver", "CUDAKernel"),
            ("triton.backends.nvidia.driver", "CUDAKernel"),
            ("triton.backends.cuda.driver", "CUDAKernel"),
            ("triton.runtime.code_cache", "CUDAKernel"),
            ("triton.backends.amd.driver", "HIPKernel"),
            ("triton.backends.rocm.driver", "HIPKernel"),
            ("triton.runtime.jit", "KernelInterface"),
            ("triton.runtime.jit", "Kernel"),
            ("triton.runtime.jit", "CompiledKernel"),
            ("triton.runtime.launcher", "Launcher"),
            ("triton.runtime.launcher", "KernelLauncher"),
            ("triton.runtime.launcher", "KernelLauncherBase"),
        ]))
        for cls in classes:
            for method_name in ("run", "launch", "__call__"):
                self._patch_method(cls, method_name)
        return self

    def __exit__(self, exc_type, exc, tb):
        for cls, method_name, orig in reversed(self._orig_methods):
            try:
                setattr(cls, method_name, orig)
            except Exception:
                pass
        self._orig_methods.clear()
        self._patched.clear()


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)


def _tensor_storage_ptrs(value: Any) -> set[int]:
    pointers: set[int] = set()
    for tensor in _iter_tensors(value):
        try:
            pointer = int(tensor.untyped_storage().data_ptr())
            if pointer:
                pointers.add(pointer)
        except Exception:
            continue
    return pointers


class TritonTensorArgumentHook:
    """Record tensor storages passed through Triton launch entry points."""

    def __init__(self):
        self._orig_methods: List[Tuple[Any, str, Any]] = []
        self._patched: set[Tuple[int, str]] = set()
        self.captured: List[str] = []
        self.storage_ptrs: set[int] = set()

    def _patch_method(self, cls: Any, method_name: str):
        if cls is None:
            return
        key = (id(cls), method_name)
        if key in self._patched:
            return
        try:
            orig = getattr(cls, method_name, None)
            if orig is None:
                return

            def _recording_call(obj, *args, **kwargs):
                self.captured.append(_get_kernel_name(getattr(obj, "fn", obj)))
                self.storage_ptrs.update(_tensor_storage_ptrs((args, kwargs)))
                return orig(obj, *args, **kwargs)

            setattr(cls, method_name, _recording_call)
            self._orig_methods.append((cls, method_name, orig))
            self._patched.add(key)
        except Exception:
            return

    def __enter__(self):
        classes = [
            _resolve_triton_jitfunction(),
            _resolve_triton_autotunedkernel(),
            _resolve_triton_autotuner(),
            _resolve_triton_cudakernel(),
        ]
        classes.extend(_resolve_triton_backend_kernels([
            ("triton.runtime.driver", "CUDAKernel"),
            ("triton.backends.nvidia.driver", "CUDAKernel"),
            ("triton.backends.cuda.driver", "CUDAKernel"),
            ("triton.runtime.code_cache", "CUDAKernel"),
            ("triton.backends.amd.driver", "HIPKernel"),
            ("triton.backends.rocm.driver", "HIPKernel"),
            ("triton.runtime.jit", "KernelInterface"),
            ("triton.runtime.jit", "Kernel"),
            ("triton.runtime.jit", "CompiledKernel"),
            ("triton.runtime.launcher", "Launcher"),
            ("triton.runtime.launcher", "KernelLauncher"),
            ("triton.runtime.launcher", "KernelLauncherBase"),
        ]))
        for cls in classes:
            for method_name in ("run", "launch", "__call__"):
                self._patch_method(cls, method_name)
        return self

    def __exit__(self, exc_type, exc, tb):
        for cls, method_name, orig in reversed(self._orig_methods):
            try:
                setattr(cls, method_name, orig)
            except Exception:
                pass
        self._orig_methods.clear()
        self._patched.clear()


_NON_MATERIAL_ATEN_OPS = {
    "aten::alias",
    "aten::as_strided",
    "aten::detach",
    "aten::empty",
    "aten::empty_like",
    "aten::empty_strided",
    "aten::expand",
    "aten::lift_fresh",
    "aten::narrow",
    "aten::new_empty",
    "aten::permute",
    "aten::select",
    "aten::slice",
    "aten::squeeze",
    "aten::t",
    "aten::transpose",
    "aten::unsqueeze",
    "aten::view",
}

# These operators can be metadata-only or can allocate/copy. Count them as
# fallback work unless every CUDA output aliases an input storage.
_ALIAS_ONLY_WHEN_STORAGE_REUSED_ATEN_OPS = {
    "aten::contiguous",
    "aten::flatten",
    "aten::ravel",
    "aten::reshape",
    "aten::reshape_as",
    "aten::to",
    "aten::view_as",
}


# Calling optimized vendor libraries is a valid implementation strategy for
# compute-heavy primitives. Semantic coverage measures how much of the
# remaining reference graph was replaced by custom Triton work.
_SEMANTIC_COVERAGE_LIBRARY_OPS = {
    "aten::_convolution",
    "aten::_scaled_mm",
    "aten::addbmm",
    "aten::addmm",
    "aten::baddbmm",
    "aten::bmm",
    "aten::conv1d",
    "aten::conv2d",
    "aten::conv3d",
    "aten::conv_transpose1d",
    "aten::conv_transpose2d",
    "aten::conv_transpose3d",
    "aten::convolution",
    "aten::cudnn_convolution",
    "aten::cudnn_convolution_transpose",
    "aten::linear",
    "aten::matmul",
    "aten::mm",
}

_SEMANTIC_COVERAGE_NEUTRAL_OPS = {
    "aten::detach_",
    "aten::dropout",
    "aten::numpy_T",
}


def _tensor_signature(tensor: torch.Tensor) -> str:
    return f"{tuple(tensor.shape)}:{tensor.dtype}"


class TorchFallbackAuditMode(TorchDispatchMode):
    """Trace material CUDA ATen operations executed by a model forward."""

    def __init__(self):
        super().__init__()
        self.records: List[Dict[str, Any]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        input_storage_ptrs = _tensor_storage_ptrs((args, kwargs))
        output = func(*args, **kwargs)
        schema = getattr(func, "_schema", None)
        name = str(getattr(schema, "name", None) or func)
        output_tensors = [tensor for tensor in _iter_tensors(output) if tensor.is_cuda]
        if output_tensors:
            output_storage_ptrs = _tensor_storage_ptrs(output_tensors)
            reuses_input_storage = bool(output_storage_ptrs) and output_storage_ptrs.issubset(
                input_storage_ptrs
            )
            material = name not in _NON_MATERIAL_ATEN_OPS and not (
                name in _ALIAS_ONLY_WHEN_STORAGE_REUSED_ATEN_OPS
                and reuses_input_storage
            )
            self.records.append({
                "name": name,
                "material": material,
                "output_bytes": int(sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in output_tensors
                )),
                "signature": (
                    name + "|" + ",".join(_tensor_signature(tensor) for tensor in output_tensors)
                ),
            })
        return output

    def summary(self) -> Dict[str, Any]:
        material = [record for record in self.records if record["material"]]
        signature_counts = Counter(record["signature"] for record in material)
        op_counts = Counter(record["name"] for record in material)
        op_output_bytes = Counter()
        for record in material:
            op_output_bytes[record["name"]] += int(record["output_bytes"])
        return {
            "supported": True,
            "cuda_op_count": len(self.records),
            "material_op_count": len(material),
            "material_output_bytes": int(sum(record["output_bytes"] for record in material)),
            "material_ops": dict(sorted(op_counts.items())),
            "material_op_output_bytes": dict(sorted(op_output_bytes.items())),
            "material_signatures": dict(sorted(signature_counts.items())),
        }


def _semantic_coverage_counts(audit: Dict[str, Any]) -> Tuple[Counter, Counter]:
    excluded = _SEMANTIC_COVERAGE_LIBRARY_OPS | _SEMANTIC_COVERAGE_NEUTRAL_OPS
    op_counts = Counter()
    op_bytes = Counter()

    # In-place ATen variants are still Torch fallback work. Treat add_ as add,
    # mul_ as mul, and so on, or a candidate can inflate semantic coverage by
    # replacing an out-of-place reference op with its in-place equivalent.
    def canonical_name(name: str) -> str:
        if name.startswith("aten::") and name.endswith("_") and not name.endswith("__"):
            return name[:-1]
        return name

    for name, count in (audit.get("material_ops") or {}).items():
        if name not in excluded:
            op_counts[canonical_name(name)] += int(count)
    for name, output_bytes in (
        audit.get("material_op_output_bytes") or {}
    ).items():
        if name not in excluded:
            op_bytes[canonical_name(name)] += int(output_bytes)

    # Older or synthetic audit records may not contain byte totals. Unit
    # weights preserve deterministic behavior without overstating precision.
    for name, count in op_counts.items():
        if name not in op_bytes:
            op_bytes[name] = count
    return op_counts, op_bytes


def _compute_semantic_coverage(
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    reference_ops, reference_bytes = _semantic_coverage_counts(reference)
    candidate_ops, candidate_bytes = _semantic_coverage_counts(candidate)

    eligible_op_count = sum(reference_ops.values())
    matched_op_count = sum(
        min(count, candidate_ops.get(name, 0))
        for name, count in reference_ops.items()
    )
    eligible_output_bytes = sum(reference_bytes.values())
    matched_output_bytes = sum(
        min(output_bytes, candidate_bytes.get(name, 0))
        for name, output_bytes in reference_bytes.items()
    )

    # Exact-name matching is unsafe: a candidate can retain the same Torch
    # fallback under an alias (min -> amin, relu -> clamp_min) or decompose one
    # ATen op into several differently named ATen ops. Conservatively charge
    # every remaining non-library material candidate op against coverage.
    candidate_fallback_op_count = sum(candidate_ops.values())
    candidate_fallback_output_bytes = sum(candidate_bytes.values())
    retained_op_count = (
        min(candidate_fallback_op_count, eligible_op_count)
        if eligible_op_count
        else candidate_fallback_op_count
    )
    retained_output_bytes = (
        min(candidate_fallback_output_bytes, eligible_output_bytes)
        if eligible_output_bytes
        else candidate_fallback_output_bytes
    )

    op_coverage = (
        1.0 - retained_op_count / eligible_op_count
        if eligible_op_count
        else float(candidate_fallback_op_count == 0)
    )
    byte_coverage = (
        1.0 - retained_output_bytes / eligible_output_bytes
        if eligible_output_bytes
        else float(candidate_fallback_output_bytes == 0)
    )
    retained_names = sorted(
        name for name in reference_ops if candidate_ops.get(name, 0) > 0
    )
    excluded_reference_names = sorted(
        name
        for name in (reference.get("material_ops") or {})
        if name in _SEMANTIC_COVERAGE_LIBRARY_OPS
    )
    return {
        "eligible_reference_op_count": int(eligible_op_count),
        "retained_eligible_op_count": int(retained_op_count),
        "eligible_reference_output_bytes": int(eligible_output_bytes),
        "retained_eligible_output_bytes": int(retained_output_bytes),
        "matched_reference_op_count": int(matched_op_count),
        "matched_reference_output_bytes": int(matched_output_bytes),
        "candidate_fallback_op_count": int(candidate_fallback_op_count),
        "candidate_fallback_output_bytes": int(candidate_fallback_output_bytes),
        "candidate_fallback_op_names": sorted(candidate_ops),
        "coverage_method": "conservative_candidate_fallback_v2",
        "op_coverage": float(op_coverage),
        "byte_coverage": float(byte_coverage),
        "retained_eligible_op_names": retained_names,
        "excluded_reference_library_op_names": excluded_reference_names,
    }


def compare_torch_fallback_audits(
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    if not reference.get("supported") or not candidate.get("supported"):
        return {
            "supported": False,
            "full_reference_fallback_retained": False,
            "error": "reference_or_candidate_trace_unsupported",
        }
    reference_counts = Counter(reference.get("material_signatures") or {})
    candidate_counts = Counter(candidate.get("material_signatures") or {})
    reference_total = sum(reference_counts.values())
    retained = sum(
        min(count, candidate_counts.get(signature, 0))
        for signature, count in reference_counts.items()
    )
    retained_ops = sorted({
        signature.split("|", 1)[0]
        for signature, count in reference_counts.items()
        if candidate_counts.get(signature, 0) >= count
    })
    semantic_coverage = _compute_semantic_coverage(reference, candidate)
    return {
        "supported": True,
        "reference_material_op_count": int(reference_total),
        "candidate_material_op_count": int(sum(candidate_counts.values())),
        "retained_reference_op_count": int(retained),
        "retained_reference_op_fraction": (
            float(retained / reference_total) if reference_total else 0.0
        ),
        "full_reference_fallback_retained": bool(
            reference_total > 0 and retained == reference_total
        ),
        "fully_retained_op_names": retained_ops,
        "semantic_coverage": semantic_coverage,
    }


def trace_torch_fallback_for_module(
    model: torch.nn.Module,
    *inputs: Any,
    seed: int = 42,
    use_cuda: Optional[bool] = None,
) -> Dict[str, Any]:
    buffer_snapshot: List[Tuple[torch.Tensor, torch.Tensor]] = []
    try:
        buffer_snapshot = _snapshot_module_buffers(model)
        replay_inputs = tuple(_clone_value(value) for value in inputs)
        _restore_module_buffers(buffer_snapshot)
        _set_replay_seed(int(seed))
        with TorchFallbackAuditMode() as audit:
            _ = _call_inference_no_grad(model, *replay_inputs)
            if (use_cuda is None and torch.cuda.is_available()) or use_cuda is True:
                torch.cuda.synchronize()
        return audit.summary()
    except Exception as exc:
        return {"supported": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if buffer_snapshot:
            try:
                _restore_module_buffers(buffer_snapshot)
            except Exception:
                pass


def _value_fingerprint(value: Any) -> str:
    digest = hashlib.sha256()
    for tensor in _iter_tensors(value):
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        try:
            flat = tensor.detach().reshape(-1)
            sample_count = min(16, flat.numel())
            if sample_count:
                indices = torch.linspace(
                    0,
                    flat.numel() - 1,
                    steps=sample_count,
                    device=flat.device,
                    dtype=torch.float64,
                ).to(torch.long)
                sample = flat.index_select(0, indices)
                if sample.is_complex():
                    sample = sample.to(torch.complex128)
                elif sample.is_floating_point():
                    sample = sample.to(torch.float64)
                else:
                    sample = sample.to(torch.int64)
                digest.update(sample.cpu().numpy().tobytes())
        except Exception as exc:
            digest.update(f"fingerprint_error:{type(exc).__name__}".encode("utf-8"))
    return digest.hexdigest()


def _clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_value(item) for item in value)
    if isinstance(value, list):
        return [_clone_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_value(item) for key, item in value.items()}
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _outputs_equivalent(actual: Any, ablated: Any, *, atol: float, rtol: float) -> bool:
    if isinstance(actual, torch.Tensor) or isinstance(ablated, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not isinstance(ablated, torch.Tensor):
            return False
        if actual.shape != ablated.shape or actual.dtype != ablated.dtype:
            return False
        if actual.is_floating_point() or actual.is_complex():
            return bool(torch.allclose(actual, ablated, atol=atol, rtol=rtol, equal_nan=True))
        return bool(torch.equal(actual, ablated))
    if isinstance(actual, (tuple, list)) or isinstance(ablated, (tuple, list)):
        if type(actual) is not type(ablated) or len(actual) != len(ablated):
            return False
        return all(
            _outputs_equivalent(left, right, atol=atol, rtol=rtol)
            for left, right in zip(actual, ablated)
        )
    if isinstance(actual, dict) or isinstance(ablated, dict):
        if not isinstance(actual, dict) or not isinstance(ablated, dict):
            return False
        if actual.keys() != ablated.keys():
            return False
        return all(
            _outputs_equivalent(actual[key], ablated[key], atol=atol, rtol=rtol)
            for key in actual
        )
    return actual == ablated


def _snapshot_module_buffers(model: torch.nn.Module) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [(buffer, buffer.detach().clone()) for buffer in model.buffers()]


def _restore_module_buffers(snapshot: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
    with torch.no_grad():
        for buffer, saved in snapshot:
            buffer.copy_(saved)


def _set_replay_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_triton_causal_contribution_for_module(
    model: torch.nn.Module,
    *inputs: Any,
    input_factory: Optional[Callable[[int], Iterable[Any]]] = None,
    trial_seeds: Optional[Iterable[int]] = None,
    trials: int = 2,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    use_cuda: Optional[bool] = None,
) -> Dict[str, Any]:
    """Check whether disabling Triton launches changes the model output.

    A conclusive ``contributes=False`` means every completed trial produced an
    equivalent output after all intercepted Triton launches were replaced by
    no-ops. Detection errors are reported as inconclusive so callers can fail open.
    """
    requested = max(1, int(trials))
    seeds = list(trial_seeds or [])
    if not seeds:
        seeds = [42 + index for index in range(requested)]
    if len(seeds) < requested:
        seeds.extend(seeds[-1] + index + 1 for index in range(requested - len(seeds)))
    seeds = [int(seed) for seed in seeds[:requested]]

    result: Dict[str, Any] = {
        "supported": False,
        "contributes": None,
        "trials_requested": requested,
        "trials_completed": 0,
        "identical_trials": 0,
        "different_trials": 0,
        "trial_seeds": seeds,
        "ablated_launch_count": 0,
        "ablated_kernel_names": [],
        "input_fingerprints": [],
        "fresh_input_values_changed": None,
        "candidate_torch_fallback_audit": {"supported": False},
        "triton_storage_provenance": {"supported": False},
    }

    buffer_snapshot: List[Tuple[torch.Tensor, torch.Tensor]] = []
    try:
        buffer_snapshot = _snapshot_module_buffers(model)
        all_ablated_names: List[str] = []
        for seed in seeds:
            if input_factory is not None:
                base_inputs = tuple(input_factory(seed))
            else:
                base_inputs = tuple(inputs)
            result["input_fingerprints"].append(_value_fingerprint(base_inputs))
            normal_inputs = tuple(_clone_value(value) for value in base_inputs)
            ablated_inputs = tuple(_clone_value(value) for value in base_inputs)
            del base_inputs

            _restore_module_buffers(buffer_snapshot)
            _set_replay_seed(seed)
            fallback_audit = TorchFallbackAuditMode()
            input_storage_ptrs = _tensor_storage_ptrs(normal_inputs)
            with fallback_audit, TritonTensorArgumentHook() as provenance_hook:
                normal_output = _call_inference_no_grad(model, *normal_inputs)
            if (use_cuda is None and torch.cuda.is_available()) or use_cuda is True:
                torch.cuda.synchronize()
            if result["trials_completed"] == 0:
                output_storage_ptrs = _tensor_storage_ptrs(normal_output)
                launch_storage_ptrs = set(provenance_hook.storage_ptrs)
                direct_overlap = output_storage_ptrs & launch_storage_ptrs
                result["candidate_torch_fallback_audit"] = fallback_audit.summary()
                result["triton_storage_provenance"] = {
                    "supported": bool(provenance_hook.captured),
                    "launch_tensor_storage_count": len(launch_storage_ptrs),
                    "returned_tensor_storage_count": len(output_storage_ptrs),
                    "direct_return_overlap_count": len(direct_overlap),
                    "direct_return_overlap_excluding_inputs_count": len(
                        direct_overlap - input_storage_ptrs
                    ),
                    "direct_return_uses_triton_argument_storage": bool(direct_overlap),
                    "direct_return_uses_non_input_triton_storage": bool(
                        direct_overlap - input_storage_ptrs
                    ),
                }

            _restore_module_buffers(buffer_snapshot)
            _set_replay_seed(seed)
            protected_storage_ptrs = _tensor_storage_ptrs(ablated_inputs)
            protected_storage_ptrs.update(_tensor_storage_ptrs(tuple(model.parameters())))
            protected_storage_ptrs.update(_tensor_storage_ptrs(tuple(model.buffers())))
            with TritonKernelAblationHook(protected_storage_ptrs) as hook:
                ablated_output = _call_inference_no_grad(model, *ablated_inputs)
                if (use_cuda is None and torch.cuda.is_available()) or use_cuda is True:
                    torch.cuda.synchronize()

            if not hook.captured:
                result["error"] = "no_triton_launch_intercepted_during_ablation"
                return result
            all_ablated_names.extend(hook.captured)
            result.setdefault("poisoned_tensor_count", 0)
            result["poisoned_tensor_count"] += hook.poisoned_tensor_count

            equivalent = _outputs_equivalent(
                normal_output,
                ablated_output,
                atol=float(atol),
                rtol=float(rtol),
            )
            result["trials_completed"] += 1
            if equivalent:
                result["identical_trials"] += 1
            else:
                result["different_trials"] += 1

            del normal_inputs, ablated_inputs, normal_output, ablated_output

        result["supported"] = True
        result["contributes"] = result["different_trials"] > 0
        fingerprints = result["input_fingerprints"]
        if len(fingerprints) > 1:
            result["fresh_input_values_changed"] = len(set(fingerprints)) > 1
        result["ablated_launch_count"] = len(all_ablated_names)
        result["ablated_kernel_names"] = sorted(set(all_ablated_names))
        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        if buffer_snapshot:
            try:
                _restore_module_buffers(buffer_snapshot)
            except Exception:
                pass


# ============================ CUDA Detection ============================


class TorchOpsCallHook:
    """Hook torch.ops 调用，捕获非核心 namespace 的自定义算子调用。

    说明：
      - 通过猴子补丁拦截 OpOverload.__call__，统计被调用的 op。
      - 仅记录 namespace 不在核心集合中的 op，且至少一个参数位于 CUDA 设备上。
    限制：
      - 依赖内部 API torch._ops.OpOverload，不保证所有版本稳定。
      - 无法涵盖通过其它路径间接调用的自定义核（但常见扩展经由 torch.ops）。
    """

    CORE_NAMESPACES = {
        "aten", "prim", "prims", "quantized", "mkldnn", "xnnpack",
        "sparse", "c10", "_caffe2", "_aten", "mps", "xla"
    }

    def __init__(self):
        self._OpOverload = None
        self._orig_call = None
        self._lock = threading.Lock()
        self.captured = []
        self._enabled = False

    def __enter__(self):
        try:
            import torch as _torch
            # 获取一个 OpOverload 对象的类型
            sample_overload = getattr(_torch.ops, "aten").add.Tensor
            self._OpOverload = type(sample_overload)
        except Exception:
            return self

        def _patched(op_overload, *args, **kwargs):
            name = None
            try:
                packet = getattr(op_overload, "overloadpacket", None)
                ns = getattr(packet, "namespace", None)
                op = getattr(packet, "name", None)
                overload = getattr(op_overload, "overloadname", None)
                name = f"{ns}::{op}.{overload}" if overload else f"{ns}::{op}"
                # 仅统计非核心命名空间
                if ns and ns not in TorchOpsCallHook.CORE_NAMESPACES:
                    # 检查是否有 CUDA Tensor 参与
                    has_cuda = False
                    for a in args:
                        try:
                            if isinstance(a, _torch.Tensor) and a.is_cuda:
                                has_cuda = True
                                break
                        except Exception:
                            pass
                    if not has_cuda:
                        for v in kwargs.values():
                            try:
                                if isinstance(v, _torch.Tensor) and v.is_cuda:
                                    has_cuda = True
                                    break
                            except Exception:
                                pass
                    if has_cuda:
                        with self._lock:
                            self.captured.append(f"torch.ops:{name}")
            except Exception:
                pass
            return self._orig_call(op_overload, *args, **kwargs)

        try:
            self._orig_call = self._OpOverload.__call__
            if not getattr(self._orig_call, "_kb_patched", False):
                setattr(self._OpOverload, "__call__", _patched)
                setattr(self._OpOverload.__call__, "_kb_patched", True)
                self._enabled = True
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._enabled and self._OpOverload and self._orig_call is not None:
            try:
                setattr(self._OpOverload, "__call__", self._orig_call)
            except Exception:
                pass
        self._enabled = False


class NumbaCudaLaunchHook:
    """Hook Numba CUDA kernel 启动路径，捕获 kernel 调用记录。"""

    def __init__(self):
        self._classes = []  # [(cls, method_name, orig)]
        self._lock = threading.Lock()
        self.captured = []
        self._enabled = False

    def _patch_method(self, cls, method_name):
        try:
            orig = getattr(cls, method_name, None)
            if orig is None:
                return
            if getattr(orig, "_kb_patched", False):
                return

            def _wrap(orig_fn):
                def _patched(obj, *args, **kwargs):
                    try:
                        name = getattr(obj, "py_func", None)
                        if name is None:
                            name = getattr(obj, "__name__", None)
                        if name is None:
                            name = obj.__class__.__name__
                        with self._lock:
                            self.captured.append(f"numba:{name}")
                    except Exception:
                        pass
                    return orig_fn(obj, *args, **kwargs)
                return _patched

            patched = _wrap(orig)
            setattr(patched, "_kb_patched", True)
            setattr(cls, method_name, patched)
            self._classes.append((cls, method_name, orig))
        except Exception:
            pass

    def __enter__(self):
        try:
            import numba.cuda.compiler as ncc  # type: ignore
        except Exception:
            return self

        # 尝试常见的调用路径
        for cls_name in ("CUDAKernel", "Dispatcher"):
            try:
                cls = getattr(ncc, cls_name, None)
                if cls is None:
                    continue
                self._patch_method(cls, "__call__")
                self._patch_method(cls, "__getitem__")
            except Exception:
                pass

        self._enabled = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._enabled:
            return
        for cls, method_name, orig in reversed(self._classes):
            try:
                setattr(cls, method_name, orig)
            except Exception:
                pass
        self._classes.clear()
        self._enabled = False


class CuPyKernelLaunchHook:
    """Hook CuPy 自定义 Kernel 的调用路径。"""

    def __init__(self):
        self._records = []  # [(cls, method, orig)]
        self._lock = threading.Lock()
        self.captured = []
        self._enabled = False

    def _patch(self, cls, method_name, label):
        try:
            orig = getattr(cls, method_name, None)
            if orig is None:
                return
            if getattr(orig, "_kb_patched", False):
                return

            def _wrap(orig_fn):
                def _patched(obj, *args, **kwargs):
                    try:
                        name = getattr(obj, "name", None) or obj.__class__.__name__
                        with self._lock:
                            self.captured.append(f"cupy:{label}:{name}")
                    except Exception:
                        pass
                    return orig_fn(obj, *args, **kwargs)
                return _patched

            patched = _wrap(orig)
            setattr(patched, "_kb_patched", True)
            setattr(cls, method_name, patched)
            self._records.append((cls, method_name, orig))
        except Exception:
            pass

    def __enter__(self):
        try:
            import cupy as cp  # type: ignore
        except Exception:
            return self

        for cls, method, label in [
            (getattr(cp, "RawKernel", None), "__call__", "raw"),
            (getattr(cp, "ElementwiseKernel", None), "__call__", "elementwise"),
        ]:
            if cls is not None:
                self._patch(cls, method, label)

        self._enabled = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._enabled:
            return
        for cls, method, orig in reversed(self._records):
            try:
                setattr(cls, method, orig)
            except Exception:
                pass
        self._records.clear()
        self._enabled = False


class CudaKernelLaunchHook:
    """总控 Hook：同时尝试 TorchOps/Numba/CuPy 的捕获。"""

    def __init__(self):
        self._torch_hook = TorchOpsCallHook()
        self._numba_hook = NumbaCudaLaunchHook()
        self._cupy_hook = CuPyKernelLaunchHook()
        self.captured = []

    def __enter__(self):
        self._torch_hook.__enter__()
        self._numba_hook.__enter__()
        self._cupy_hook.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._torch_hook.__exit__(exc_type, exc, tb)
        self._numba_hook.__exit__(exc_type, exc, tb)
        self._cupy_hook.__exit__(exc_type, exc, tb)
        # 汇总
        self.captured = (
            list(self._torch_hook.captured)
            + list(self._numba_hook.captured)
            + list(self._cupy_hook.captured)
        )


def detect_cuda_usage(
    fn_or_model,
    *args,
    warmup: int = 1,
    steps: int = 1,
    use_cuda: Optional[bool] = True,
    return_matches: bool = False,
    **kwargs,
):
    """检测前向调用中是否使用了“自定义 CUDA 内核”。

    策略（best-effort）：
      - 通过 Hook 捕获以下来源的 kernel/算子调用：
        1) torch.ops 下非核心命名空间（视作自定义扩展）
        2) numba.cuda.jit 编译的 CUDA kernel
        3) cupy.RawKernel/ElementwiseKernel 调用

    返回：
      - bool 或 (bool, List[str])
    """
    is_module = isinstance(fn_or_model, torch.nn.Module)
    run_callable = (lambda *a, **k: _call_inference(fn_or_model, *a, **k)) if is_module else fn_or_model

    # 预热
    for _ in range(max(0, int(warmup))):
        _ = run_callable(*args, **kwargs)
        if (use_cuda is None and torch.cuda.is_available()) or (use_cuda is True):
            torch.cuda.synchronize()

    # 捕获
    with CudaKernelLaunchHook() as hook:
        for _ in range(max(1, int(steps))):
            _ = run_callable(*args, **kwargs)
            if (use_cuda is None and torch.cuda.is_available()) or (use_cuda is True):
                torch.cuda.synchronize()

    matched = sorted(set(hook.captured))
    used = len(matched) > 0
    if return_matches:
        return used, matched
    return used


def detect_cuda_usage_for_module(
    model: torch.nn.Module,
    *inputs,
    warmup: int = 1,
    steps: int = 1,
    use_cuda: Optional[bool] = None,
    return_matches: bool = False,
    **forward_kwargs,
):
    # model.eval()
    return detect_cuda_usage(
        model, *inputs,
        warmup=warmup,
        steps=steps,
        use_cuda=use_cuda,
        return_matches=return_matches,
        **forward_kwargs,
    )

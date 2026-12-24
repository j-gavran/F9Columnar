from __future__ import annotations

import itertools
import logging
import os
import queue as queue_module
import threading
import traceback
from contextlib import nullcontext
from typing import Any

import torch
import torch.multiprocessing as mp
import torch.utils.data

_registries: dict[str, dict] = {}

_SHUTDOWN = "___SHUTDOWN___"


def _move_to_device(value: Any, device: str, non_blocking: bool = True) -> Any:
    if value is None:
        return None

    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)

    if isinstance(value, dict):
        return {k: _move_to_device(v, device, non_blocking=non_blocking) for k, v in value.items()}

    if isinstance(value, list):
        return [_move_to_device(v, device, non_blocking=non_blocking) for v in value]

    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device, non_blocking=non_blocking) for v in value)

    if isinstance(value, (int, float, bool, str)):
        return value

    raise TypeError(f"Unsupported arg type for device transfer: {type(value)}")


def _output_to_numpy(output: Any) -> Any:
    """Recursively convert model output(s) to numpy. Handles tensor / tuple / list / dict."""
    if isinstance(output, torch.Tensor):
        return output.float().cpu().numpy()

    if isinstance(output, tuple):
        return tuple(_output_to_numpy(o) for o in output)

    if isinstance(output, list):
        return [_output_to_numpy(o) for o in output]

    if isinstance(output, dict):
        return {k: _output_to_numpy(v) for k, v in output.items()}

    raise TypeError(f"Unsupported model output type: {type(output)}")


def _output_to_cpu_tensors(output: Any) -> Any:
    """Recursively detach tensors and move them to CPU for safe IPC serialization."""
    if isinstance(output, torch.Tensor):
        return output.detach().cpu()

    if isinstance(output, tuple):
        return tuple(_output_to_cpu_tensors(o) for o in output)

    if isinstance(output, list):
        return [_output_to_cpu_tensors(o) for o in output]

    if isinstance(output, dict):
        return {k: _output_to_cpu_tensors(v) for k, v in output.items()}

    return output


def _server_loop(
    request_queue: mp.Queue,
    response_queues: dict[int, mp.Queue],
    default_response_queue: mp.Queue,
    models: dict[str, torch.nn.Module] | None,
    model_conn: Any,
    device: str,
    to_numpy: bool,
    autocast_dtype: torch.dtype | None,
    sharing_strategy: str | None,
    compile_kwargs: dict[str, Any] | None,
) -> None:
    """Main loop running in the GPU server process."""
    # Each process owns its own global tensor-sharing strategy, so the server
    # child re-applies it here rather than inheriting the owner's setting.
    if sharing_strategy is not None:
        mp.set_sharing_strategy(sharing_strategy)

    if model_conn is not None:
        models = model_conn.recv()
        model_conn.close()

    if models is None:
        raise RuntimeError("Inference server received no models (neither a process arg nor a Pipe).")

    use_cuda = device.startswith("cuda")

    if use_cuda:
        torch.cuda.set_device(device)
        # set_float32_matmul_precision is a process-global, and a forkserver/spawn
        # server child does not inherit it from the parent, so re-apply it here to
        # let float32 matmuls use TF32 tensor cores (faster, silences the inductor warning).
        torch.set_float32_matmul_precision("high")

    use_autocast = use_cuda and autocast_dtype is not None

    for key, model in models.items():
        models[key] = model.to(device).eval()

    if compile_kwargs is not None:
        for key in list(models):
            models[key] = torch.compile(models[key], **compile_kwargs)

    def _resolve_response_queue(worker_id: int | None) -> mp.Queue:
        if worker_id is not None and worker_id in response_queues:
            return response_queues[worker_id]
        return default_response_queue

    with torch.inference_mode():
        while True:
            try:
                item = request_queue.get()
            except (EOFError, OSError):
                break

            if item == _SHUTDOWN:
                break

            try:
                worker_id, request_id, model_key, model_args, model_kwargs = item
            except Exception:
                logging.exception("Malformed inference request, skipping.")
                continue

            response_q = _resolve_response_queue(worker_id)

            try:
                if model_key not in models:
                    raise KeyError(f"Model key '{model_key}' not found. Available: {list(models.keys())}")

                args_on_device = tuple(_move_to_device(v, device) for v in model_args)
                kwargs_on_device = {k: _move_to_device(v, device) for k, v in model_kwargs.items()}

                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=autocast_dtype) if use_autocast else nullcontext()
                )
                with autocast_ctx:
                    output = models[model_key](*args_on_device, **kwargs_on_device)

                result = _output_to_numpy(output) if to_numpy else _output_to_cpu_tensors(output)
                response_q.put((request_id, "ok", result))
            except Exception:
                tb = traceback.format_exc()
                logging.error(f"Inference failure for request {request_id}:\n{tb}")
                try:
                    response_q.put((request_id, "err", tb))
                except Exception:
                    logging.exception("Failed to send exception back to caller.")

    # Release the feeder threads on the queues this process puts onto so the
    # server child can exit without blocking on a feeder-thread join.
    for q_ in (*response_queues.values(), default_response_queue):
        try:
            q_.cancel_join_thread()
        except Exception:
            pass


class InferenceServer:
    def __init__(
        self,
        models: dict[str, torch.nn.Module],
        device: str = "cuda:0",
        devices: list[str] | None = None,
        num_workers: int = 0,
        to_numpy: bool = False,
        server_id: str = "default",
        multiprocessing_context: str | None = None,
        autocast_dtype: torch.dtype | None = None,
        sharing_strategy: str | None = None,
        compile_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """GPU inference server for multiprocessing environments.

        Provides one or more dedicated GPU processes that serve model inference
        requests from DataLoader workers (fork or forkserver) via multiprocessing
        queues. Workers never touch CUDA directly - they send torch tensors and
        receive numpy arrays or CPU tensors.

        Multi-GPU is a dynamic shared-queue design: when *devices* lists more than
        one device, one server process is spawned per device and they all consume
        the same request queue, so whichever device is free serves the next request
        (work-stealing). The model is replicated to each device.

        Usage
        -----
        1. Start the server before the DataLoader workers:
            server = InferenceServer(models={"my_model_name": my_model}, device="cuda:0")
            server.start()

        2. Pass `server` into processors via `global_attributes`:
            graph.global_attributes = {"inference_server": server}

        3. Inside a processor's `run` method:
            result = self.inference_server.infer(features, model_key="my_model_name")
            result = self.inference_server.infer(X_events, Xs, model_key="my_model_name")

        4. Shut down after processing:
            server.shutdown()

        Parameters
        ----------
        models : dict[str, torch.nn.Module]
            Models to serve, keyed by name. Moved to each device automatically in
            the server process(es). The models must be on CPU at construction.
        device : str
            Single device string, e.g. `"cuda:0"` or `"cpu"`. Used when *devices*
            is not given.
        devices : list[str] or None, optional
            List of device strings, e.g. `["cuda:0", "cuda:1"]`. When given (and
            longer than one entry), one server process is spawned per device and
            they share the request queue. Defaults to `[device]`.
        num_workers : int
            Number of DataLoader workers that will send requests.
            If set to -1, it is expanded to `os.cpu_count()` (minimum 1).
        to_numpy : bool
            If True, convert model outputs to numpy before returning to callers.
            If False, return model outputs with all tensors detached and moved to
            CPU (preserving nested tuple/list/dict structure).
        server_id : str
            Unique identifier for this server instance in the module-level registry.
        multiprocessing_context : str | None, optional
            Multiprocessing start method (e.g. `"fork"`, `"forkserver"`, `"spawn"`).
            If None, uses the default multiprocessing context.
        autocast_dtype : torch.dtype or None, optional
            If set (e.g. `torch.bfloat16`), wrap each forward in
            `torch.autocast(device_type="cuda", dtype=autocast_dtype)`. Default
            `None` runs inference at the checkpoint's native dtype, opt in for
            throughput.
        sharing_strategy : str or None, optional
            torch.multiprocessing CPU-tensor sharing strategy applied in the
            owner and server processes (e.g. `"file_system"`). Default `None`
            leaves torch's default (`"file_descriptor"`). Set `"file_system"` if
            you hit "Too many open files" when many tensors flow through the
            queues at high `num_workers`.
        compile_kwargs : dict or None
            If not None, wrap each served model in `torch.compile(model, **compile_kwargs)`
            inside the server process, after it is moved to the device, so compilation targets
            the inference device. Pass `{}` to compile with defaults, or e.g.
            `{"fullgraph": True, "dynamic": True}`. The graph is built lazily on the first
            forward. Default None (no compilation).
        """
        ctx: Any = mp.get_context(multiprocessing_context)

        if num_workers == -1:
            num_workers = os.cpu_count() or 1

        if num_workers < -1:
            raise ValueError(f"num_workers must be >= -1, got {num_workers}.")

        resolved_devices = list(devices) if devices else [device]
        if not resolved_devices:
            raise ValueError("InferenceServer requires at least one device.")

        self._models = models
        self._device = device
        self._devices = resolved_devices
        self._num_workers = num_workers
        self._to_numpy = to_numpy
        self._autocast_dtype = autocast_dtype
        self._sharing_strategy = sharing_strategy
        self._compile_kwargs = compile_kwargs
        self._server_id = server_id
        self._owner_pid: int | None = os.getpid()
        self._ctx = ctx

        queues = {
            "request": ctx.Queue(),
            "responses": {i: ctx.Queue() for i in range(num_workers)},
            "default_response": ctx.Queue(),
        }

        _registries[server_id] = queues
        self._queues_ref: dict[str, Any] | None = queues

        # Per-process request-id generator (thread-safe within one process)
        self._request_counter = itertools.count(1)
        self._counter_lock = threading.Lock()

        # One server process per device. All processes share the single request
        # queue above, so requests are dynamically load-balanced across devices.
        self._processes: list[Any] = []

    @property
    def _queues(self) -> dict:
        if self._server_id not in _registries:
            if self._queues_ref is not None:
                _registries[self._server_id] = self._queues_ref
            else:
                raise KeyError(f"Inference server registry '{self._server_id}' is not available in this process.")

        return _registries[self._server_id]

    def start(self) -> None:
        """Start one server process per device.

        All processes share the single request queue, so requests are dynamically
        load-balanced across devices (whichever device is free serves the next one).
        """
        if self._sharing_strategy is not None:
            mp.set_sharing_strategy(self._sharing_strategy)

        queues = self._queues

        is_fork = self._ctx.get_start_method() == "fork"

        # The models must be on CPU before dispatch
        for key, model in self._models.items():
            non_cpu = [p.device for p in model.parameters() if p.device.type != "cpu"]
            if non_cpu:
                raise ValueError(
                    f"Model '{key}' has parameters on {non_cpu[0]} - move all models to CPU before calling start()."
                )
        models_arg = self._models if is_fork else None

        try:
            for device in self._devices:
                parent_conn, child_conn = (None, None) if is_fork else self._ctx.Pipe()

                process = self._ctx.Process(
                    target=_server_loop,
                    args=(
                        queues["request"],
                        queues["responses"],
                        queues["default_response"],
                        models_arg,
                        child_conn,
                        device,
                        self._to_numpy,
                        self._autocast_dtype,
                        self._sharing_strategy,
                        self._compile_kwargs,
                    ),
                    daemon=True,
                )
                process.start()
                self._processes.append(process)

                # Close the child end in the parent immediately so only the child
                # holds it. Leaving it open leaks a fd per (device x worker) pair
                # and can hit "Too many open files" at high num_workers.
                if child_conn is not None:
                    child_conn.close()

                if parent_conn is not None:
                    parent_conn.send(self._models)
                    parent_conn.close()
        except Exception:
            # Tear down any processes we already started before propagating.
            self.shutdown()
            raise

        pids = [p.pid for p in self._processes]
        logging.info(f"Inference server '{self._server_id}' started (pids={pids}, devices={self._devices}).")

        if self._compile_kwargs is not None:
            logging.info(f"Inference server '{self._server_id}' will torch.compile models with {self._compile_kwargs}.")

    @staticmethod
    def _get_worker_id() -> int | None:
        """Get the current DataLoader worker id, or None if in main process."""
        info = torch.utils.data.get_worker_info()
        return info.id if info is not None else None

    def _next_request_id(self) -> int:
        with self._counter_lock:
            return next(self._request_counter)

    def infer(
        self,
        *model_args: Any,
        model_key: str,
        worker_id: int | None = None,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> Any:
        """Send model inputs to the GPU server and block until the result is ready.

        Parameters
        ----------
        model_args : Any
            Positional inputs forwarded to the model. The server pickles and
            forwards whatever is provided - tensors, lists/tuples/dicts of
            tensors, or layout metadata dicts (e.g. the per-modality batch dict
            consumed by stream-based models).
        model_key : str
            Which model to run.
        worker_id : int or None
            DataLoader worker id. Auto-detected from DataLoader context if None.
        timeout : float or None
            Per-call timeout in seconds. `None` waits indefinitely, but a periodic
            server-liveness check is still performed.
        model_kwargs : Any
            Keyword inputs forwarded to the model.

        Returns
        -------
        Any
            Model output. If the server was initialized with `to_numpy=True`,
            tuples/lists/dicts of tensors are recursively converted to numpy.
            Otherwise, tensors are recursively detached and moved to CPU.

        Raises
        ------
        RuntimeError
            If the server process reported an exception, or died while the request
            was in flight.
        TimeoutError
            If *timeout* elapsed before a response was received.

        """
        if worker_id is None:
            worker_id = self._get_worker_id()

        queues = self._queues

        request_id = self._next_request_id()
        queues["request"].put((worker_id, request_id, model_key, model_args, model_kwargs))

        if worker_id is not None and worker_id in queues["responses"]:
            response_q = queues["responses"][worker_id]
        else:
            response_q = queues["default_response"]

        # Poll with a bounded wait so a dead server surfaces instead of hanging forever
        poll_interval = 5.0 if timeout is None else min(5.0, max(0.1, timeout))
        waited = 0.0
        while True:
            try:
                got_id, status, payload = response_q.get(timeout=poll_interval)
            except queue_module.Empty:
                # Fail fast if any server died: with a shared request queue, a server
                # that died mid-request orphans the worker waiting on its response.
                if (
                    self._owner_pid == os.getpid()
                    and self._processes
                    and any(not p.is_alive() for p in self._processes)
                ):
                    raise RuntimeError(f"Inference server process died while waiting for request {request_id}.")
                if timeout is not None:
                    waited += poll_interval
                    if waited >= timeout:
                        raise TimeoutError(f"Inference request {request_id} timed out after {timeout}s.")
                continue

            if got_id != request_id:
                # Only possible when multiple concurrent callers share the
                # default_response_queue (i.e. worker_id=None from more than one
                # caller at the same time). Put it back for the intended recipient
                response_q.put((got_id, status, payload))
                continue

            if status == "ok":
                return payload

            raise RuntimeError(f"Inference server raised an exception for request {request_id}:\n{payload}")

    def shutdown(self) -> None:
        """Send shutdown signals and wait for every server process to exit.

        No-op from any process other than the one that constructed the server
        (prevents fork-children from tearing down parent-owned resources).
        """
        if os.getpid() != getattr(self, "_owner_pid", os.getpid()):
            return

        queues = _registries.get(self._server_id)

        if self._processes:
            n_alive = sum(1 for p in self._processes if p.is_alive())
            try:
                if queues is not None:
                    for _ in range(n_alive):
                        queues["request"].put(_SHUTDOWN)
            except Exception:
                logging.exception("Failed to send shutdown signal to inference server.")

            for process in self._processes:
                process.join(timeout=10)
                if process.is_alive():
                    logging.warning("Inference server did not exit cleanly, terminating.")
                    process.terminate()
                    process.join(timeout=5)

            self._processes = []
            logging.info(f"Inference server '{self._server_id}' shut down.")

        # Raw mp.Queue runs a background feeder thread. Without cancel_join_thread
        # the owner can deadlock on the feeder-thread join here. Drain the response
        # queues first so any held shared-memory fds are released.
        if queues is not None:
            req = queues["request"]
            try:
                req.cancel_join_thread()
                req.close()
            except Exception:
                pass

            for resp in (*queues["responses"].values(), queues["default_response"]):
                try:
                    while True:
                        resp.get_nowait()
                except queue_module.Empty:
                    pass
                except Exception:
                    pass
                try:
                    resp.cancel_join_thread()
                    resp.close()
                except Exception:
                    pass

            _registries.pop(self._server_id, None)
            self._queues_ref = None

    def __getstate__(self) -> dict:
        """Pickle-safe state for fork/forkserver/spawn contexts via queue proxies."""
        return {
            "_server_id": self._server_id,
            "_queues_ref": self._queues_ref,
            "_owner_pid": self._owner_pid,
            "_to_numpy": self._to_numpy,
            "_sharing_strategy": self._sharing_strategy,
        }

    def __setstate__(self, state: dict) -> None:
        """Restore from pickle and rehydrate registry if needed."""
        self._server_id = state["_server_id"]
        self._queues_ref = state.get("_queues_ref", None)
        self._owner_pid = state.get("_owner_pid", None)
        self._to_numpy = state.get("_to_numpy", True)
        self._sharing_strategy = state.get("_sharing_strategy", None)

        if self._queues_ref is not None and self._server_id not in _registries:
            _registries[self._server_id] = self._queues_ref

        # Children never own the server processes or models.
        self._processes = []
        self._models = None  # type: ignore[assignment]
        self._device = None  # type: ignore[assignment]
        self._devices = None  # type: ignore[assignment]
        self._num_workers = 0

        # Per-process request-id generator + lock.
        self._request_counter = itertools.count(1)
        self._counter_lock = threading.Lock()

    def __deepcopy__(self, memo: dict) -> InferenceServer:
        return self

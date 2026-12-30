import ctypes
import logging
import os
import queue
import signal
import sys
import threading
import traceback
from collections.abc import Callable
from enum import Enum
from multiprocessing.queues import Queue
from multiprocessing.util import Finalize
from typing import Any, cast

import torch
import torch.multiprocessing as mp
from torchdata.nodes import BaseNode

logger = logging.getLogger(__name__)

_IPC_POLL_SECONDS = 0.1
_QUEUE_SIZE = 1
_SHUTDOWN_TIMEOUT_SECONDS = 30.0
_TERMINATE_TIMEOUT_SECONDS = 5.0
_PR_SET_PDEATHSIG = 1


class ProcessBackedNodeError(RuntimeError):
    """An exception raised by the preprocessing child process."""


class Action(Enum):
    RESET = "reset"
    NEXT = "next"
    GET_STATE = "get_state"
    SHUTDOWN = "shutdown"


type Request = tuple[Action, Any]
type Response = tuple[Any, str | None]


def _set_parent_death_signal() -> None:
    """Terminate this Linux child when the parent thread that created it dies."""
    if sys.platform != "linux":
        return

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))


def _configure_child_thread_pools() -> None:
    thread_count = "1"
    os.environ["OMP_NUM_THREADS"] = thread_count
    os.environ["MKL_NUM_THREADS"] = thread_count
    os.environ["OPENBLAS_NUM_THREADS"] = thread_count
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _stop_process(process: mp.Process, request_queue: Queue[Request]) -> mp.Process:
    if not process.is_alive():
        return process

    try:
        request_queue.put((Action.SHUTDOWN, None), timeout=_IPC_POLL_SECONDS)
    except (OSError, ValueError, queue.Full):
        pass
    process.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join(timeout=_TERMINATE_TIMEOUT_SECONDS)
    if process.is_alive():
        process.kill()
        process.join(timeout=_TERMINATE_TIMEOUT_SECONDS)
    if process.is_alive():
        logger.error("Preprocessing child pid=%d did not terminate", process.pid)
    return process


def _process_main[T](
    node_factory: Callable[[], BaseNode[T]],
    request_queue: Queue[Request],
    response_queue: Queue[Response],
) -> None:
    node: BaseNode[T] | None = None
    try:
        _set_parent_death_signal()
        _configure_child_thread_pools()
        node = node_factory()
        while True:
            action, payload = request_queue.get()
            match action:
                case Action.RESET:
                    node.reset(payload)
                    response = None
                case Action.NEXT:
                    try:
                        response = next(node)
                    except StopIteration:
                        response = StopIteration()
                case Action.GET_STATE:
                    response = node.state_dict()
                case Action.SHUTDOWN:
                    break
            response_queue.put((response, None))
    except BaseException:
        response_queue.put((None, traceback.format_exc()))
    finally:
        if node is not None:
            try:
                node.shutdown()
            except BaseException:
                logger.exception("Failed to shut down preprocessing node")


class ProcessBackedNode[T](BaseNode[T]):  # type: ignore[misc]
    """Hosts a TorchData graph in a dedicated process.

    Every operation is synchronous: the parent sends one request and waits for
    its response. Queueing batches ahead is the responsibility of a surrounding
    ``Prefetcher``.
    """

    def __init__(self, node_factory: Callable[[], BaseNode[T]]) -> None:
        super().__init__()
        context: Any = mp.get_context("spawn")
        self._request_queue: Queue[Request] = context.Queue(maxsize=_QUEUE_SIZE)
        self._response_queue: Queue[Response] = context.Queue(maxsize=_QUEUE_SIZE)
        self._request_lock = threading.Lock()
        self._process: mp.Process | None = context.Process(
            target=_process_main,
            args=(node_factory, self._request_queue, self._response_queue),
            daemon=False,
            name="ydt-preprocessing",
        )
        self._process.start()
        self._finalizer = Finalize(
            self,
            _stop_process,
            args=(self._process, self._request_queue),
            # Send SHUTDOWN before multiprocessing closes the queue at priority 10.
            exitpriority=20,
        )

    def reset(self, initial_state: dict[str, Any] | None = None) -> None:
        super().reset(initial_state)
        self._request(Action.RESET, initial_state)

    def next(self) -> T:
        response = self._request(Action.NEXT)
        if isinstance(response, StopIteration):
            raise response
        return cast("T", response)

    def get_state(self) -> dict[str, Any]:
        state = self._request(Action.GET_STATE)
        if not isinstance(state, dict):
            raise ProcessBackedNodeError(
                f"Expected a dict state snapshot, got {type(state).__qualname__}"
            )
        return state

    def shutdown(self) -> None:
        process = self._finalizer()
        if process is None:
            return

        for ipc_queue in (self._request_queue, self._response_queue):
            try:
                ipc_queue.close()
                ipc_queue.join_thread()
            except (OSError, ValueError):
                pass
        if not process.is_alive():
            process.close()
        self._process = None

    def _request(
        self,
        action: Action,
        payload: Any = None,
    ) -> Any:
        with self._request_lock:
            process = self._process
            if process is None:
                raise ProcessBackedNodeError("Preprocessing child is not running")

            try:
                self._request_queue.put((action, payload), timeout=_IPC_POLL_SECONDS)
            except (OSError, ValueError, queue.Full) as error:
                raise ProcessBackedNodeError(
                    f"Failed to send {action.value} to preprocessing child"
                ) from error

            while True:
                try:
                    response, remote_traceback = self._response_queue.get(
                        timeout=_IPC_POLL_SECONDS
                    )
                    break
                except queue.Empty:
                    if not process.is_alive():
                        try:
                            response, remote_traceback = (
                                self._response_queue.get_nowait()
                            )
                        except queue.Empty as error:
                            raise ProcessBackedNodeError(
                                "Preprocessing child exited with code "
                                f"{process.exitcode} without a response"
                            ) from error
                        break

        if remote_traceback is not None:
            self.shutdown()
            raise ProcessBackedNodeError(
                f"Preprocessing child failed during {action.value}:\n"
                f"Remote traceback:\n{remote_traceback}"
            )
        return response

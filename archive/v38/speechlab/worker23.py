from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from threading import Condition, Thread, current_thread
from typing import Self
from weakref import ref


class Overloaded(RuntimeError):
    pass


class DecodeWorker[Payload, Result]:
    def __init__(self, decode: Callable[[Payload], Result], capacity: int = 2):
        if not callable(decode):
            raise TypeError("decode must be callable")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._decode = decode
        self._capacity = capacity
        self._ready = Condition()
        self._queue: OrderedDict[Future[Result], Payload] = OrderedDict()
        self._active: Future[Result] | None = None
        self._closed = False
        self._thread = Thread(target=self._run, name="speechlab-decode", daemon=False)
        self._thread.start()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def pending(self) -> int:
        with self._ready:
            return len(self._queue) + int(
                self._active is not None and not self._active.done()
            )

    def submit(self, payload: Payload) -> Future[Result]:
        owner = ref(self)

        def release_cancelled(future: Future[Result]) -> None:
            worker = owner()
            if worker is not None and future.cancelled():
                worker._cancel(future)

        with self._ready:
            if self._closed:
                raise RuntimeError("Decoder is closed")
            if self.pending >= self._capacity:
                raise Overloaded("Decoder is full")
            future: Future[Result] = Future()
            future.add_done_callback(release_cancelled)
            self._queue[future] = payload
            self._ready.notify()
            return future

    def _cancel(self, future: Future[Result]) -> None:
        with self._ready:
            if future not in self._queue:
                return
            payload = self._queue.pop(future)
        future.set_running_or_notify_cancel()
        del payload

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._queue)
                if not self._queue:
                    return
                future, payload = self._queue.popitem(last=False)
                self._active = future
            try:
                if future.set_running_or_notify_cancel():
                    self._execute(future, payload)
            except BaseException:
                logging.getLogger(__name__).exception("Decoder future callback failed")
            finally:
                with self._ready:
                    self._active = None
                del future, payload

    def _execute(self, future: Future[Result], payload: Payload) -> None:
        try:
            result = self._decode(payload)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    def shutdown(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify()
        if current_thread() is not self._thread:
            self._thread.join()

    close = shutdown

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.shutdown()

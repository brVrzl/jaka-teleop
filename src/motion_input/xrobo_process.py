"""Read-only XRobo reception isolated from the IK interpreter."""
import multiprocessing as mp
import queue
import signal


def _receive(sdk, log, capacity, packets, status, stop):
    """Receive native callbacks in a separate process."""
    from .xrobo_native import XRoboNativeReceiver
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    receiver = XRoboNativeReceiver(sdk, log, capacity=capacity)
    try:
        receiver.start()
        status.send(("ready", None))
        while not stop.is_set():
            receiver.raise_if_failed()
            for packet in receiver.drain():
                try:
                    packets.put_nowait(packet)
                except queue.Full:
                    raise RuntimeError("XRobo IPC queue overflow; continuity lost")
            stop.wait(.001)
    except BaseException as exc:
        status.send(("error", repr(exc)))
    finally:
        try:
            receiver.close()
        except BaseException as exc:
            status.send(("error", "SDK cleanup failed: " + repr(exc)))
        packets.cancel_join_thread()
        packets.close()
        status.close()


class XRoboProcessReceiver:
    """Bounded IPC; preserve original callback receive timestamps."""
    def __init__(self, sdk_path, log_path, *, capacity=256):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=capacity)
        self.status, self.child_status = ctx.Pipe(duplex=False)
        self.stop = ctx.Event()
        self.process = ctx.Process(
            target=_receive,
            args=(str(sdk_path), str(log_path), capacity,
                  self.queue, self.child_status, self.stop),
            name="xrobo-input",
        )
        self.started = False
        self.error = None

    def start(self):
        """Start the child and wait for SDK initialization."""
        self.process.start()
        self.started = True
        self.child_status.close()
        if not self.status.poll(15):
            raise RuntimeError("XRobo receiver startup timed out")
        kind, detail = self.status.recv()
        if kind != "ready":
            raise RuntimeError("XRobo receiver startup failed: " + str(detail))

    def _read_status(self):
        """Retain child errors for the control loop and cleanup."""
        while self.status.poll():
            try:
                kind, detail = self.status.recv()
            except EOFError:
                break
            if kind == "error":
                self.error = detail

    def raise_if_failed(self):
        """Propagate receiver errors before generating more targets."""
        self._read_status()
        if self.error is not None:
            raise RuntimeError(self.error)
        if self.started and self.process.exitcode is not None:
            raise RuntimeError(
                f"XRobo receiver exited: {self.process.exitcode}"
            )

    def drain(self):
        """Read a bounded batch without changing callback timestamps."""
        packets = []
        for _ in range(256):
            try:
                packets.append(self.queue.get_nowait())
            except queue.Empty:
                break
        self.raise_if_failed()
        return packets

    def close(self):
        """Request normal SDK cleanup and report uncertain termination."""
        self.stop.set()
        forced = False
        if self.started:
            self.process.join(5)
            if self.process.is_alive():
                forced = True
                self.process.terminate()
                self.process.join(2)
            self._read_status()
        self.queue.close()
        self.status.close()
        if not self.started:
            self.child_status.close()
        if forced:
            raise RuntimeError(
                "XRobo receiver forcibly terminated; SDK cleanup uncertain"
            )
        if self.error is not None:
            raise RuntimeError(self.error)

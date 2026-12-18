"""Measure batch-one prefix requests on the real local TCP bridge. Denver GR00T env."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np


class GpuTimer:
    """CUDA stream intervals. DiT calls are nested inside the action head."""
    def __init__(self, model):
        import torch
        self.cuda = torch.cuda
        self.model = model

    def mark(self, tag):
        event = self.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((tag, event))

    def start(self):
        self.events, self.handles = [], []
        for name, module in [('backbone', self.model.backbone), ('dit', self.model.action_head.model)]:
            self.handles.append(module.register_forward_pre_hook(
                lambda *_, tag=name: self.mark(tag + '_start'), with_kwargs=True))
            self.handles.append(module.register_forward_hook(
                lambda *_, tag=name: self.mark(tag + '_end'), with_kwargs=True))
        self.head = self.model.action_head
        self.old = self.head.get_action
        def timed(*args, **kwargs):
            self.mark("head_start")
            answer = self.old(*args, **kwargs)
            self.mark("head_end")
            return answer
        self.head.get_action = timed

    def stop(self, steps):
        self.cuda.synchronize()
        for h in self.handles:
            h.remove()
        self.head.get_action = self.old
        intervals = {"backbone": [], "head": [], "dit": []}
        starts = {}
        for tag, event in self.events:
            key, where = tag.split('_')
            if where == 'start':
                starts[key] = event
            else:
                intervals[key].append(starts.pop(key).elapsed_time(event))
        assert not starts and len(intervals["dit"]) == steps, intervals
        return {key: sum(values) for key, values in intervals.items()}


def observations():
    import cv2
    raw = Path.home() / "Mohammad/vla/raw/v2full"
    for meta in sorted(raw.glob("*.json"))[:5]:
        data = json.loads(meta.read_text())
        q = np.load(meta.with_suffix(".npz"))["q"]
        video = cv2.VideoCapture(str(meta.with_suffix(".mp4")))
        frames = []
        for i in range(90):
            ok, frame = video.read()
            assert ok
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if i in (0, 20, 36, 52, 68, 84):
                yield dict(video=np.stack([[frames[max(i-20, 0)], frames[i]]]),
                           q=q[i:i+1], joint_names=data["joint_names"], instruction=[data["instruction"]])
        video.release()


def run(client, gpu):
    from gr00t_bridge_server import send_msg, recv_msg
    examples = list(observations())
    prev = None
    samples = []
    def query(n, obs, measure=False):
        nonlocal prev
        req = dict(obs, steps=n, measure=measure)
        if prev is not None:
            req["rtc"] = dict(prev=prev, offset=8, frozen=8, overlap=8, ramp=3.)
        start = time.perf_counter()
        send_msg(client, req)
        reply = recv_msg(client)
        ms = 1000 * (time.perf_counter() - start)
        prev, gpu_ms = reply if measure else (reply, {})
        assert prev["right_arm"].shape == (1, 40, 7)
        assert all(np.isfinite(v).all() for v in prev.values())
        return dict(steps=n, ms=ms, **gpu_ms)

    cold = query(4, examples[0])
    for i in range(5):
        query(4, examples[i])
    order = [4, 3, 2, 1] if gpu == 0 else [1, 2, 3, 4]
    for phase in range(2):
        for n in order:
            query(n, examples[0])
            group = [query(n, obs) for obs in examples[phase*15:(phase+1)*15]]
            samples.extend(group)
            print(n, "steps, ms median/p95", np.percentile([s["ms"] for s in group], [50,95]), flush=True)
        order.reverse()
    instrumented = [query(n, obs, True) for n in order for obs in examples[:8]]
    return dict(gpu=gpu, cold=cold, samples=samples, instrumented=instrumented)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gpu", type=int, choices=[0, 1])
    a = ap.parse_args()
    out = Path(__file__).resolve().parents[2] / "output/vla/step14"
    out.mkdir(exist_ok=True)
    port = 5630 + a.gpu
    with (out / f"profiler_bridge{a.gpu}.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("gr00t_bridge_server.py")),
                                 "--model-path", str(Path.home() / "Mohammad/vla/runs/v7"),
                                 "--port", str(port), "--profile", "--action-seed", "1430"],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("see " + log.name)
                if f"READY port {port}" in Path(log.name).read_text():
                    break
                time.sleep(1)
            else:
                raise TimeoutError(log.name)
            with socket.create_connection(("127.0.0.1", port), timeout=90) as sock:
                result = run(sock, a.gpu)
            (out / f"profile{a.gpu}.json").write_text(json.dumps(result, indent=2))
            print("PROFILE_OK", flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)

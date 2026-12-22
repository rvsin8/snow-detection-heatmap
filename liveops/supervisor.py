"""Bounded subprocess reader. Kill stuck capture backends and reconnect."""
import json
import os
import selectors
import subprocess
import sys
import threading
import time
from pathlib import Path
from .state import parse_frame

ROOT=Path(__file__).resolve().parent.parent
MAX_LINE=800*1024

class CaptureSupervisor(threading.Thread):
    def __init__(self,state,stop):
        super().__init__(daemon=True,name="snow-capture-"+state.camera.identity)
        self.state=state;self.stop_event=stop
    def _spawn(self):
        c=self.state.camera
        # No source descriptor, credentials or arbitrary environment values in argv/logs.
        allowed=("PATH","PYTHONPATH","LD_LIBRARY_PATH","DYLD_LIBRARY_PATH","HOME","LANG","LC_ALL","SYSTEMROOT","WINDIR")
        env={k:os.environ[k] for k in allowed if k in os.environ}
        env["PYTHONUNBUFFERED"]="1"
        env["SNOWFIELD_CAPTURE_CONFIG"]=json.dumps({"kind":c.kind,"source":c.source,
            "capture_fps":c.capture_fps,"max_edge":c.max_edge,"fixed_camera":c.fixed_camera,
            "connect_timeout_s":self.state.settings.connect_timeout_s,"frame_timeout_s":self.state.settings.frame_timeout_s})
        return subprocess.Popen([sys.executable,"-m","liveops.capture"],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
    @staticmethod
    def _cleanup(proc):
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=1)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=2)
        if proc.stdout:proc.stdout.close()
    def _session(self):
        proc=self._spawn();selector=selectors.DefaultSelector();buffer=bytearray()
        begin=time.monotonic();last_frame=None;opened=False;reason="Source process stopped";eof=False;got_frame=False
        try:
            selector.register(proc.stdout,selectors.EVENT_READ)
            while not self.stop_event.is_set():
                events=selector.select(.1)
                if events:
                    block=os.read(proc.stdout.fileno(),65536)
                    if not block:break
                    buffer.extend(block)
                    # Bound any malformed unterminated frame before parsing.
                    while (pos:=buffer.find(b"\n"))>=0:
                        if pos>MAX_LINE:raise ValueError("capture line too large")
                        line=bytes(buffer[:pos]);del buffer[:pos+1]
                        obj=json.loads(line)
                        if not isinstance(obj,dict):raise ValueError("capture message must be object")
                        kind=obj.get("type")
                        if kind=="opened":
                            if opened:raise ValueError("duplicate open")
                            opened=True;self.state.opened()
                        elif kind=="frame":
                            if not opened:raise ValueError("frame before open")
                            jpeg,meta=parse_frame(obj,self.state.camera.max_edge)
                            self.state.received(jpeg,meta);last_frame=time.monotonic();got_frame=True
                        elif kind=="eof":
                            eof=True;reason="Recording ended";return eof,got_frame,reason
                        elif kind=="error":
                            reason="Capture backend unavailable";return False,got_frame,reason
                        else:raise ValueError("invalid capture message type")
                    if len(buffer)>MAX_LINE:raise ValueError("capture buffer exceeds bound")
                now=time.monotonic()
                if last_frame is None and now-begin>self.state.settings.connect_timeout_s:
                    reason="Capture opening or first-frame timeout";break
                if last_frame is not None and now-last_frame>self.state.settings.frame_timeout_s:
                    reason="Capture frame timeout";break
                if proc.poll() is not None and not events:break
            return eof,got_frame,reason
        except (ValueError,OSError,UnicodeError,TypeError):
            return False,got_frame,"Capture protocol or source unavailable"
        finally:selector.close();self._cleanup(proc)
    def run(self):
        delay=self.state.settings.reconnect_min_s
        while not self.stop_event.is_set():
            self.state.begin_attempt()
            try:eof,got_frame,reason=self._session()
            except (OSError,subprocess.SubprocessError):eof=False;got_frame=False;reason="Capture worker could not start"
            if self.stop_event.is_set():break
            if eof and self.state.camera.kind=="file" and not self.state.camera.loop:
                self.state.source("ended","Recording intentionally ended");return
            self.state.source("reconnecting","Recording loop restart" if eof else reason)
            if got_frame:delay=self.state.settings.reconnect_min_s
            if self.stop_event.wait(delay):break
            if not got_frame:delay=min(self.state.settings.reconnect_max_s,delay*2)
        self.state.source("stopped","Service stopped")

class Fleet:
    def __init__(self,states):
        self.states={s.camera.identity:s for s in states}
        self.stop=threading.Event();self.workers=[CaptureSupervisor(s,self.stop) for s in states]
        self.heartbeat=threading.Thread(target=self._heartbeat,daemon=True,name="snow-heartbeat")
    def _heartbeat(self):
        while not self.stop.wait(.1):
            for s in self.states.values():s.tick()
    def start(self):
        self.heartbeat.start()
        for worker in self.workers:worker.start()
    def close(self):
        self.stop.set()
        for worker in self.workers:worker.join(timeout=5)
        self.heartbeat.join(timeout=2)

"""Which process sees the setting, and how long the second camera waits."""
import collections, os, subprocess, sys
CHILD = '''
import ctypes, sys, os
def there(): return bool(ctypes.windll.kernel32.GetModuleHandleW("msvcrt.dll"))
seen=[there()]
if sys.argv[1]=="old": ctypes.cdll.msvcrt
import socket
from threading import Thread
from time import monotonic
from aidetector.cli import main
seen.append(there()); main(["--ffmpeg"]); seen.append(there())
if sys.argv[2]=="fix": ctypes.cdll.msvcrt._putenv(b"OPENCV_FFMPEG_IS_THREAD_SAFE=1")
import cv2
seen.append(there())
s=socket.create_server(("127.0.0.1",0)); a=f"rtsp://127.0.0.1:{s.getsockname()[1]}/stream"
w=Thread(target=cv2.VideoCapture,args=(a,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,10000])); w.start(); c,_=s.accept()
t=monotonic(); cv2.VideoCapture("missing.mp4",cv2.CAP_FFMPEG); took=monotonic()-t
print(f"{took:6.3f} s; still busy {w.is_alive()}; msvcrt loaded at start/imported/main/cv2 {seen}"); c.close(); s.close(); w.join()
'''
from concurrent.futures import ThreadPoolExecutor
def one(case):
    r=subprocess.run([sys.executable,"-c",CHILD,*case],capture_output=True,text=True,env={**os.environ,"PYTHONPATH":"src"})
    return case,(r.stdout.strip().splitlines() or [r.stderr[-400:]])[-1],"OPENCV_FFMPEG_IS_THREAD_SAFE == 1" in r.stderr
cases=[("plain","asis")]*24+[("old","asis")]*4+[("old","fix")]*4+[("plain","fix")]*4
with ThreadPoolExecutor(4) as pool:
    for case,line,told in pool.map(one,cases): print(*case,"|",line,"| OpenCV saw the setting:",told,flush=True)
import platform; print(platform.platform(), sys.version)

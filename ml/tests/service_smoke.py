"""Exercise the independent HTTP process with the standard library only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

checkpoint,audio,output=map(Path,sys.argv[1:])
env={**os.environ,'SIMPLAY_ML_CANDIDATE':str(checkpoint)}
server=subprocess.Popen([sys.executable,'-m','simplay_ml','serve','--port','18081'],env=env,stdout=subprocess.DEVNULL)
try:
    health=None
    for _ in range(60):
        try:
            with urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=5) as response:health=json.load(response)
            break
        except OSError:
            if server.poll() is not None:raise RuntimeError('Service process exited')
            time.sleep(.5)
    assert health and health['candidate_mode']
    boundary='simplay-audio-smoke'
    body=(f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="hum.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()+audio.read_bytes()+f'\r\n--{boundary}--\r\n'.encode())
    request=urllib.request.Request('http://127.0.0.1:18081/transcribe',data=body,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
    with urllib.request.urlopen(request,timeout=60) as response:result=json.load(response)
    assert result['checkpoint_sha256']==health['checkpoint_sha256']
    assert result['engine']=='simplay-audio-model/1'
    output.write_text(json.dumps({'health':health,'transcription':result},indent=2)+'\n')
    print(json.dumps({'status':'passed','http_notes':len(result['notes']),'checkpoint_sha256':health['checkpoint_sha256']}))
finally:
    server.terminate();server.wait(timeout=10)

"""Standalone CLI: bootstrap, audit, cycle, watch, infer, and serve."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    for name in ['bootstrap','cycle','watch']:
        p=commands.add_parser(name);p.add_argument('--config',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
        p.add_argument('--manifest',type=Path);p.add_argument('--project-data',type=Path)
        if name=='cycle':p.add_argument('--force',action='store_true')
        if name=='watch':p.add_argument('--poll-seconds',type=int,default=60);p.add_argument('--once',action='store_true')
    p=commands.add_parser('audit');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path)
    p=commands.add_parser('infer');p.add_argument('--audio',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True);source.add_argument('--checkpoint',type=Path);source.add_argument('--registry',type=Path)
    p=commands.add_parser('serve');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8080)
    args=parser.parse_args()
    if args.command=='serve':
        import uvicorn
        uvicorn.run('simplay_ml.service:app',host=args.host,port=args.port);return
    if args.command=='audit':
        from .data import audit_manifest
        result=audit_manifest(args.manifest)
        if args.output:args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2));raise SystemExit(0 if result['ok'] else 1)
    if args.command=='infer':
        import librosa
        from .model import Predictor,save_midi
        from .train import resolve_registry
        checkpoint=args.checkpoint or resolve_registry(args.registry)
        predictor=Predictor(checkpoint);audio,sr=librosa.load(args.audio,sr=predictor.config.sample_rate,mono=True)
        result=predictor.transcribe(audio,sr);args.output.mkdir(parents=True,exist_ok=False)
        save_midi(result['notes'],args.output/'melody.mid');(args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'notes':len(result['notes']),'output':str(args.output),'checkpoint_sha256':predictor.sha256}));return
    from .prepare import bootstrap
    from .train import cycle
    config=json.loads(args.config.read_text());args.work.mkdir(parents=True,exist_ok=True)
    manifest=args.manifest or bootstrap(args.work,config,args.project_data)
    if args.command=='bootstrap':print(str(manifest));return
    while True:
        try:
            config=json.loads(args.config.read_text())
            result=cycle(manifest,args.work/'registry',config['training'],force=getattr(args,'force',False))
            (args.work/'worker-status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
        except Exception as exc:
            if args.command!='watch':raise
            result={'status':'failed','error':type(exc).__name__,'message':str(exc)}
            (args.work/'worker-status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
        if args.command!='watch' or args.once:return
        time.sleep(max(10,args.poll_seconds))


if __name__=='__main__':main()

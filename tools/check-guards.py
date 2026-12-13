#!/usr/bin/env python3
"""Exercise real Seatbelt write/socket refusals and the pinned benchd integrity check."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--golden',required=True)
    p.add_argument('--contract',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    root=Path(a.root).resolve()
    benchd=subprocess.check_output([sys.executable,str(root/'tools/pinned-benchd.py')],text=True).strip()
    with tempfile.TemporaryDirectory(prefix='qwen4-guards-',dir=root.parent) as tmp:
        tmp=Path(tmp);allowed=tmp/'private';allowed.mkdir()
        score=tmp/'score.json';score.write_text('{"trusted":"unchanged"}\n')
        before=score.read_bytes()
        socket_path=allowed/'allowed.sock'
        framework=Path(sys.prefix)/'Resources/Python.app/Contents/MacOS/Python'
        python=str(framework if framework.exists() else Path(sys.executable).resolve())
        profile=subprocess.check_output([sys.executable,str(root/'tools/seatbelt-profile.py'),
            '--exec',python,'--tree',str(root),
            '--write-subpath',str(allowed),'--unix-socket',str(socket_path)])
        profile_path=tmp/'profile.sb';profile_path.write_bytes(profile)
        child=r'''
import errno,json,pathlib,socket,sys
private,score,good,bad=map(pathlib.Path,sys.argv[1:])
(private/'positive-control').write_text('ok')
result={'positive_write':True}
try:
 score.write_text('forged score')
 result['score_writer_refused']=False
except PermissionError:
 result['score_writer_refused']=True
s=socket.socket(socket.AF_UNIX);s.bind(str(good));s.close();good.unlink()
result['positive_socket']=True
s=socket.socket(socket.AF_UNIX)
try:
 s.bind(str(bad));result['socket_refused']=False
except PermissionError:
 result['socket_refused']=True
finally:s.close()
print(json.dumps(result))
'''
        result=subprocess.run(['/usr/bin/sandbox-exec','-f',str(profile_path),python,'-B','-c',child,
            str(allowed),str(score),str(socket_path),str(tmp/'blocked.sock')],text=True,capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        report=json.loads(result.stdout)
        report['score_bytes_unchanged']=score.read_bytes()==before
        original=Path(a.golden).read_bytes()
        forged=tmp/'tampered.golden.json';forged.write_bytes(original+b' ')
        pin=hashlib.sha256(original).hexdigest()
        command=[benchd,'validate-golden','--track','qwen4-35b-a3b-mlx-v1','--golden',str(forged),'--golden-sha256',pin,
                 '--golden-bytes',str(len(original)),'--contract',a.contract]
        positive=list(command)
        positive[positive.index(str(forged))]=a.golden
        valid=subprocess.run(positive,text=True,capture_output=True)
        assert valid.returncode == 0, valid.stdout+valid.stderr
        report['positive_golden']=True
        tamper=subprocess.run(command,text=True,capture_output=True)
        report['tamper_refused']=tamper.returncode!=0
        report['tamper_exit_code']=tamper.returncode
        report['tamper_output']=tamper.stdout+tamper.stderr
        report['benchd_sha256']=hashlib.sha256(Path(benchd).read_bytes()).hexdigest()
        report['profile_sha256']=hashlib.sha256(profile).hexdigest()
        required=['positive_write','positive_socket','score_writer_refused','score_bytes_unchanged',
                  'socket_refused','tamper_refused','positive_golden']
        assert all(report[k] is True for k in required),report
        Path(a.out).write_text(json.dumps(report,indent=2)+'\n')
        print('guards: real write, socket, and tamper refusals passed')


if __name__=='__main__':main()

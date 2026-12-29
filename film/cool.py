"""cool.py COMMAND...   runs one heavy command without overheating the PC: waits until it is cool, then freezes the command whenever processor or graphics card get hot, and lets it go on
when both have cooled down. Lowest priority, few threads. Ends with the command's own exit code."""
import os, pathlib, signal, subprocess, sys, time
HOT, COOL = dict(cpu=87, gpu=76), dict(cpu=80, gpu=64)     # degrees: freeze at HOT, go on below COOL
LOOK = 1.5                                                 # seconds between two looks


def frozen(now, before):
    """now: degrees {cpu, gpu}; before: is it frozen already? -> should it be frozen"""
    return any(now[k] >= (COOL if before else HOT)[k] for k in now)


def degrees():
    cpu = [int((h / 'temp1_input').read_text()) / 1000 for h in pathlib.Path('/sys/class/hwmon').glob('hwmon*') if (h / 'name').read_text().strip() == 'k10temp']
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
    return {**({'cpu': max(cpu)} if cpu else {}), **({'gpu': float(gpu)} if gpu else {})}


def run(command, look=LOOK, degrees=degrees):
    while frozen(degrees(), True): time.sleep(look * 2)
    env = {**os.environ, **{k: '3' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    job = subprocess.Popen(command, env=env, start_new_session=True, preexec_fn=lambda: os.nice(15)); still, rest = False, 0.

    def end(*_): os.killpg(job.pid, signal.SIGCONT); os.killpg(job.pid, signal.SIGTERM); sys.exit(143)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(s, end)
    while True:
        try: code = job.wait(look); break
        except subprocess.TimeoutExpired: pass
        want = frozen(degrees(), still); rest += look * still
        if want != still: os.killpg(job.pid, signal.SIGSTOP if want else signal.SIGCONT); still = want
    if rest > 20: print(f'cool.py: rested {rest:.0f} s to cool down', file=sys.stderr)
    return code


if __name__ == '__main__': sys.exit(run(sys.argv[1:]))

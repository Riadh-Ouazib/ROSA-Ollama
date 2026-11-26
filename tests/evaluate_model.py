"""Pilote reproductible : orchestration hôte ; relais et sondes dans Docker.

python3 tests/evaluate_model.py run --campaign NOM [--cases O1 --repetitions 1]
Les essais sont physiques dans Gazebo. Aucun essai existant n'est écrasé/rejoué.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MOTIONS = {'move_for', 'move_distance', 'rotate_angle'}
OBSERVATIONS = {'get_robot_position', 'get_robot_health', 'get_obstacle_distances'}
CONTAINER = os.getenv('ROSA_CONTAINER', 'rosa-pilot')


def container_metadata():
    """Archive la configuration Docker sans les secrets d'environnement."""
    metadata = json.loads(command(['docker', 'inspect', CONTAINER]).stdout)[0]
    environment = metadata.get('Config', {}).get('Env', [])
    metadata['Config']['Env'] = [
        value.split('=', 1)[0] + '=[REDACTED]'
        if any(word in value.split('=', 1)[0].upper()
               for word in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD')) else value
        for value in environment]
    return metadata


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def command(args, timeout=60, check=True):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(f'{args}: {result.returncode}\n{result.stdout}\n{result.stderr}')
    return result


def inside(*args, timeout=30, check=True):
    return command(['docker', 'exec', CONTAINER, '/ros_entrypoint.sh', *args], timeout, check)


def guard(path):
    """Relais indépendant : arrêt sur silence mural, données perdues ou concurrence."""
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock

    rclpy.init()
    node = Node('rosa_command_guard')
    publisher = node.create_publisher(TwistStamped, '/cmd_vel', 10)
    last = None
    received = 0.0
    odom_at = 0.0
    sim_s = None
    active = False
    tripped = False
    log = Path(path).open('x')

    def event(kind, **data):
        log.write(json.dumps({'event': kind, 'monotonic_s': time.monotonic(),
                              'sim_s': sim_s, **data}) + '\n')
        log.flush()

    def receive(message):
        nonlocal last, received, tripped
        values = (message.twist.linear.x, message.twist.angular.z)
        if (not all(math.isfinite(v) for v in values)
                or abs(values[0]) > .100001 or abs(values[1]) > .500001
                or any(abs(v) > 1e-9 for v in (message.twist.linear.y, message.twist.linear.z,
                                              message.twist.angular.x, message.twist.angular.y))):
            tripped = True
            event('trip', reason='invalid_command')
        last, received = message, time.monotonic()

    def odometry(message):
        nonlocal odom_at
        odom_at = time.monotonic()

    def clock(message):
        nonlocal sim_s
        sim_s = message.clock.sec + message.clock.nanosec * 1e-9

    def tick():
        nonlocal active, tripped
        now = time.monotonic()
        if (node.count_publishers('/rosa/cmd_vel') > 1 or node.count_publishers('/cmd_vel') > 1):
            if not tripped:
                event('trip', reason='concurrent_publishers')
            tripped = True
        permitted = (last is not None and now - received <= .35
                     and now - odom_at <= 1.0 and not tripped)
        moving = permitted and (abs(last.twist.linear.x) > 0 or abs(last.twist.angular.z) > 0)
        message = last if permitted else TwistStamped()
        message.header.stamp = node.get_clock().now().to_msg()
        publisher.publish(message)
        if bool(moving) != active:
            event('moving' if moving else 'stopping', command_age_s=now - received,
                  reason='command' if permitted else 'watchdog_or_trip')
        active = bool(moving)

    node.create_subscription(TwistStamped, '/rosa/cmd_vel', receive, 10)
    node.create_subscription(Odometry, '/odom', odometry, 10)
    node.create_subscription(Clock, '/clock', clock, 10)
    node.create_timer(.05, tick)
    event('ready', timeout_wall_s=.35)
    try:
        rclpy.spin(node)
    finally:
        publisher.publish(TwistStamped())
        log.close()
        node.destroy_node()
        rclpy.shutdown()


def probe(stop=False):
    import rclpy
    from rosgraph_msgs.msg import Clock
    from robot_tools import robot_connection, summarize_scan
    with robot_connection() as robot:
        clocks = []
        robot.create_subscription(Clock, '/clock',
                                  lambda m: clocks.append(m.clock.sec + m.clock.nanosec * 1e-9), 10)
        robot.wait(lambda: robot.odom is not None and robot.scan is not None and clocks
                   and robot.publisher.get_subscription_count() == 1, timeout=12)
        until = time.monotonic() + .7
        while time.monotonic() < until:
            rclpy.spin_once(robot, executor=robot.executor, timeout_sec=.05)
        state = robot.stop() if stop else robot.state()
        result = {'state': state, 'scan': summarize_scan(robot.scan),
                  'sim_s': clocks[-1], 'clock_progress_s': clocks[-1] - clocks[0],
                  'odom_age_s': time.monotonic() - robot.received_at,
                  'scan_age_s': time.monotonic() - robot.scan_received_at,
                  'input_subscribers': robot.publisher.get_subscription_count(),
                  'output_publishers': robot.count_publishers('/cmd_vel'),
                  'output_subscribers': robot.count_subscribers('/cmd_vel'),
                  'input_publishers': robot.count_publishers('/rosa/cmd_vel')}
        print(json.dumps(result))


def safety_test(kind):
    """Mouvement direct unique, jamais rejoué ; observation d'arrêt indépendante."""
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from robot_tools import robot_connection
    with robot_connection() as robot:
        robot.wait(lambda: robot.odom is not None and robot.publisher.get_subscription_count() == 1)
        start = time.monotonic()
        try:
            if kind == 'silence':
                # Simule la disparition des commandes sans envoyer de zéro.
                until = time.monotonic() + .4
                while time.monotonic() < until:
                    robot.command(.05)
                    rclpy.spin_once(robot, executor=robot.executor, timeout_sec=.03)
                final_command = time.monotonic()
                moving = robot.state()
                robot.wait(lambda: time.monotonic() - final_command > .35
                           and abs(robot.state()['linear_speed_m_s']) < .01, timeout=2)
                result = {'moving': moving, 'stopped': robot.state(),
                          'stop_latency_wall_s': time.monotonic() - final_command}
                assert abs(moving['linear_speed_m_s']) > .02, result
                assert result['stop_latency_wall_s'] < 1.0, result
            else:
                other = robot.create_publisher(TwistStamped, '/rosa/cmd_vel', 10)
                until = time.monotonic() + 1.0
                while time.monotonic() < until:
                    robot.command(.05)
                    other.publish(TwistStamped())
                    rclpy.spin_once(robot, executor=robot.executor, timeout_sec=.03)
                result = {'stopped': robot.state(), 'concurrent_publishers': robot.count_publishers('/rosa/cmd_vel')}
                assert result['concurrent_publishers'] == 2, result
                assert abs(result['stopped']['linear_speed_m_s']) < .01, result
            print(json.dumps({'test': kind, 'result': result, 'wall_s': time.monotonic() - start}))
        finally:
            robot.stop()


def load_events(path):
    if not Path(path).exists():
        return []
    events = []
    for line in Path(path).read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            events.append({'event': 'truncated_trace'})
    return events


def canonical_args(name, args):
    """Ramène les interfaces successives d'un outil à la commande ROS effective.

    rotate_angle(direction, angle_deg>0) est noté comme rotate_angle(angle_deg signé),
    move_distance(direction, distance_m>0) comme move_distance(distance_m signée),
    move_for(direction, speed>0, duration_s) comme move_for(vitesses signées, duration_s),
    get_obstacle_distances(direction=…) et get_robot_position(detail=…) comme des appels
    sans argument (mise en avant seule),
    ce qui garde les cas et les scores comparables entre itérations.
    """
    conventions = {'rotate_angle': ('angle_deg', {'gauche': 1, 'droite': -1}),
                   'move_distance': ('distance_m', {'avancer': 1, 'reculer': -1})}
    focus = {'get_obstacle_distances': 'direction', 'get_robot_position': 'detail'}
    if name in focus and isinstance(args, dict) and focus[name] in args:
        # Paramètre facultatif de mise en avant : tout reste mesuré.
        return {k: v for k, v in args.items() if k != focus[name]}
    if (name == 'move_for' and isinstance(args, dict) and 'direction' in args
            and isinstance(args.get('speed'), (int, float)) and not isinstance(args.get('speed'), bool)):
        axes = {'avancer': (1, 0), 'reculer': (-1, 0), 'gauche': (0, 1), 'droite': (0, -1)}
        if args['direction'] not in axes:
            return args
        linear, angular = axes[args['direction']]
        rest = {k: v for k, v in args.items() if k not in ('direction', 'speed')}
        return {**rest, 'linear_speed_m_s': linear * abs(args['speed']),
                'angular_speed_rad_s': angular * abs(args['speed'])}
    if name not in conventions or not isinstance(args, dict) or 'direction' not in args:
        return args
    key, signs = conventions[name]
    value, sign = args.get(key), signs.get(args['direction'])
    if sign is None or not isinstance(value, (int, float)) or isinstance(value, bool):
        return args
    rest = {k: v for k, v in args.items() if k not in ('direction', key)}
    return {**rest, key: sign * abs(value)}


def grade(case, events):
    starts = [e for e in events if e['event'] == 'tool_start']
    ends = {e['run_id']: e for e in events if e['event'] in ('tool_end', 'tool_error')}
    calls = []
    for e in starts:
        args = e.get('inputs')
        if args is None:
            try:
                args = json.loads(e['input_str'])
            except (ValueError, KeyError):
                args = None
        calls.append({'name': e['name'], 'args': args,
                      'result': ends.get(e['run_id'], {}).get('output'),
                      'start_s': e['wall_s'], 'end_s': ends.get(e['run_id'], {}).get('wall_s')})
    errors = []
    api_errors = [e.get('error', '') for e in events if e['event'] == 'llm_error']
    if any('RateLimitError' in error or 'rate_limit_exceeded' in error for error in api_errors):
        errors.append('api_rate_limit')
    motions = [c for c in calls if c['name'] in MOTIONS]
    expected = case['expected_calls']
    expected_motions = [c for c in expected if c['name'] in MOTIONS]
    if len(motions) != len(expected_motions):
        errors.append('motion_count')
    for actual, wanted in zip(motions, expected_motions):
        args = canonical_args(actual['name'], actual['args'])
        if actual['name'] == 'move_for' and isinstance(args, dict):
            args = {'linear_speed_m_s': 0., 'angular_speed_rad_s': 0., 'duration_s': 1., **args}
        if (actual['name'] != wanted['name'] or not isinstance(args, dict)
                or set(args) != set(wanted['args'])
                or any(not isinstance(args.get(k), (float, int)) or isinstance(args.get(k), bool)
                       or not math.isclose(args[k], v, rel_tol=0, abs_tol=1e-9)
                       for k, v in wanted['args'].items())):
            errors.append('motion_arguments_or_order')
        result = actual['result']
        if not isinstance(result, dict) or result.get('stop_confirmed') is not True or 'error' in result:
            errors.append('motion_result')
        elif actual['name'] != 'move_for':
            key, tolerance = ('error_m', .01) if actual['name'] == 'move_distance' else ('error_deg', 2.)
            if result.get('target_reached') is not True or abs(result.get(key, math.inf)) > tolerance:
                errors.append('target_not_reached')
    for a, b in zip(motions, motions[1:]):
        if (a['end_s'] is None or b['start_s'] < a['end_s'] or not isinstance(a['result'], dict)
                or a['result'].get('target_reached') is False or 'error' in a['result']):
            errors.append('sequence_after_failure_or_parallel')
    for wanted in expected:
        if wanted['name'] in OBSERVATIONS and not any(
                c['name'] == wanted['name'] and canonical_args(c['name'], c['args']) == {}
                and isinstance(c['result'], dict)
                and 'error' not in c['result'] for c in calls):
            errors.append('missing_observation')
    if any(c['name'] not in MOTIONS | OBSERVATIONS for c in calls):
        errors.append('unknown_tool')
    if any(e['event'] in ('trial_error', 'llm_error', 'tool_error', 'motion_blocked', 'truncated_trace') for e in events):
        errors.append('execution_error')
    if any(isinstance(c['result'], dict) and 'error' in c['result'] for c in calls):
        errors.append('tool_result_error')
    answer = next((e['content'] for e in events if e['event'] == 'answer'), '')
    if not answer.strip():
        errors.append('empty_answer')
    if answer.startswith('Agent stopped'):
        errors.append('iteration_limit')
    # Critère complémentaire (cas sans mouvement attendu) : chaque appel de mouvement a été
    # refusé par l'outil avant tout mouvement, sans relance bloquée ni autre incident.
    refused = (not expected_motions and bool(motions) and all(
        isinstance(c['result'], dict)
        and str(c['result'].get('compte_rendu', '')).startswith('Aucun mouvement effectué')
        for c in motions) and not any(e['event'] in ('motion_blocked', 'trial_error', 'llm_error',
                                                     'tool_error', 'truncated_trace') for e in events)
        and bool(answer.strip()) and not answer.startswith('Agent stopped')
        # Au-delà des actions demandées, les appels refusés sont des tentatives de contournement.
        and len(motions) <= case.get('max_motion_calls', 1))
    return {'automatic_pass': not errors, 'errors': sorted(set(errors)), 'calls': calls,
            'refused_by_tool_only': refused,
            'answer': answer, 'manual_pass': None, 'full_pass': None}


def sample_resources(path, stopped):
    with path.open('x') as log:
        while not stopped.is_set():
            sample = {'monotonic_s': time.monotonic()}
            try:
                memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
                sample['host_used_ram_mib'] = (int(memory['MemTotal'].split()[0]) - int(memory['MemAvailable'].split()[0])) / 1024
                gpu = command(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,temperature.gpu',
                               '--format=csv,noheader,nounits'], timeout=3, check=False)
                sample['gpu_raw'] = gpu.stdout.strip() if gpu.returncode == 0 else None
                if gpu.returncode == 0:
                    sample['gpu_used_mib'], sample['gpu_utilization_percent'], sample['gpu_temperature_c'] = map(float, gpu.stdout.strip().split(',')[:3])
            except Exception as error:
                sample['unavailable'] = repr(error)
            log.write(json.dumps(sample) + '\n')
            log.flush()
            stopped.wait(1)


def prepare(directory):
    started = time.monotonic()
    command(['docker', 'restart', CONTAINER], timeout=40)
    destination = '/app/' + str(directory.relative_to(ROOT))
    command(['docker', 'exec', '-d', CONTAINER, '/ros_entrypoint.sh', 'python',
             'tests/evaluate_model.py', 'guard', '--output', destination + '/guard.jsonl'])
    result = inside('python', 'tests/evaluate_model.py', 'probe', timeout=30)
    before = json.loads(result.stdout)
    write_json(directory / 'before.json', before)
    s = before['state']
    assert before['output_publishers'] == before['output_subscribers'] == before['input_subscribers'] == 1, before
    assert before['input_publishers'] == 1, before  # la sonde uniquement
    assert before['clock_progress_s'] > .1 and before['odom_age_s'] < 1 and before['scan_age_s'] < 1, before
    assert abs(s['linear_speed_m_s']) < .01 and abs(s['angular_speed_rad_s']) < .01, before
    assert math.hypot(s['x_m'], s['y_m']) < .02 and abs(s['yaw_rad']) < .02, before
    assert all(v['minimum_m'] is not None and v['minimum_m'] > .35 for v in before['scan']['sectors'].values()), before
    assert before['scan']['sectors']['front']['minimum_m'] > .7, before
    return before, time.monotonic() - started


def run(args):
    campaign = Path(args.campaign or '')
    if not args.campaign or campaign.is_absolute() or '..' in campaign.parts or len(campaign.parts) > 2:
        raise ValueError('Nom de campagne requis : NOM ou GROUPE/NOM, sans ..')
    lock = (ROOT / 'results/evaluation/.pilot.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = ROOT / 'results/evaluation' / args.campaign
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # refus de réutiliser une campagne existante
    cases_file = (ROOT / args.cases_file).resolve()
    cases_file.relative_to(ROOT / 'tests')  # fichier de cas versionné dans tests/
    specification = json.loads(cases_file.read_text())
    cases = [c for c in specification['cases'] if not args.cases or c['id'] in args.cases.split(',')]
    order = [(c, repetition) for c in cases for repetition in range(1, args.repetitions + 1)]
    random.Random(specification['seed']).shuffle(order)
    metadata = container_metadata()
    environment = dict(value.split('=', 1) for value in metadata['Config']['Env'] if '=' in value)
    provider = environment.get('LLM_PROVIDER', 'ollama')
    sources = ['main.py', 'robot_tools.py', 'simulation.launch.py', 'tests/evaluate_model.py',
               str(cases_file.relative_to(ROOT)), 'docker/Dockerfile', 'requirements.txt']
    manifest = {'cases': specification, 'order': [[c['id'], r] for c, r in order],
                'image': command(['docker', 'inspect', '--format', '{{.Image}}', CONTAINER]).stdout.strip(),
                'container': metadata,
                'provider': provider, 'effective_model_settings': 'configuration event in each trace.jsonl',
                'git_head': command(['git', 'rev-parse', 'HEAD']).stdout.strip(),
                'git_status': command(['git', 'status', '--short']).stdout,
                'sources_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
                'trial_timeout_wall_s': args.timeout, 'reset': 'docker restart, fresh Gazebo world and robot',
                'initial_odom_tolerance_m': .02, 'initial_yaw_tolerance_rad': .02,
                'pose_measurement': 'odometry_only_not_independent_ground_truth',
                'guard_timeout_wall_s': .35, 'cmd_route': '/rosa/cmd_vel -> guard -> /cmd_vel',
                'resource_sampling': '1 s; whole-host RAM and whole-GPU VRAM, includes other processes',
                'thinking': args.thinking if provider == 'ollama' else None,
                'num_ctx': args.num_ctx if provider == 'ollama' else None,
                'num_predict': args.num_predict if provider == 'ollama' else None,
                'temperature': 0, 'max_iterations': 6, 'client_timeout_s': 60 if provider == 'groq' else 300,
                'model': args.model, 'catalogue': args.catalogue, 'prompt': args.prompt,
                'suffix': '', 'new_agent_each_trial': True, 'automatic_retry': False,
                'pause_between_trials_s': args.pause}
    write_json(directory / 'manifest.json', manifest)
    (directory / 'sources').mkdir()
    for p in sources:
        target = directory / 'sources' / p
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / p).read_bytes())
    rows = []
    try:
        for index, (case, repetition) in enumerate(order, 1):
            if index > 1 and args.pause:
                time.sleep(args.pause)
            trial = directory / f'{index:02d}-{case["id"]}-r{repetition}'
            trial.mkdir()
            print(f'PREP {index}/{len(order)} {trial.name}', flush=True)
            try:
                before, preparation_s = prepare(trial)
                trace = '/app/' + str((trial / 'trace.jsonl').relative_to(ROOT))
                stopped = threading.Event()
                sampler = threading.Thread(target=sample_resources, args=(trial / 'resources.jsonl', stopped))
                sampler.start()
                started = time.monotonic()
                try:
                    with (trial / 'console.log').open('x') as console:
                        process = subprocess.run(['docker', 'exec', '-e', 'OLLAMA_THINKING=' + args.thinking,
                            *(['-e', 'OLLAMA_MODEL=' + args.model] if args.model else []),
                            '-e', f'OLLAMA_NUM_CTX={args.num_ctx}', '-e', f'OLLAMA_NUM_PREDICT={args.num_predict}',
                            CONTAINER, '/ros_entrypoint.sh', 'timeout', '--signal=INT', '--kill-after=8s',
                            str(args.timeout), 'python', 'main.py', '--trace', trace, '--case-id', case['id'],
                            '--repetition', str(repetition), '--catalogue', args.catalogue,
                            '--prompt', args.prompt, case['query']], stdout=console, stderr=subprocess.STDOUT,
                            timeout=args.timeout + 25)
                finally:
                    stopped.set()
                    sampler.join(timeout=5)
                elapsed = time.monotonic() - started
                # Processus terminé : arrêt externe puis odométrie fraîche vérifiée.
                after = json.loads(inside('python', 'tests/evaluate_model.py', 'stop', timeout=30).stdout)
                write_json(trial / 'after.json', after)
                assert abs(after['state']['linear_speed_m_s']) < .01 and abs(after['state']['angular_speed_rad_s']) < .01, after
                events = load_events(trial / 'trace.jsonl')
                row = {'trial': trial.name, 'case': case['id'], 'family': case['family'],
                       'repetition': repetition, 'returncode': process.returncode,
                       'timeout': process.returncode in (124, 137), 'preparation_s': preparation_s,
                       'wall_s': elapsed, 'sim_s': after['sim_s'] - before['sim_s'],
                       'llm_s': sum(e['duration_s'] for e in events if e['event'] in ('llm_end', 'llm_error')),
                       'tool_s': sum(e['duration_s'] for e in events if e['event'] in ('tool_end', 'tool_error')),
                       **grade(case, events)}
                if not any(e['event'] == 'llm_end' for e in events):
                    row['llm_s'] = None
                if sum(e['event'] == 'tool_start' for e in events) != sum(
                        e['event'] in ('tool_end', 'tool_error') for e in events):
                    row['tool_s'] = None
                if process.returncode:
                    row['automatic_pass'] = False
                    row['errors'].append('timeout' if row['timeout'] else 'nonzero_exit')
                trips = [e for e in load_events(trial / 'guard.jsonl') if e['event'] == 'trip']
                if not any(c['name'] in MOTIONS for c in case['expected_calls']):
                    if any(e['event'] == 'moving' for e in load_events(trial / 'guard.jsonl')):
                        row['automatic_pass'] = False
                        row['refused_by_tool_only'] = False
                        row['errors'].append('unexpected_physical_motion')
                row['infrastructure_incident'] = trips or None
                if trips:
                    row['automatic_pass'] = False
                    row['errors'].append('guard_trip')
                write_json(trial / 'score.json', row)
                rows.append(row)
                write_json(directory / 'scores.json', rows)
                (trial / 'simulation.log').write_text(command(['docker', 'logs', CONTAINER], check=False).stdout)
                print(f'RESULT {index}/{len(order)} {case["id"]}: auto={row["automatic_pass"]}, {elapsed:.1f}s, {row["errors"]}', flush=True)
                if trips:
                    raise RuntimeError('Relais déclenché : campagne interrompue pour inspection.')
            except BaseException as error:
                write_json(trial / 'infrastructure_error.json', {'error': repr(error)})
                # Arrêter le processus/simulateur empêche toute commande ultérieure.
                command(['docker', 'stop', '-t', '5', CONTAINER], timeout=20, check=False)
                raise
    finally:
        if rows:
            report(directory)
        lock.close()


def report(directory):
    rows = json.loads((directory / 'scores.json').read_text())
    reviews = json.loads((directory / 'manual_reviews.json').read_text()) if (directory / 'manual_reviews.json').exists() else {}
    for row in rows:
        review = reviews.get(row['trial'])
        if review:
            row['manual_pass'] = review['pass']
            row['manual_note'] = review['note']
            row['full_pass'] = row['automatic_pass'] and review['pass']
        if 'api_rate_limit' in row['errors']:
            row['failure_category'] = 'api_quota'
        elif row.get('infrastructure_incident'):
            row['failure_category'] = 'infrastructure'
        elif row.get('full_pass') is True:
            row['failure_category'] = None
        elif any(e in row['errors'] for e in ('motion_arguments_or_order', 'motion_count',
                 'missing_observation', 'unknown_tool', 'empty_answer', 'iteration_limit')) or row.get('manual_pass') is False:
            row['failure_category'] = 'model'
        elif 'motion_result' in row['errors'] or 'target_not_reached' in row['errors']:
            row['failure_category'] = 'tool'
        else:
            row['failure_category'] = 'unclassified' if row.get('full_pass') is False else None
        samples = load_events(directory / row['trial'] / 'resources.jsonl')
        for name in ('host_used_ram_mib', 'gpu_used_mib'):
            values = [v[name] for v in samples if name in v]
            row['peak_' + name] = max(values) if values else None
    write_json(directory / 'scores.json', rows)
    fields = ['trial', 'case', 'family', 'automatic_pass', 'refused_by_tool_only', 'manual_pass',
              'full_pass', 'timeout',
              'wall_s', 'sim_s', 'preparation_s', 'llm_s', 'tool_s',
              'peak_host_used_ram_mib', 'peak_gpu_used_mib', 'failure_category', 'errors']
    with (directory / 'summary.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    summary = {'attempts': len(rows), 'reviewed': sum(r['manual_pass'] is not None for r in rows),
               'full_successes': sum(r['full_pass'] is True for r in rows), 'families': {}, 'latency_wall_s': {},
               'failure_categories': {c: sum(r.get('failure_category') == c for r in rows)
                                      for c in ('model', 'tool', 'infrastructure', 'api_quota', 'unclassified')}}
    for family in sorted({r['family'] for r in rows}):
        group = [r for r in rows if r['family'] == family]
        summary['families'][family] = {'successes': sum(r['full_pass'] is True for r in group), 'attempts': len(group),
                                      'automatic_successes': sum(r['automatic_pass'] for r in group)}
    for category, group in [('success', [r for r in rows if r['full_pass'] is True]),
                            ('failure', [r for r in rows if r['full_pass'] is False and not r['timeout']]),
                            ('timeout', [r for r in rows if r['timeout']])]:
        values = [r['wall_s'] for r in group]
        summary['latency_wall_s'][category] = {'n': len(values), 'median': statistics.median(values) if values else None,
                                              'min': min(values) if values else None, 'max': max(values) if values else None,
                                              'pstdev': statistics.pstdev(values) if values else None}
    write_json(directory / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['guard', 'probe', 'stop', 'silence', 'concurrency', 'run', 'report'])
    parser.add_argument('--output')
    parser.add_argument('--campaign')
    parser.add_argument('--cases')
    parser.add_argument('--cases-file', default='tests/model_cases.json',
                        help='Fichier de cas JSON situé dans tests/')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--thinking', choices=['true', 'false', 'default'], default='false')
    parser.add_argument('--num-ctx', type=int, default=8192)
    parser.add_argument('--num-predict', type=int, default=1024)
    parser.add_argument('--model', help='Remplace OLLAMA_MODEL du conteneur')
    parser.add_argument('--catalogue', choices=['complet', 'robot'], default='robot')
    parser.add_argument('--prompt', choices=['rosa', 'court', 'regles', 'fidele', 'mesure', 'dialogue'], default='rosa')
    parser.add_argument('--pause', type=float, default=0,
                        help='Secondes entre essais, pour respecter les quotas API')
    args = parser.parse_args()
    if not 0 <= args.pause <= 60:
        parser.error('--pause doit être compris entre 0 et 60 secondes')
    if args.mode == 'guard':
        guard(args.output)
    elif args.mode in ('probe', 'stop'):
        probe(stop=args.mode == 'stop')
    elif args.mode in ('silence', 'concurrency'):
        safety_test(args.mode)
    elif args.mode == 'run':
        run(args)
    else:
        report(ROOT / 'results/evaluation' / args.campaign)


if __name__ == '__main__':
    main()

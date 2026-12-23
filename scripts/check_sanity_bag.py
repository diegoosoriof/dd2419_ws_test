#!/usr/bin/env python3
"""Offline sanity check of a DD2419 robot rosbag (odometry, lidar, RealSense).

Usage (from the workspace root):

    pixi run python scripts/check_sanity_bag.py bags/sneezy/sanity_check
    pixi run python scripts/check_sanity_bag.py BAG --out OUT_DIR --hall-width 2.0

Writes ``report.md`` and a set of PNG figures to OUT_DIR (default:
``<bag>/report``) and prints the summary table.

What is checked
---------------
1. Topic health: rate, jitter, gaps, header-stamp monotonicity and latency.
2. Encoders / motors: delta fields vs. tick totals, wheel direction vs. duty.
3. IMU: gravity magnitude, gyro bias and noise while standing still.
4. Odometry: no jumps; yaw from /odom vs. encoder-only yaw vs. raw-gyro yaw
   (gives an effective wheel-base estimate); /odom vs. /tf agreement.
5. Lidar, *without* trusting odometry: valid-beam ratio and per-beam range
   noise while the robot stands still.
6. Lidar, *with* odometry: all scans accumulated in ``odom``.  Sharpness is
   measured two ways: (a) cross-time consistency = distance from each point to
   the map built from scans taken >5 s earlier/later, (b) hallway model =
   dominant wall direction, cross-section peak width and hall width, plus the
   per-scan wall angle/offset over time (reveals yaw drift and lateral drift).
7. RealSense: points per cloud, floor-plane fit (camera pitch/roll/height vs.
   the static TF), accumulated map and hallway profile.
8. Lidar vs. RealSense per frame (odometry-independent extrinsic check): the
   RealSense slice at lidar height is compared to the time-closest scan, and
   the relative yaw that best aligns them is estimated.
"""

import argparse
import math
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import rosbag2_py  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from rosidl_runtime_py.utilities import get_message  # noqa: E402

# ----------------------------------------------------------------------------
# Expectations. Rates come from src/robp_launch/launch/*.yaml.
# ----------------------------------------------------------------------------
EXPECTED_HZ = {
    '/lidar/scan': 10.0,                    # lidar_launch.yaml scan_frequency
    '/realsense/depth/color/points': 6.0,   # realsense_launch.yaml depth_profile
    '/realsense/depth/camera_info': 6.0,
    '/phidgets/motor/encoders': 20.0,       # robp_phidgets encoders_data_rate
    '/odom': 20.0,                          # one per encoder message
    '/tf': 20.0,
    '/phidgets/imu/data_raw': 250.0,        # phidgets spatial default 4 ms
    '/phidgets/motor/duty_cycles': None,    # depends on wheel_controller rate
}
TOPIC_LIDAR = '/lidar/scan'
TOPIC_CLOUD = '/realsense/depth/color/points'
TOPIC_ENC = '/phidgets/motor/encoders'
TOPIC_DUTY = '/phidgets/motor/duty_cycles'
TOPIC_IMU = '/phidgets/imu/data_raw'
TOPIC_ODOM = '/odom'

# Odometry params used for the encoder-only re-computation (overridden by
# src/odometry/config/odometry.yaml if it can be read).
ODOM_DEFAULTS = dict(wheel_radius=0.0475, base=0.30793, ticks_per_rev=3072)
BASE_LINK_HEIGHT = 0.04921   # map->odom z in static_transforms.launch.py

PASS, WARN, FAIL, INFO = 'PASS', 'WARN', 'FAIL', 'INFO'


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def stamp_sec(s):
    return s.sec + s.nanosec * 1e-9


def quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def voxel_downsample(pts, voxel):
    """Keep one point per voxel (first occurrence)."""
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    lin = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    _, idx = np.unique(lin, return_index=True)
    return pts[idx]


def stationary_intervals(t, moving, min_len):
    """Return [(t0, t1)] where ``moving`` is False for at least ``min_len`` s."""
    out, start = [], None
    for ti, mv in zip(t, moving):
        if not mv and start is None:
            start = ti
        elif mv and start is not None:
            if ti - start >= min_len:
                out.append((start, ti))
            start = None
    if start is not None and t[-1] - start >= min_len:
        out.append((start, t[-1]))
    return out


def in_intervals(t, intervals):
    m = np.zeros(len(t), bool)
    for a, b in intervals:
        m |= (t >= a) & (t <= b)
    return m


class Results:
    """Collects check rows for the summary table."""

    def __init__(self):
        self.rows = []
        self.notes = defaultdict(list)

    def add(self, section, name, value, expected, status):
        self.rows.append((section, name, value, expected, status))

    def note(self, section, text):
        self.notes[section].append(text)


def grade_ratio(measured, expected, ok=0.15, warn=0.40):
    err = abs(measured - expected) / expected
    return PASS if err <= ok else (WARN if err <= warn else FAIL)


# ----------------------------------------------------------------------------
# Static TF tree
# ----------------------------------------------------------------------------
class StaticTF:
    def __init__(self):
        self.edges = {}   # child -> (parent, 4x4 parent_T_child)

    def add(self, tr):
        t, q = tr.transform.translation, tr.transform.rotation
        T = np.eye(4)
        T[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w)
        T[:3, 3] = [t.x, t.y, t.z]
        self.edges[tr.child_frame_id] = (tr.header.frame_id, T)

    def lookup(self, target, source):
        """Return target_T_source (4x4) by walking up from source."""
        T, f = np.eye(4), source
        while f != target:
            if f not in self.edges:
                raise KeyError(f'no static path {source} -> {target} (stuck at {f})')
            parent, M = self.edges[f]
            T = M @ T
            f = parent
        return T


# ----------------------------------------------------------------------------
# Pose track (odom -> base_link) with interpolation
# ----------------------------------------------------------------------------
class PoseTrack:
    def __init__(self, t, x, y, yaw):
        order = np.argsort(t)
        self.t = np.asarray(t)[order]
        self.x = np.asarray(x)[order]
        self.y = np.asarray(y)[order]
        self.yaw = np.unwrap(np.asarray(yaw)[order])

    def at(self, tq):
        tq = np.asarray(tq)
        valid = (tq >= self.t[0]) & (tq <= self.t[-1])
        return (np.interp(tq, self.t, self.x), np.interp(tq, self.t, self.y),
                np.interp(tq, self.t, self.yaw), valid)


# ----------------------------------------------------------------------------
# Bag reading (single pass)
# ----------------------------------------------------------------------------
def read_bag(path, args):
    reader = rosbag2_py.SequentialReader()
    storage_id = 'mcap' if any(f.endswith('.mcap') for f in os.listdir(path)) else 'sqlite3'
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage_id),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_cls = {}
    for name, typ in types.items():
        try:
            msg_cls[name] = get_message(typ)
        except (AttributeError, ModuleNotFoundError, ValueError) as e:
            print(f'  ! cannot load type {typ} for {name}: {e}', file=sys.stderr)

    d = dict(types=types, recv=defaultdict(list), stamp=defaultdict(list),
             enc=[], duty=[], imu=[], odom=[], tf=[], scans=[], clouds=[],
             cloud_frame=None, scan_meta=None, static=StaticTF(), cloud_raw_n=[])
    n_cloud = 0
    t0 = time.time()
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        t_recv = t_ns * 1e-9
        d['recv'][topic].append(t_recv)
        if topic not in msg_cls:
            continue
        if topic == TOPIC_CLOUD:
            n_cloud += 1
            if (n_cloud - 1) % args.cloud_stride:
                d['stamp'][topic].append(np.nan)   # keep arrays aligned
                continue
        msg = deserialize_message(data, msg_cls[topic])
        hdr = getattr(msg, 'header', None)
        d['stamp'][topic].append(stamp_sec(hdr.stamp) if hdr is not None else np.nan)

        if topic == TOPIC_ENC:
            d['enc'].append((stamp_sec(msg.header.stamp), msg.encoder_left, msg.encoder_right,
                             msg.delta_encoder_left, msg.delta_encoder_right))
        elif topic == TOPIC_DUTY:
            d['duty'].append((t_recv, msg.duty_cycle_left, msg.duty_cycle_right))
        elif topic == TOPIC_IMU:
            a, g = msg.linear_acceleration, msg.angular_velocity
            d['imu'].append((stamp_sec(msg.header.stamp), g.x, g.y, g.z, a.x, a.y, a.z))
        elif topic == TOPIC_ODOM:
            p = msg.pose.pose
            d['odom'].append((stamp_sec(msg.header.stamp), p.position.x, p.position.y,
                              quat_to_yaw(p.orientation), msg.twist.twist.linear.x,
                              msg.twist.twist.angular.z))
        elif topic == '/tf':
            for tr in msg.transforms:
                if tr.header.frame_id == 'odom' and tr.child_frame_id == 'base_link':
                    tt = tr.transform
                    d['tf'].append((stamp_sec(tr.header.stamp), tt.translation.x,
                                    tt.translation.y, quat_to_yaw(tt.rotation)))
        elif topic == '/tf_static':
            for tr in msg.transforms:
                d['static'].add(tr)
        elif topic == TOPIC_LIDAR:
            if d['scan_meta'] is None:
                d['scan_meta'] = dict(frame=msg.header.frame_id, angle_min=msg.angle_min,
                                      angle_inc=msg.angle_increment, n=len(msg.ranges),
                                      time_inc=msg.time_increment, scan_time=msg.scan_time,
                                      range_min=msg.range_min, range_max=msg.range_max)
            if len(msg.ranges) == d['scan_meta']['n']:
                d['scans'].append((stamp_sec(msg.header.stamp),
                                   np.asarray(msg.ranges, dtype=np.float32)))
        elif topic == TOPIC_CLOUD:
            d['cloud_frame'] = msg.header.frame_id
            pts = cloud_xyz(msg)
            d['cloud_raw_n'].append((stamp_sec(msg.header.stamp), len(pts)))
            r = np.linalg.norm(pts, axis=1)
            pts = pts[(r > 0.1) & (r < args.rs_max_range)]
            d['clouds'].append((stamp_sec(msg.header.stamp),
                                voxel_downsample(pts, args.voxel).astype(np.float32)))
            if len(d['clouds']) % 100 == 0:
                print(f'  ... {len(d["clouds"])} clouds ({time.time() - t0:.0f} s)')
    print(f'  bag read in {time.time() - t0:.1f} s')
    return d


def cloud_xyz(msg):
    off = {f.name: f.offset for f in msg.fields}
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                   'offsets': [off['x'], off['y'], off['z']], 'itemsize': msg.point_step})
    arr = np.frombuffer(memoryview(msg.data), dtype=dt, count=msg.width * msg.height)
    pts = np.stack([arr['x'], arr['y'], arr['z']], axis=1)
    return pts[np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 0)]


# ----------------------------------------------------------------------------
# 1. Topic health
# ----------------------------------------------------------------------------
def check_topics(d, R, out):
    sec = 'Topics'
    names = sorted(d['recv'], key=lambda n: (n not in EXPECTED_HZ, n))
    plot_topics = [n for n in names if n != '/tf_static']
    fig, axes = plt.subplots(len(plot_topics), 1, figsize=(11, 1.9 * len(plot_topics)),
                             sharex=True, squeeze=False)
    t_ref = min(v[0] for v in d['recv'].values())
    table = []
    for ax, name in zip(axes[:, 0], plot_topics):
        recv = np.asarray(d['recv'][name])
        st = np.asarray(d['stamp'].get(name, []), float)
        st = st[np.isfinite(st)] if len(st) else st
        if len(recv) < 3:
            continue
        dt = np.diff(recv)
        hz = (len(recv) - 1) / (recv[-1] - recv[0])
        med = np.median(dt)
        exp = EXPECTED_HZ.get(name)
        gap_thr = 3.0 / exp if exp else 3.0 * med
        n_gaps = int((dt > gap_thr).sum())
        stamp_hz = np.nan
        nonmono = 0
        lat = np.nan
        if len(st) > 2:
            sdt = np.diff(st)
            nonmono = int((sdt <= 0).sum())
            stamp_hz = (len(st) - 1) / (st[-1] - st[0]) if st[-1] > st[0] else np.nan
            if len(st) == len(recv):
                lat = float(np.median(recv - st))
        table.append((name, len(recv), hz, stamp_hz, 1.0 / med, dt.std() * 1e3,
                      dt.max(), n_gaps, nonmono, lat))
        if exp:
            R.add(sec, f'{name} rate', f'{hz:.2f} Hz', f'{exp:g} Hz', grade_ratio(hz, exp))
            st_gap = PASS if dt.max() < gap_thr else (WARN if dt.max() < 1.0 else FAIL)
            R.add(sec, f'{name} max gap', f'{dt.max() * 1e3:.0f} ms ({n_gaps} gaps)',
                  f'< {gap_thr * 1e3:.0f} ms', st_gap)
        if nonmono:
            R.add(sec, f'{name} header stamps', f'{nonmono} non-increasing', '0', WARN)
        ax.plot(recv[1:] - t_ref, dt * 1e3, '.', ms=2, label='receive time')
        if len(st) == len(recv):
            ax.plot(recv[1:] - t_ref, np.diff(st) * 1e3, '.', ms=1.5, alpha=0.5,
                    label='header stamp')
        if exp:
            ax.axhline(1e3 / exp, color='g', lw=0.8, ls='--', label='expected')
        ax.set_ylabel('dt [ms]')
        ax.set_title(f'{name}: {hz:.2f} Hz', fontsize=9, loc='left')
        ax.set_ylim(0, 2.5e3 / exp if exp else 2.5 * med * 1e3)
        ax.legend(fontsize=7, loc='upper right', markerscale=4)
    axes[-1, 0].set_xlabel('bag time [s]')
    fig.tight_layout()
    fig.savefig(os.path.join(out, '01_topic_rates.png'), dpi=110)
    plt.close(fig)

    lines = ['| topic | msgs | recv Hz | stamp Hz | 1/median dt | jitter std [ms] | max gap [s]'
             ' | gaps | non-mono stamps | median latency recv-stamp [ms] |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for (n, c, hz, shz, mhz, jit, mg, ng, nm, lat) in table:
        lines.append(f'| `{n}` | {c} | {hz:.2f} | {shz:.2f} | {mhz:.2f} | {jit:.1f} | {mg:.3f}'
                     f' | {ng} | {nm} | {lat * 1e3:.0f} |')
    R.note(sec, '\n'.join(lines))
    lidar_hz = next((r[2] for r in table if r[0] == TOPIC_LIDAR), None)
    if lidar_hz and lidar_hz < 0.85 * EXPECTED_HZ[TOPIC_LIDAR]:
        R.note(sec, f'The lidar runs at {lidar_hz:.1f} Hz although `scan_frequency` is 10 Hz. '
                    'Many RPLidar models (A1/A2 in Standard/Express mode) ignore that parameter '
                    'and spin at a fixed ~5.5-8 Hz; this is fine for this course as long as it '
                    'is steady (see jitter/gaps).')


# ----------------------------------------------------------------------------
# 2-4. Encoders, IMU, odometry
# ----------------------------------------------------------------------------
def load_odom_params():
    params = dict(ODOM_DEFAULTS)
    cfg = os.path.join(os.path.dirname(__file__), '..', 'src', 'odometry', 'config',
                       'odometry.yaml')
    try:
        import yaml
        with open(cfg) as f:
            rp = yaml.safe_load(f)['odometry']['ros__parameters']['robot_dynamic']
        params.update({k: float(rp[k]) for k in params if k in rp})
    except Exception as e:  # noqa: BLE001 - fall back to defaults
        print(f'  (using default odometry params: {e})')
    return params


def check_motion(d, R, out, args):
    sec = 'Encoders/IMU/Odometry'
    P = load_odom_params()
    dpt = 2 * math.pi * P['wheel_radius'] / P['ticks_per_rev']
    ctx = {}

    enc = np.array(d['enc'], dtype=float)
    te, L, Rr, dL_msg, dR_msg = enc.T
    dL, dR = np.diff(L), np.diff(Rr)
    dte = np.diff(te)
    dte[dte <= 0] = np.nan
    mism = int(((dL != dL_msg[1:]) | (dR != dR_msg[1:])).sum())
    R.add(sec, 'encoder delta fields == diff(totals)', f'{mism} mismatches of {len(dL)}', '0',
          PASS if mism == 0 else WARN)
    if mism:
        R.note(sec, 'Encoder `delta_*` fields disagree with consecutive totals in '
                    f'{mism} messages; the odometry node uses the totals '
                    '(`disable_delta_tick_use: True`), which is the safer choice.')
    vL, vR = dL * dpt / dte, dR * dpt / dte

    # header-stamp jitter while moving turns into velocity noise (the Phidget
    # counts over fixed intervals, so dt errors are not real speed changes)
    mv = (dL != 0) & (dR != 0)
    if mv.sum() > 20:
        jit = np.nanstd(dte[mv])
        R.add(sec, 'encoder stamp jitter while moving (std of dt)',
              f'{jit * 1e3:.1f} ms = {jit / np.nanmedian(dte[mv]) * 100:.0f} % speed noise',
              '< 2 ms', PASS if jit < 0.002 else WARN)
        if jit >= 0.002:
            R.note(sec, f'Encoder header stamps jitter by {jit * 1e3:.1f} ms (std) while moving. '
                        'Positions are unaffected (ticks are integrated), but the /odom twist '
                        'and any speed estimate from tick/dt show a sawtooth of the same relative '
                        'size. Smoothing the velocity, or using the nominal 1/rate as dt, '
                        'removes it.')
    v_lin = 0.5 * (vL + vR)
    R.add(sec, 'max wheel speed', f'{np.nanmax(np.abs(np.r_[vL, vR])):.2f} m/s', '< 1.0 m/s',
          PASS if np.nanmax(np.abs(np.r_[vL, vR])) < 1.0 else WARN)

    # moving / stationary
    moving = np.r_[False, (dL != 0) | (dR != 0)]
    still = stationary_intervals(te, moving, args.still_min)
    ctx['still'] = still
    ctx['moving_frac'] = moving.mean()
    R.add(sec, 'stationary periods (>= %.1f s)' % args.still_min,
          f'{len(still)} ({sum(b - a for a, b in still):.1f} s)', 'some, for noise checks', INFO)

    # duty vs wheel direction
    if d['duty']:
        duty = np.array(d['duty'])
        idx = np.clip(np.searchsorted(duty[:, 0], te[1:]) - 1, 0, len(duty) - 1)
        duL, duR = duty[idx, 1], duty[idx, 2]
        for side, du, v in (('left', duL, vL), ('right', duR, vR)):
            m = (np.abs(du) > args.duty_min) & (np.abs(v) > 0.02)
            if m.sum() > 10:
                agree = (np.sign(du[m]) == np.sign(v[m])).mean()
                R.add(sec, f'{side} wheel moves in commanded direction', f'{agree * 100:.1f} %',
                      '> 95 %', PASS if agree > 0.95 else FAIL)
            stall = (np.abs(du) > 0.3) & (np.abs(v) < 0.005)
            if stall.sum() * np.nanmedian(dte) > 1.0:
                R.add(sec, f'{side} wheel stalled with |duty|>0.3',
                      f'{stall.sum() * np.nanmedian(dte):.1f} s', '~0 s', WARN)
        ctx['duty'] = duty

    # IMU
    imu = np.array(d['imu'])
    ti, gx, gy, gz, ax_, ay_, az_ = imu.T
    gmag = np.sqrt(ax_ ** 2 + ay_ ** 2 + az_ ** 2)
    R.add(sec, 'IMU |accel| mean', f'{gmag.mean():.2f} m/s2', '9.81 +- 0.3',
          PASS if abs(gmag.mean() - 9.81) < 0.3 else WARN)
    still_imu = in_intervals(ti, still)
    if still_imu.sum() < 50:
        still_imu = ti < ti[0] + 1.0
    bias = gz[still_imu].mean()
    noise = gz[still_imu].std()
    R.add(sec, 'gyro z bias (still)', f'{math.degrees(bias):.3f} deg/s', '< 0.5 deg/s',
          PASS if abs(math.degrees(bias)) < 0.5 else WARN)
    R.add(sec, 'gyro z noise std (still)', f'{math.degrees(noise):.3f} deg/s', 'small', INFO)

    # yaw estimates (the gyro z sign is detected against the encoders: the
    # Phidget may be mounted with z pointing down, which the odometry node
    # compensates with a minus sign)
    yaw_imu_raw = np.r_[0, np.cumsum(0.5 * (gz[1:] + gz[:-1] - 2 * bias) * np.diff(ti))]
    dth_enc = (dR - dL) * dpt / P['base']
    dth_imu = np.diff(np.interp(te, ti, yaw_imu_raw))
    turning = np.abs(dth_imu) > math.radians(0.3)
    corr = np.corrcoef(dth_enc[turning], dth_imu[turning])[0, 1] if turning.sum() > 20 else np.nan
    gsign = -1.0 if corr < 0 else 1.0
    yaw_imu_raw *= gsign
    dth_imu *= gsign
    R.add(sec, '|encoder yaw-rate vs gyro correlation|', f'{abs(corr):.3f}', '> 0.9',
          PASS if abs(corr) > 0.9 else (WARN if abs(corr) > 0.5 else FAIL))
    R.add(sec, 'gyro z sign vs robot yaw (CCW+)', 'inverted (z down)' if gsign < 0 else 'normal',
          'odometry.py uses -gz', PASS if gsign < 0 else WARN)
    if gsign > 0:
        R.note(sec, 'The gyro z axis agrees with the robot yaw, but odometry.py negates it. '
                    'Check the IMU mounting: /odom yaw will turn the wrong way.')
    if turning.sum() > 20:
        k = (dth_enc[turning] @ dth_imu[turning]) / (dth_imu[turning] @ dth_imu[turning])
        base_eff = P['base'] * k
        R.add(sec, 'effective wheel base (gyro as truth)', f'{base_eff:.4f} m',
              f'config {P["base"]:.4f} m', PASS if abs(k - 1) < 0.05 else WARN)
        R.note(sec, f'Encoder-only yaw = {k:.3f} x gyro yaw over turning samples. If you trust '
                    f'the gyro, `robot_dynamic.base` should be ~{base_eff:.4f} m '
                    '(only matters for `mode: encoder`; slip makes this vary with surface).')

    od = np.array(d['odom'])
    to, xo, yo, yawo, vo, wo = od.T
    yawo_u = np.unwrap(yawo)

    # encoder-only dead reckoning, started from the first /odom pose
    th = np.r_[0, np.cumsum(dth_enc)]
    dc = np.r_[0, 0.5 * (dL + dR) * dpt]
    head = yawo_u[0] + np.r_[0, th[:-1]]
    xe = xo[0] + np.cumsum(dc * np.cos(head))
    ye = yo[0] + np.cumsum(dc * np.sin(head))
    step = np.hypot(np.diff(xo), np.diff(yo))
    dto = np.diff(to)
    jump_speed = np.max(step / np.where(dto > 0, dto, np.nan))
    R.add(sec, 'odom max implied speed (jumps)', f'{np.nanmax(jump_speed):.2f} m/s', '< 1.0 m/s',
          PASS if np.nanmax(jump_speed) < 1.0 else FAIL)
    dist = step.sum()
    R.add(sec, 'distance travelled (odom)', f'{dist:.2f} m', '-', INFO)
    R.add(sec, 'net / total rotation (odom)',
          f'{math.degrees(yawo_u[-1] - yawo_u[0]):.0f} / '
          f'{math.degrees(np.abs(np.diff(yawo_u)).sum()):.0f} deg', '-', INFO)
    yaw_imu_at_odom = np.interp(to, ti, yaw_imu_raw)
    dyaw = (yawo_u - yawo_u[0]) - (yaw_imu_at_odom - yaw_imu_at_odom[0])
    R.add(sec, '/odom yaw vs raw-gyro yaw (final)', f'{math.degrees(dyaw[-1]):.1f} deg',
          '< 5 deg', PASS if abs(math.degrees(dyaw[-1])) < 5 else WARN)
    th_at_odom = np.interp(to, te, th)
    dyaw_enc = (th_at_odom[-1]) - (yawo_u[-1] - yawo_u[0])
    R.add(sec, 'encoder-only yaw vs /odom yaw (final)', f'{math.degrees(dyaw_enc):.1f} deg',
          'info (slip/base error)', INFO)
    xe_o, ye_o = np.interp(to, te, xe), np.interp(to, te, ye)
    R.add(sec, 'encoder-only vs /odom position (final)',
          f'{math.hypot(xe_o[-1] - xo[-1], ye_o[-1] - yo[-1]):.2f} m', 'info', INFO)

    # /tf vs /odom
    if d['tf']:
        tf = np.array(d['tf'])
        xi = np.interp(to, tf[:, 0], tf[:, 1])
        yi = np.interp(to, tf[:, 0], tf[:, 2])
        err = np.max(np.hypot(xi - xo, yi - yo))
        R.add(sec, '/tf odom->base_link vs /odom', f'{err * 100:.2f} cm max', '~0',
              PASS if err < 0.01 else WARN)
        track = PoseTrack(tf[:, 0], tf[:, 1], tf[:, 2], tf[:, 3])
    else:
        track = PoseTrack(to, xo, yo, yawo)
    ctx['track'] = track

    # figure
    t0 = min(te[0], to[0])
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[:, 0])
    sc = ax.scatter(xo, yo, c=to - t0, s=3, cmap='viridis', label='/odom')
    ax.plot(xe_o, ye_o, 'r-', lw=0.8, alpha=0.7, label='encoder-only (recomputed)')
    ax.plot(xo[0], yo[0], 'go', ms=8, label='start')
    ax.plot(xo[-1], yo[-1], 'kx', ms=10, label='end')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('x [m] (odom)')
    ax.set_ylabel('y [m]')
    ax.legend(fontsize=8)
    fig.colorbar(sc, ax=ax, label='time [s]', shrink=0.6)
    ax.set_title('trajectory')
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(to - t0, np.degrees(yawo_u - yawo_u[0]), label='/odom')
    ax.plot(te - t0, np.degrees(th), label='encoder-only')
    ax.plot(ti - t0, np.degrees(yaw_imu_raw), lw=0.8, label='raw gyro integral')
    ax.set_ylabel('yaw [deg]')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(te[1:] - t0, vL, lw=0.8, label='v left (enc)')
    ax.plot(te[1:] - t0, vR, lw=0.8, label='v right (enc)')
    ax.plot(to - t0, vo, 'k', lw=0.6, alpha=0.6, label='/odom twist v')
    ax.set_ylabel('m/s')
    for a, b in still:
        ax.axvspan(a - t0, b - t0, color='grey', alpha=0.15)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[2, 1], sharex=ax)
    if 'duty' in ctx:
        ax.plot(ctx['duty'][:, 0] - t0, ctx['duty'][:, 1], lw=0.8, label='duty left')
        ax.plot(ctx['duty'][:, 0] - t0, ctx['duty'][:, 2], lw=0.8, label='duty right')
    ax.set_ylabel('duty')
    ax.set_xlabel('time [s] (grey = stationary)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, '02_odometry.png'), dpi=110)
    plt.close(fig)
    ctx['t0'] = t0
    ctx['traj'] = np.c_[xo, yo]
    ctx['to'] = to
    ctx['v_lin'] = (te[1:], v_lin)
    return ctx


# ----------------------------------------------------------------------------
# Lidar
# ----------------------------------------------------------------------------
def scan_points_base(d, args):
    """All valid lidar points in base_link frame, with beam index & scan index."""
    meta = d['scan_meta']
    T = d['static'].lookup('base_link', meta['frame'])
    ang = meta['angle_min'] + meta['angle_inc'] * np.arange(meta['n'])
    ranges = np.stack([s[1] for s in d['scans']])          # (S, N)
    stamps = np.array([s[0] for s in d['scans']])
    valid = np.isfinite(ranges) & (ranges > max(meta['range_min'], args.lidar_min_range)) & \
        (ranges < min(meta['range_max'], args.lidar_max_range))
    si, bi = np.nonzero(valid)
    r = ranges[si, bi]
    pl = np.c_[r * np.cos(ang[bi]), r * np.sin(ang[bi]), np.zeros_like(r), np.ones_like(r)]
    pb = (T @ pl.T).T[:, :3]
    return dict(pb=pb, si=si, bi=bi, stamps=stamps, ranges=ranges, valid=valid,
                lidar_z=T[2, 3], T=T)


def to_odom(track, pb2, tq):
    x, y, yaw, ok = track.at(tq)
    c, s = np.cos(yaw), np.sin(yaw)
    px = c * pb2[:, 0] - s * pb2[:, 1] + x
    py = s * pb2[:, 0] + c * pb2[:, 1] + y
    return np.c_[px, py], ok


def beam_times(sp, meta, mode):
    t_scan = sp['stamps'][sp['si']]
    if mode == 'none' or not meta['time_inc']:
        return t_scan
    n, ti, b = meta['n'], meta['time_inc'], sp['bi']
    return {'fwd_from_stamp': t_scan + b * ti,
            'rev_from_stamp': t_scan + (n - 1 - b) * ti,
            'fwd_to_stamp': t_scan - (n - 1 - b) * ti,
            'rev_to_stamp': t_scan - b * ti}[mode]


def dedupe2d(pts, cell):
    """Indices of one point per ``cell``-sized grid square (removes the
    thousands of identical returns collected while the robot stands still)."""
    keys = np.floor(pts / cell).astype(np.int64)
    keys -= keys.min(axis=0)
    _, idx = np.unique(keys[:, 0] * (keys[:, 1].max() + 1) + keys[:, 1], return_index=True)
    return idx


def map_sharpness(pts, t, block=10.0, exclude=5.0, k=20, radius=0.3, max_q=40000, cell=0.01):
    """Blur metrics of an accumulated 2-D map.

    cross: distance from a point to the line fitted through its k nearest
           neighbours that were recorded more than ``exclude`` s earlier/later
           (do different passes over the same wall line up?).
    thick: sqrt of the smallest eigenvalue of the k-NN neighbourhood over all
           points (local wall thickness; ~sensor noise when sharp).
    Nearest-neighbour distance alone is NOT used: a blurred cloud is still
    dense, so every point has a close neighbour. Points are first reduced to
    one per ``cell`` so that k neighbours always span some wall length.
    """
    rng = np.random.default_rng(0)
    u = dedupe2d(pts, cell)
    pts, t = pts[u], t[u]
    q = rng.choice(len(pts), min(len(pts), max_q), replace=False)

    def line_fit(nb):
        c = nb.mean(axis=1)
        X = nb - c[:, None, :]
        cov = np.einsum('mki,mkj->mij', X, X) / nb.shape[1]
        w, v = np.linalg.eigh(cov)
        return c, np.sqrt(np.maximum(w[:, 0], 0)), v[:, :, 0]

    dd, ii = cKDTree(pts).query(pts[q], k=k, distance_upper_bound=radius)
    ok = np.isfinite(dd).all(axis=1)
    _, thick, _ = line_fit(pts[ii[ok]])

    cross, n_q = [], 0
    tq = t[q]
    for b0 in np.arange(t.min(), t.max(), block):
        m = (tq >= b0) & (tq < b0 + block)
        other = (t < b0 - exclude) | (t >= b0 + block + exclude)
        if m.sum() == 0 or other.sum() < 100:
            continue
        n_q += m.sum()
        po = pts[other]
        dd, ii = cKDTree(po).query(pts[q[m]], k=k, distance_upper_bound=radius)
        ok = np.isfinite(dd).all(axis=1)
        if ok.sum() == 0:
            continue
        c, _, nrm = line_fit(po[ii[ok]])
        cross.append(np.abs(np.einsum('mi,mi->m', pts[q[m]][ok] - c, nrm)))
    cross = np.concatenate(cross) if cross else np.array([np.nan])
    return dict(cross_med=float(np.median(cross)), cross_p90=float(np.percentile(cross, 90)),
                thick_med=float(np.median(thick)), overlap=len(cross) / max(n_q, 1))


def dominant_direction(pts):
    """Angle (rad) of the direction along which walls are best aligned."""
    rng = np.random.default_rng(0)
    sub = pts[rng.choice(len(pts), min(len(pts), 60000), replace=False)]

    def score(th):
        dd = sub @ np.array([-np.sin(th), np.cos(th)])
        h, _ = np.histogram(dd, bins=np.arange(dd.min(), dd.max() + 0.02, 0.02))
        return float((h.astype(float) ** 2).sum())

    coarse = np.radians(np.arange(0, 180, 0.5))
    best = coarse[np.argmax([score(a) for a in coarse])]
    fine = best + np.radians(np.arange(-0.6, 0.6, 0.02))
    return float(fine[np.argmax([score(a) for a in fine])]) % math.pi


def hall_profile(pts, traj, theta, expected_w, search=3.0):
    """Cross-section of the accumulated map perpendicular to the hall axis."""
    nrm = np.array([-np.sin(theta), np.cos(theta)])
    dd = pts @ nrm
    c = float(np.median(traj @ nrm))
    bins = np.arange(c - search, c + search + 0.01, 0.01)
    h, _ = np.histogram(dd, bins=bins)
    hs = np.convolve(h, np.ones(3) / 3, mode='same')
    ctr = 0.5 * (bins[1:] + bins[:-1])
    res = dict(center=c, ctr=ctr, h=hs, nrm=nrm)
    for side, mask in (('left', ctr > c + 0.15), ('right', ctr < c - 0.15)):
        if not mask.any() or hs[mask].max() <= 0:
            continue
        i = np.flatnonzero(mask)[np.argmax(hs[mask])]
        half = hs[i] / 2
        lo, hi = i, i
        while lo > 0 and hs[lo] > half:
            lo -= 1
        while hi < len(hs) - 1 and hs[hi] > half:
            hi += 1
        res[side] = dict(pos=ctr[i], fwhm=(hi - lo) * 0.01,
                         frac=h[max(lo - 5, 0):hi + 5].sum() / max(h.sum(), 1))
    if 'left' in res and 'right' in res:
        res['width'] = res['left']['pos'] - res['right']['pos']
    return res


def per_scan_line(pts, scan_idx, stamps, tdir, ndir, pos, win=0.35, t_range=None,
                  min_span=0.6):
    """Track one wall line scan by scan.

    The wall is the line {p : p.ndir = pos} found in the accumulated map. For
    every scan, the points within ``win`` of it are fitted with a line;
    returns rows (stamp, angle of the fit vs. the wall [deg], median offset
    from the accumulated wall [m]).
    """
    order = np.argsort(scan_idx, kind='stable')
    bounds = np.searchsorted(scan_idx[order], np.arange(len(stamps) + 1))
    rows = []
    for k in range(len(stamps)):
        p = pts[order[bounds[k]:bounds[k + 1]]]
        if len(p) < 15:
            continue
        a, dd = p @ tdir, p @ ndir
        m = np.abs(dd - pos) < win
        if t_range is not None:
            m &= (a > t_range[0]) & (a < t_range[1])
        if m.sum() < 15 or np.ptp(a[m]) < min_span:
            continue
        A = np.c_[a[m], np.ones(m.sum())]
        sol, *_ = np.linalg.lstsq(A, dd[m], rcond=None)
        r = dd[m] - A @ sol
        keep = np.abs(r) < max(3 * np.median(np.abs(r)), 0.02)
        if keep.sum() >= 10:
            sol, *_ = np.linalg.lstsq(A[keep], dd[m][keep], rcond=None)
        rows.append((stamps[k], math.degrees(math.atan(sol[0])), float(np.median(dd[m])) - pos))
    return np.array(rows) if rows else np.zeros((0, 3))


def per_scan_walls(pts, scan_idx, stamps, theta, prof, win=0.35):
    """Per-scan angle/offset of the two side walls of the hall."""
    u = np.array([np.cos(theta), np.sin(theta)])
    return {side: per_scan_line(pts, scan_idx, stamps, u, prof['nrm'], prof[side]['pos'], win)
            for side in ('left', 'right') if side in prof}


def end_walls(pts, traj, theta, prof, margin=0.15, min_pts=300):
    """Walls that cross the corridor beyond both ends of the trajectory.

    These are the only structures that constrain the odometry *along* the
    hall (a straight corridor looks the same everywhere along its axis).
    """
    if 'width' not in prof:
        return {}, None
    u = np.array([np.cos(theta), np.sin(theta)])
    lo, hi = prof['right']['pos'] + margin, prof['left']['pos'] - margin
    dl = pts @ prof['nrm']
    inside = (dl > lo) & (dl < hi)
    a = pts[inside] @ u
    ta = traj @ u
    res = {}
    for name, m in (('far', a < ta.min() - 0.2), ('near', a > ta.max() + 0.2)):
        if m.sum() < min_pts:
            continue
        bins = np.arange(a[m].min(), a[m].max() + 0.02, 0.01)
        if len(bins) < 4:
            continue
        h, _ = np.histogram(a[m], bins=bins)
        hs = np.convolve(h, np.ones(3) / 3, mode='same')
        ctr = 0.5 * (bins[1:] + bins[:-1])
        i = int(np.argmax(hs))
        half = hs[i] / 2
        lo_i, hi_i = i, i
        while lo_i > 0 and hs[lo_i] > half:
            lo_i -= 1
        while hi_i < len(hs) - 1 and hs[hi_i] > half:
            hi_i += 1
        res[name] = dict(pos=float(ctr[i]), fwhm=(hi_i - lo_i) * 0.01,
                         dist=float(abs(ctr[i] - (ta.min() if name == 'far' else ta.max()))),
                         ctr=ctr, h=hs)
    return res, (lo, hi)


def end_wall_slope(arr, track, u, pos, min_range=1.0, min_lever=1.5):
    """Fit per-scan end-wall offset against the robot's distance to that wall.

    offset_away = k * distance + c, where offset_away > 0 means the wall is
    seen farther from the robot than in the accumulated map. With a range
    scale s_sensor and an odometry distance scale s_odom (true = 1),
    k ~ s_sensor - s_odom. Needs >= ``min_lever`` m of distance variation.
    """
    if len(arr) < 20:
        return None
    x, y, _, ok = track.at(arr[:, 0])
    a_robot = np.c_[x, y] @ u
    away = np.sign(pos - np.median(a_robot))          # +1: wall in +u direction
    dist = np.abs(a_robot - pos)
    m = ok & (dist > min_range)
    if m.sum() < 20 or np.ptp(dist[m]) < min_lever:
        return None
    k, c = np.polyfit(dist[m], away * arr[m, 2], 1)
    return dict(k=float(k), c=float(c), d_lo=float(dist[m].min()), d_hi=float(dist[m].max()),
                dist=dist[m], off=arr[m, 2])


def to_hall(pts2, theta, prof):
    """odom (x, y) -> (along hall, across hall) with 0 across = robot median."""
    u = np.array([np.cos(theta), np.sin(theta)])
    return np.c_[pts2 @ u, pts2 @ prof['nrm'] - prof['center']]


def check_lidar(d, R, out, ctx, args):
    sec = 'Lidar'
    meta = d['scan_meta']
    sp = scan_points_base(d, args)
    vr = sp['valid'].mean(axis=1)
    R.add(sec, 'valid beams per scan (median)', f'{np.median(vr) * 100:.0f} %',
          '> 30 % (robot body + range limits remove some)',
          PASS if np.median(vr) > 0.3 else WARN)
    R.add(sec, 'scans with < 20 % valid beams', f'{int((vr < 0.2).sum())}', '0',
          PASS if (vr < 0.2).sum() == 0 else WARN)
    if meta['time_inc']:
        R.add(sec, 'scan_time from time_increment',
              f'{meta["time_inc"] * meta["n"] * 1e3:.0f} ms', 'info (deskew span)', INFO)

    # odometry-independent: per-beam noise while still
    noise = []
    for a, b in ctx['still']:
        m = (sp['stamps'] >= a) & (sp['stamps'] <= b)
        if m.sum() < 5:
            continue
        rr = np.where(sp['valid'][m], sp['ranges'][m], np.nan)
        cnt = np.isfinite(rr).sum(axis=0)
        sd = np.nanstd(rr[:, cnt >= 4], axis=0)
        noise.append(sd)
    if noise:
        sd = np.concatenate(noise)
        R.add(sec, 'range noise per beam while still (median std)', f'{np.median(sd) * 100:.1f} cm',
              '< 2 cm', PASS if np.median(sd) < 0.02 else WARN)
        R.add(sec, 'range noise per beam while still (p90 std)',
              f'{np.percentile(sd, 90) * 100:.1f} cm', 'info (edges inflate this)', INFO)
    else:
        R.note(sec, 'No stationary period with >= 5 scans: lidar noise not measured.')

    # accumulation with odometry, choosing the best beam timing
    track = ctx['track']
    modes = ['none'] + (['fwd_from_stamp', 'rev_from_stamp', 'fwd_to_stamp', 'rev_to_stamp']
                        if meta['time_inc'] else [])
    scores, arrays = {}, {}
    for mode in modes:
        tb = beam_times(sp, meta, mode)
        po, ok = to_odom(track, sp['pb'][:, :2], tb)
        scores[mode] = map_sharpness(po[ok], tb[ok])
        arrays[mode] = (po, ok, tb)
    # only prefer a deskew model if it is clearly (>10 %) sharper than none
    best = min(scores, key=lambda m: scores[m]['cross_med'])
    if scores[best]['cross_med'] > 0.9 * scores['none']['cross_med']:
        best = 'none'
    best_po, best_ok, best_t = arrays[best]
    lines = ['| beam timing model | cross-time pt-to-line median / p90 [cm] | local thickness '
             'median [cm] | overlap |', '|---|---|---|---|']
    for mode, sc in scores.items():
        lines.append(f'| {mode}{" (best)" if mode == best else ""} | {sc["cross_med"] * 100:.2f}'
                     f' / {sc["cross_p90"] * 100:.2f} | {sc["thick_med"] * 100:.2f} | '
                     f'{sc["overlap"] * 100:.0f} % |')
    R.note(sec, 'Sharpness of the accumulated lidar map for different per-beam timing '
                'assumptions (deskewing). "none" = whole scan at its header stamp. Cross-time = '
                'distance from a point to the wall line formed by points seen >5 s apart; '
                'thickness = local spread of all points around a wall.\n\n' + '\n'.join(lines))
    sc = scores[best]
    R.add(sec, 'accumulated map: cross-time pt-to-line (median)', f'{sc["cross_med"] * 100:.1f} cm',
          '< 2 cm sharp, > 5 cm blurry',
          PASS if sc['cross_med'] < 0.02 else (WARN if sc['cross_med'] < 0.05 else FAIL))
    R.add(sec, 'accumulated map: cross-time pt-to-line (p90)', f'{sc["cross_p90"] * 100:.1f} cm',
          '< 8 cm', PASS if sc['cross_p90'] < 0.08 else WARN)
    R.add(sec, 'accumulated map: local wall thickness (median)', f'{sc["thick_med"] * 100:.1f} cm',
          '< 2 cm', PASS if sc['thick_med'] < 0.02 else (WARN if sc['thick_med'] < 0.04 else FAIL))
    if best != 'none':
        gain = scores['none']['cross_med'] - sc['cross_med']
        R.add(sec, 'deskew improvement', f'{gain * 100:.2f} cm ({best})', 'info', INFO)

    po, t_pts, si = best_po[best_ok], best_t[best_ok], sp['si'][best_ok]
    theta = dominant_direction(po)
    prof = hall_profile(po, ctx['traj'], theta, args.hall_width)
    R.add(sec, 'hall axis direction in odom', f'{math.degrees(theta):.1f} deg', 'info', INFO)
    for side in ('left', 'right'):
        if side in prof:
            fw = prof[side]['fwhm']
            R.add(sec, f'{side} wall thickness (FWHM)', f'{fw * 100:.0f} cm',
                  '< 8 cm sharp, > 20 cm blurry', PASS if fw < 0.08 else (WARN if fw < 0.20 else FAIL))
    if 'width' in prof:
        w = prof['width']
        R.add(sec, 'hall width (accumulated)', f'{w:.2f} m', f'~{args.hall_width:.1f} m',
              PASS if abs(w - args.hall_width) < 0.25 else WARN)
    walls = per_scan_walls(po, si, sp['stamps'], theta, prof)
    for side, arr in walls.items():
        if len(arr) < 10:
            continue
        ang, off = arr[:, 1], arr[:, 2]
        slope = np.polyfit(arr[:, 0] - arr[0, 0], ang, 1)[0] * 60
        R.add(sec, f'{side} wall per-scan angle: mean / std / drift',
              f'{np.mean(ang):+.1f} / {np.std(ang):.1f} deg / {slope:+.1f} deg/min',
              '|mean|<2, std<2, |drift|<3', PASS if (abs(np.mean(ang)) < 2 and np.std(ang) < 2
                                                     and abs(slope) < 3) else WARN)
        R.add(sec, f'{side} wall per-scan offset: std / range',
              f'{np.std(off) * 100:.1f} / {np.ptp(off) * 100:.0f} cm', 'std < 5 cm',
              PASS if np.std(off) < 0.05 else (WARN if np.std(off) < 0.12 else FAIL))
    if 'left' in walls and 'right' in walls and len(walls['left']) and len(walls['right']):
        tl = {round(t, 6): o for t, _, o in walls['left']}
        ws = [prof['width'] + tl[round(t, 6)] - o for t, _, o in walls['right'] if round(t, 6) in tl]
        if ws:
            R.add(sec, 'hall width per single scan (median, no accumulation)',
                  f'{np.median(ws):.2f} m (std {np.std(ws) * 100:.1f} cm, n={len(ws)})',
                  f'~{args.hall_width:.1f} m', PASS if abs(np.median(ws) - args.hall_width) < 0.25
                  else WARN)
    R.note(sec, 'Per-scan wall angle is measured in the odom frame relative to the hall axis '
                'found in the accumulated map. A *trend* means yaw drift (IMU/odometry); a '
                'constant non-zero mean while the robot mostly drives along the hall points to a '
                'yaw error in the `base_link -> lidar_link` TF; jumps right after turns mean the '
                'yaw estimate is wrong during rotation. Per-scan offset changes mean lateral drift.')

    ends, strip = end_walls(po, ctx['traj'], theta, prof)
    u = np.array([np.cos(theta), np.sin(theta)])
    end_rows = {}
    for name, e in ends.items():
        R.add(sec, f'{name} end wall thickness along hall (FWHM)',
              f'{e["fwhm"] * 100:.0f} cm (seen from >= {e["dist"]:.1f} m)',
              '< 10 cm sharp, > 25 cm = along-hall drift',
              PASS if e['fwhm'] < 0.10 else (WARN if e['fwhm'] < 0.25 else FAIL))
        arr = per_scan_line(po, si, sp['stamps'], prof['nrm'], u, e['pos'], win=0.5,
                            t_range=strip, min_span=0.4)
        end_rows[name] = arr
        slope = end_wall_slope(arr, ctx['track'], u, e['pos'])
        if slope is not None:
            e['slope'] = slope
            R.add(sec, f'{name} end wall apparent shift vs viewing distance',
                  f'{slope["k"] * 100:+.1f} % (d = {slope["d_lo"]:.1f}-{slope["d_hi"]:.1f} m)',
                  '|.| < 2 %', PASS if abs(slope['k']) < 0.02 else WARN)
        if len(arr) >= 10:
            R.add(sec, f'{name} end wall per-scan offset: std / range',
                  f'{np.std(arr[:, 2]) * 100:.1f} / {np.ptp(arr[:, 2]) * 100:.0f} cm',
                  'std < 8 cm', PASS if np.std(arr[:, 2]) < 0.08 else
                  (WARN if np.std(arr[:, 2]) < 0.20 else FAIL))
    if not ends:
        R.note(sec, 'No wall crossing the corridor was seen beyond the trajectory ends, so '
                    'odometry error *along* the hall (wheel radius / slip) is not measurable.')
    else:
        R.note(sec, 'End walls (crossing the corridor) are the only check of odometry *along* '
                    'the hall: the side walls look identical however far the robot thinks it '
                    'went. Their per-scan offset changing over time means the travelled '
                    'distance is mis-estimated (wheel radius, slip during turns). A long viewing '
                    'distance also inflates it (1 deg of yaw error is 3.5 cm at 2 m, 14 cm at 8 m).')

    # figures (hall-aligned: hall axis horizontal)
    t0 = ctx['t0']
    hp = to_hall(po, theta, prof)
    ht = to_hall(ctx['traj'], theta, prof)
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0, :])
    sel = np.random.default_rng(1).choice(len(hp), min(len(hp), 250000), replace=False)
    sc = ax.scatter(hp[sel, 0], hp[sel, 1], c=t_pts[sel] - t0, s=0.3, cmap='turbo')
    ax.plot(ht[:, 0], ht[:, 1], 'k-', lw=1, label='odom trajectory')
    ax.plot(ht[0, 0], ht[0, 1], 'go', ms=7, label='start')
    for side, col in (('left', 'm'), ('right', 'c')):
        if side in prof:
            ax.axhline(prof[side]['pos'] - prof['center'], color=col, ls='--', lw=0.6,
                       label=f'{side} wall (peak)')
    for name, e in ends.items():
        ax.axvline(e['pos'], color='k', ls=':', lw=0.8)
    lo, hi = np.percentile(hp[sel], 0.5, axis=0) - 0.5, np.percentile(hp[sel], 99.5, axis=0) + 0.5
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(max(lo[1], -4), min(hi[1], 4))
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='upper right', markerscale=1)
    ax.set_xlabel(f'along hall [m] (odom rotated by {-math.degrees(theta):.1f} deg)')
    ax.set_ylabel('across hall [m]')
    ax.set_title(f'lidar accumulated with odometry (beam timing: {best}); colour = time. '
                 'Sharp single-colour-mixed lines = good; colour bands side by side = drift')
    fig.colorbar(sc, ax=ax, label='time [s]', shrink=0.8, pad=0.01)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(prof['ctr'] - prof['center'], prof['h'], 'k-', lw=0.8)
    for side in ('left', 'right'):
        if side in prof:
            x = prof[side]['pos'] - prof['center']
            ax.axvline(x, color='r', lw=0.5)
            ax.annotate(f'{side}: FWHM {prof[side]["fwhm"] * 100:.0f} cm', (x, prof['h'].max()),
                        fontsize=8, ha='center', va='bottom')
    ax.set_xlabel('across hall [m] (0 = median robot position)')
    ax.set_ylabel('points / 1 cm')
    ax.set_title(f'side walls: cross-section, width = {prof.get("width", float("nan")):.2f} m')
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[1, 1])
    for name, e in ends.items():
        ax.plot(e['ctr'], e['h'], lw=0.8, label=f'{name} end: FWHM {e["fwhm"] * 100:.0f} cm')
    ax.set_xlabel('along hall [m] (points between the side walls only)')
    ax.set_ylabel('points / 1 cm')
    ax.set_title('end walls: profile along the hall (one sharp peak each = good)')
    ax.grid(True, alpha=0.3)
    if ends:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, '03_lidar_map.png'), dpi=120)
    plt.close(fig)

    if walls:
        fig, axs = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
        for side, arr in walls.items():
            if len(arr):
                axs[0].plot(arr[:, 0] - t0, arr[:, 1], '.', ms=3, label=side)
                axs[1].plot(arr[:, 0] - t0, arr[:, 2] * 100, '.', ms=3, label=side)
        for name, arr in end_rows.items():
            if len(arr):
                axs[2].plot(arr[:, 0] - t0, arr[:, 2] * 100, '.', ms=3, label=f'{name} end wall')
        axs[2].set_ylabel('end wall offset [cm]')
        for ax in axs:
            for a, b in ctx['still']:
                ax.axvspan(a - t0, b - t0, color='grey', alpha=0.15)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axs[0].set_ylabel('wall angle vs hall axis [deg]')
        axs[1].set_ylabel('side wall offset [cm]')
        axs[2].set_xlabel('time [s] (grey = stationary)')
        axs[0].set_title('per-scan wall fit in odom frame (flat lines at 0 = consistent odometry)')
        fig.tight_layout()
        fig.savefig(os.path.join(out, '04_lidar_walls.png'), dpi=110)
        plt.close(fig)

    ctx.update(lidar=sp, lidar_po=po, lidar_t=t_pts, theta=theta, lidar_prof=prof,
               lidar_mode=best, lidar_ends=ends)


# ----------------------------------------------------------------------------
# RealSense
# ----------------------------------------------------------------------------
def fit_floor(pb, z_exp, rng, iters=150, thr=0.015):
    rh = np.hypot(pb[:, 0], pb[:, 1])
    cand = pb[(rh > 0.3) & (rh < 3.0) & (pb[:, 2] < z_exp + 0.25) & (pb[:, 2] > z_exp - 0.25)]
    if len(cand) < 100:
        return None
    best_n, best_in = None, 0
    for _ in range(iters):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < math.cos(math.radians(25)):
            continue
        inl = np.abs((cand - a) @ n) < thr
        if inl.sum() > best_in:
            best_in, best_n = inl.sum(), inl
    if best_n is None or best_in < 100:
        return None
    P = cand[best_n]
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c)[2][-1]
    if n[2] < 0:
        n = -n
    sx, sy = -n[0] / n[2], -n[1] / n[2]
    h = c[2] - sx * c[0] - sy * c[1]
    return sx, sy, h, best_in


def densify_scan(p2, max_gap=0.2, k=8):
    """Linearly interpolate between consecutive lidar points closer than max_gap."""
    if len(p2) < 2:
        return p2
    a, b = p2[:-1], p2[1:]
    ok = np.linalg.norm(b - a, axis=1) < max_gap
    f = np.linspace(0, 1, k, endpoint=False)[None, :, None]
    seg = a[ok][:, None, :] + f * (b[ok] - a[ok])[:, None, :]
    return np.vstack([p2, seg.reshape(-1, 2)])


def lidar_range_bias(pairs, lpos, inc):
    """Signed range difference lidar - RealSense along the same bearing."""
    diffs, rr = [], []
    for s, _, lraw in pairs:
        lb = np.arctan2(lraw[:, 1] - lpos[1], lraw[:, 0] - lpos[0])
        lr = np.hypot(lraw[:, 0] - lpos[0], lraw[:, 1] - lpos[1])
        o = np.argsort(lb)
        lb, lr = lb[o], lr[o]
        sb = np.arctan2(s[:, 1] - lpos[1], s[:, 0] - lpos[0])
        sr = np.hypot(s[:, 0] - lpos[0], s[:, 1] - lpos[1])
        j = np.clip(np.searchsorted(lb, sb), 1, len(lb) - 1)
        b0, b1, r0, r1 = lb[j - 1], lb[j], lr[j - 1], lr[j]
        ok = (b1 - b0 < 1.6 * inc) & (sb >= b0) & (sb <= b1) & (np.abs(r1 - r0) < 0.05)
        f = (sb[ok] - b0[ok]) / np.maximum(b1[ok] - b0[ok], 1e-9)
        rl = r0[ok] + f * (r1[ok] - r0[ok])
        diffs.append(rl - sr[ok])
        rr.append(np.c_[sr[ok], rl])
    if not diffs:
        return None
    dd = np.concatenate(diffs)
    rr = np.vstack(rr)
    keep = np.abs(dd) < 0.3
    dd, rr = dd[keep], rr[keep]
    if len(dd) < 100:
        return None
    q1, q3 = np.percentile(dd, [25, 75])
    # robust line fit r_lidar = k * r_rs + b (two passes, trim outliers)
    k, b = np.polyfit(rr[:, 0], rr[:, 1], 1)
    res = rr[:, 1] - (k * rr[:, 0] + b)
    m = np.abs(res) < 2.5 * np.median(np.abs(res)) + 1e-3
    k, b = np.polyfit(rr[m, 0], rr[m, 1], 1)
    return dict(med=float(np.median(dd)), iqr=float(q3 - q1), n=len(dd), k=float(k), b=float(b),
                r_lo=float(np.percentile(rr[:, 0], 5)), r_hi=float(np.percentile(rr[:, 0], 95)),
                rr=rr)


def interpret_scales(R, sec, ctx):
    """Combine the three scale clues into one statement."""
    bias = ctx.get('range_bias')
    le = {n: e['slope']['k'] for n, e in ctx.get('lidar_ends', {}).items() if 'slope' in e}
    re_ = {n: v['k'] for n, v in ctx.get('rs_end_slopes', {}).items()}
    if not bias:
        return
    txt = [f'Range scale clues: lidar/RealSense range ratio k = {bias["k"]:.3f} '
           f'(offset {bias["b"] * 100:+.1f} cm).']
    if le:
        txt.append('Lidar end-wall shift vs distance (~ s_lidar - s_odom): ' +
                   ', '.join(f'{n} {k * 100:+.1f} %' for n, k in le.items()) + '.')
    if re_:
        txt.append('RealSense end-wall shift vs distance (~ s_RealSense - s_odom): ' +
                   ', '.join(f'{n} {k * 100:+.1f} %' for n, k in re_.items()) + '.')
    for n, k in le.items():
        txt.append(f'If the RealSense depth is right (s_RealSense = 1), the lidar scale is '
                   f'~{bias["k"]:.3f} and the {n} end wall implies an odometry distance scale '
                   f'of ~{bias["k"] - k:.3f} x true (< 1: odometry under-estimates distance, '
                   f'e.g. wheel_radius too small or slip). This is only indicative: yaw errors '
                   f'and wall clutter also move the end wall.')
    txt.append('Measure the hall width with a tape to decide which sensor is right: '
               'lidar and RealSense widths are listed above.')
    R.note(sec, ' '.join(txt))


def check_realsense(d, R, out, ctx, args):
    sec = 'RealSense'
    if not d['clouds']:
        R.add(sec, 'point clouds', '0', '> 0', FAIL)
        return
    raw = np.array(d['cloud_raw_n'])
    med_n = np.median(raw[:, 1])
    n_low = int((raw[:, 1] < 0.5 * med_n).sum())
    R.add(sec, 'valid points per cloud (median / min)', f'{med_n:.0f} / {raw[:, 1].min():.0f}',
          '> 0', PASS if med_n > 0 else FAIL)
    R.add(sec, 'clouds with < 50 % of the median points', f'{n_low}', '0 (blocked/dark frames)',
          PASS if n_low == 0 else WARN)
    T = d['static'].lookup('base_link', d['cloud_frame'])
    rng = np.random.default_rng(0)
    track = ctx['track']

    # floor fit per cloud (in base_link, odometry independent)
    floors = []
    for k, (t, pc) in enumerate(d['clouds']):
        if k % args.floor_every:
            continue
        pb = pc @ T[:3, :3].T + T[:3, 3]
        f = fit_floor(pb, -BASE_LINK_HEIGHT, rng)
        if f:
            floors.append((t,) + f)
    if floors:
        fl = np.array(floors)
        sx, sy, h = np.median(fl[:, 1]), np.median(fl[:, 2]), np.median(fl[:, 3])
        pitch, roll = math.atan(sx), -math.atan(sy)
        R.add(sec, 'floor height in base_link (median)', f'{h * 100:.1f} cm',
              f'{-BASE_LINK_HEIGHT * 100:.1f} cm +- 2', PASS if abs(h + BASE_LINK_HEIGHT) < 0.02
              else WARN)
        R.add(sec, 'camera pitch error implied by floor', f'{math.degrees(pitch):+.1f} deg',
              '|.| < 1.5 deg', PASS if abs(math.degrees(pitch)) < 1.5 else WARN)
        R.add(sec, 'camera roll error implied by floor', f'{math.degrees(roll):+.1f} deg',
              '|.| < 1.5 deg', PASS if abs(math.degrees(roll)) < 1.5 else WARN)
        R.add(sec, 'floor pitch stability (std over clouds)',
              f'{math.degrees(np.std(np.arctan(fl[:, 1]))):.2f} deg', '< 1 deg (vibration)',
              PASS if math.degrees(np.std(np.arctan(fl[:, 1]))) < 1 else WARN)
        if abs(math.degrees(pitch)) >= 1.5 or abs(math.degrees(roll)) >= 1.5 or \
                abs(h + BASE_LINK_HEIGHT) >= 0.02:
            R.note(sec, 'The floor is not where the static TF says. To fix it, add to the '
                        '`base_link -> realsense_camera_link` static transform in '
                        f'static_transforms.launch.py: `--pitch {pitch:.3f} --roll {roll:.3f}` '
                        f'(rad, REP-103: +pitch = nose down) and change `--z` by '
                        f'{(-BASE_LINK_HEIGHT - h):+.3f} m. Re-run this check afterwards.')
    else:
        R.add(sec, 'floor plane found', 'no', 'yes', WARN)

    # accumulate in odom
    acc, acc_t, acc_i, rs_stamps = [], [], [], []
    for t, pc in d['clouds']:
        pb = pc @ T[:3, :3].T + T[:3, 3]
        x, y, yaw, ok = track.at(np.array([t]))
        if not ok[0]:
            continue
        p2, _ = to_odom(track, pb[:, :2], np.full(len(pb), t))
        acc.append(np.c_[p2, pb[:, 2]])
        acc_t.append(np.full(len(pb), t))
        acc_i.append(np.full(len(pb), len(rs_stamps)))
        rs_stamps.append(t)
    acc = np.vstack(acc)
    acc_t = np.concatenate(acc_t)
    acc_i = np.concatenate(acc_i)
    rs_stamps = np.array(rs_stamps)
    floor_h = -BASE_LINK_HEIGHT if not floors else np.median(np.array(floors)[:, 3])
    band = (acc[:, 2] > floor_h + 0.08) & (acc[:, 2] < floor_h + 1.0)   # walls, not floor
    wp, wt = acc[band, :2], acc_t[band]
    sc = map_sharpness(wp, wt)
    R.add(sec, 'accumulated wall band: cross-time pt-to-line (median)',
          f'{sc["cross_med"] * 100:.1f} cm', '< 3 cm sharp, > 6 cm blurry',
          PASS if sc['cross_med'] < 0.03 else (WARN if sc['cross_med'] < 0.06 else FAIL))
    R.add(sec, 'accumulated wall band: cross-time pt-to-line (p90)',
          f'{sc["cross_p90"] * 100:.1f} cm', '< 10 cm', PASS if sc['cross_p90'] < 0.10 else WARN)
    R.add(sec, 'accumulated wall band: local thickness (median)', f'{sc["thick_med"] * 100:.1f} cm',
          '< 3 cm', PASS if sc['thick_med'] < 0.03 else WARN)
    prof = None
    if 'theta' in ctx and len(wp) > 1000:
        prof = hall_profile(wp, ctx['traj'], ctx['theta'], args.hall_width)
        for side in ('left', 'right'):
            if side in prof:
                fw = prof[side]['fwhm']
                R.add(sec, f'{side} wall thickness (FWHM)', f'{fw * 100:.0f} cm',
                      '< 12 cm (D4xx depth noise ~2 % of range)',
                      PASS if fw < 0.12 else (WARN if fw < 0.25 else FAIL))
        if 'width' in prof:
            R.add(sec, 'hall width (accumulated)', f'{prof["width"]:.2f} m',
                  f'~{args.hall_width:.1f} m', PASS if abs(prof['width'] - args.hall_width) < 0.25
                  else WARN)
        # same end walls as the lidar, tracked per cloud
        lprof = ctx['lidar_prof']
        if 'width' in lprof:
            u = np.array([np.cos(ctx['theta']), np.sin(ctx['theta'])])
            strip = (lprof['right']['pos'] + 0.15, lprof['left']['pos'] - 0.15)
            for name, e in ctx.get('lidar_ends', {}).items():
                arr = per_scan_line(wp, acc_i[band], rs_stamps, lprof['nrm'], u, e['pos'],
                                    win=0.5, t_range=strip, min_span=0.4)
                slope = end_wall_slope(arr, track, u, e['pos'])
                if slope is not None:
                    ctx.setdefault('rs_end_slopes', {})[name] = slope
                    R.add(sec, f'{name} end wall apparent shift vs viewing distance',
                          f'{slope["k"] * 100:+.1f} % (d = {slope["d_lo"]:.1f}-'
                          f'{slope["d_hi"]:.1f} m, {len(slope["dist"])} clouds)', '|.| < 2 %',
                          PASS if abs(slope['k']) < 0.02 else WARN)

    # lidar vs realsense per frame (odometry only over < 1 scan period)
    if 'lidar' in ctx:
        sp = ctx['lidar']
        lz = sp['lidar_z']
        meta = d['scan_meta']
        pairs = []
        for t, pc in d['clouds'][::max(1, args.pair_every)]:
            k = int(np.argmin(np.abs(sp['stamps'] - t)))
            if abs(sp['stamps'][k] - t) > 0.6 / EXPECTED_HZ[TOPIC_LIDAR]:
                continue
            pb = pc @ T[:3, :3].T + T[:3, 3]
            rh = np.hypot(pb[:, 0], pb[:, 1])
            s = pb[(np.abs(pb[:, 2] - lz) < 0.03) & (rh > 0.3) & (rh < 4.0), :2]
            if len(s) < 30:
                continue
            m = sp['si'] == k
            tb = beam_times(dict(stamps=sp['stamps'], si=sp['si'][m], bi=sp['bi'][m]), meta,
                            ctx.get('lidar_mode', 'none'))
            lo, ok1 = to_odom(track, sp['pb'][m][:, :2], tb)
            # bring lidar points into base_link at the cloud stamp
            x, y, yaw, ok2 = track.at(np.array([t]))
            if not (ok1.all() and ok2[0]):
                continue
            lb = (lo - [x[0], y[0]]) @ rot2(yaw[0])
            order = np.argsort(np.arctan2(lb[:, 1] - sp['T'][1, 3], lb[:, 0] - sp['T'][0, 3]))
            pairs.append((s, densify_scan(lb[order]), lb))
        if pairs:
            lpos = sp['T'][:2, 3]
            yaws = np.radians(np.arange(-6, 6.01, 0.25))
            meds = []
            trees = [cKDTree(l) for _, l, _ in pairs]
            for a in yaws:
                Rm = rot2(a)
                dd = np.concatenate([tr.query((s - lpos) @ Rm.T + lpos,
                                              distance_upper_bound=0.3)[0]
                                     for (s, _, _), tr in zip(pairs, trees)])
                dd = dd[np.isfinite(dd)]
                meds.append(np.median(dd) if len(dd) else np.inf)
            i0 = int(np.argmin(np.abs(yaws)))
            ib = int(np.argmin(meds))
            R.add(sec, 'RealSense slice vs lidar scan, per frame (median dist)',
                  f'{meds[i0] * 100:.1f} cm ({len(pairs)} frames)', '< 4 cm',
                  PASS if meds[i0] < 0.04 else (WARN if meds[i0] < 0.08 else FAIL))
            R.add(sec, 'best extra yaw RealSense->lidar', f'{math.degrees(yaws[ib]):+.2f} deg '
                  f'(median {meds[ib] * 100:.1f} cm)', '|.| < 1.5 deg',
                  PASS if abs(math.degrees(yaws[ib])) < 1.5 else WARN)
            bias = lidar_range_bias(pairs, lpos, meta['angle_inc'])
            if bias is not None:
                R.add(sec, 'lidar range minus RealSense range, same bearing (median)',
                      f'{bias["med"] * 100:+.1f} cm (IQR {bias["iqr"] * 100:.1f} cm, '
                      f'n={bias["n"]})', '|.| < 3 cm', PASS if abs(bias['med']) < 0.03 else WARN)
                R.add(sec, 'fit r_lidar = k * r_RealSense + b',
                      f'k = {bias["k"]:.3f}, b = {bias["b"] * 100:+.1f} cm '
                      f'(r = {bias["r_lo"]:.1f}-{bias["r_hi"]:.1f} m)', 'k ~ 1, b ~ 0',
                      PASS if abs(bias['k'] - 1) < 0.02 and abs(bias['b']) < 0.03 else WARN)
                ctx['range_bias'] = bias
            R.note(sec, 'The per-frame comparison uses the RealSense points within +-3 cm of '
                        'the lidar plane and the time-closest scan, both in base_link. It does '
                        'not depend on odometry quality, so it isolates the camera/lidar TFs. A '
                        'non-zero best yaw means one of the two static TFs needs that yaw '
                        '(which one cannot be told from this alone; the floor fit and the lidar '
                        'wall-angle mean help decide).')
            # example frame figure
            s, l, _ = pairs[len(pairs) // 2]
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.plot(l[:, 0], l[:, 1], 'k.', ms=1, label='lidar scan (densified)')
            ax.plot(s[:, 0], s[:, 1], 'r.', ms=1, alpha=0.5, label='RealSense slice @ lidar z')
            ax.plot(0, 0, 'b^', ms=8, label='base_link')
            ax.set_aspect('equal')
            ax.set_xlim(-1, 4.5)
            ax.set_ylim(-2.5, 2.5)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_title('one frame in base_link (no odometry involved)')
            fig.tight_layout()
            fig.savefig(os.path.join(out, '07_lidar_vs_realsense_frame.png'), dpi=110)
            plt.close(fig)

    interpret_scales(R, sec, ctx)

    # figures: accumulated map (hall-aligned if the lidar found the hall), side view
    t0 = ctx['t0']
    hall = 'theta' in ctx and 'lidar_prof' in ctx
    conv = (lambda q: to_hall(q, ctx['theta'], ctx['lidar_prof'])) if hall else (lambda q: q)
    fig, axs = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw=dict(height_ratios=[1.3, 1]))
    ax = axs[0]
    if len(wp):
        sel = rng.choice(len(wp), min(len(wp), 300000), replace=False)
        hw = conv(wp[sel])
        sc = ax.scatter(hw[:, 0], hw[:, 1], c=acc[band][sel, 2] - floor_h, s=0.3,
                        cmap='viridis', vmin=0, vmax=1.0, label='RealSense (8 cm - 1 m)')
        fig.colorbar(sc, ax=ax, label='height above floor [m]', shrink=0.8, pad=0.01)
        lo, hi = np.percentile(hw, 0.5, axis=0) - 0.5, np.percentile(hw, 99.5, axis=0) + 0.5
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(max(lo[1], -4), min(hi[1], 4))
    if 'lidar_po' in ctx:
        lp = ctx['lidar_po']
        ls = rng.choice(len(lp), min(len(lp), 100000), replace=False)
        hl = conv(lp[ls])
        ax.scatter(hl[:, 0], hl[:, 1], c='r', s=0.2, alpha=0.3, label='lidar')
    ht = conv(ctx['traj'])
    ax.plot(ht[:, 0], ht[:, 1], 'k-', lw=1, label='trajectory')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, markerscale=10, loc='upper right')
    ax.set_xlabel('along hall [m]' if hall else 'x [m] (odom)')
    ax.set_ylabel('across hall [m]' if hall else 'y [m]')
    ax.set_title('RealSense accumulated with odometry (walls band) and lidar overlay (red)')
    ax = axs[1]
    if hall:
        ss = rng.choice(len(acc), min(len(acc), 300000), replace=False)
        ax.scatter(conv(acc[ss, :2])[:, 1], acc[ss, 2], s=0.2, c='k', alpha=0.2)
        ax.axhline(floor_h, color='r', lw=0.6, label='floor fit')
        ax.axhline(-BASE_LINK_HEIGHT, color='g', lw=0.6, ls='--', label='expected floor')
        for side in ('left', 'right'):
            if side in ctx['lidar_prof']:
                ax.axvline(ctx['lidar_prof'][side]['pos'] - ctx['lidar_prof']['center'],
                           color='r', lw=0.6, ls=':', label='lidar wall' if side == 'left' else None)
        ax.set_xlabel('across hall [m]')
        ax.set_ylabel('z in odom [m]')
        ax.set_title('cross-section of the RealSense map: walls should be vertical, floor flat, '
                     'and the red dotted lidar walls should coincide with the RealSense walls')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(floor_h - 0.3, floor_h + 1.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, '05_realsense_map.png'), dpi=120)
    plt.close(fig)

    if floors:
        fl = np.array(floors)
        fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
        axs[0].plot(fl[:, 0] - t0, np.degrees(np.arctan(fl[:, 1])), '.')
        axs[0].set_ylabel('pitch err [deg]')
        axs[1].plot(fl[:, 0] - t0, -np.degrees(np.arctan(fl[:, 2])), '.')
        axs[1].set_ylabel('roll err [deg]')
        axs[2].plot(fl[:, 0] - t0, fl[:, 3] * 100, '.')
        axs[2].axhline(-BASE_LINK_HEIGHT * 100, color='g', ls='--')
        axs[2].set_ylabel('floor z [cm]')
        axs[2].set_xlabel('time [s]')
        for ax in axs:
            ax.grid(True, alpha=0.3)
        axs[0].set_title('RealSense floor-plane fit in base_link (should be ~0 / ~0 / expected z)')
        fig.tight_layout()
        fig.savefig(os.path.join(out, '06_realsense_floor.png'), dpi=110)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def write_report(R, out, bag, d):
    icon = {PASS: 'PASS', WARN: 'WARN', FAIL: '**FAIL**', INFO: 'info'}
    lines = [f'# Sanity check: `{bag}`', '',
             f'Duration {max(max(v) for v in d["recv"].values()) - min(min(v) for v in d["recv"].values()):.1f} s.'
             ' Figures are next to this file.', '',
             '| section | check | value | expected | status |', '|---|---|---|---|---|']
    for sec, name, val, exp, st in R.rows:
        lines.append(f'| {sec} | {name} | {val} | {exp} | {icon[st]} |')
    lines.append('')
    for sec, notes in R.notes.items():
        lines += [f'## {sec}', ''] + [n + '\n' for n in notes]
    figs = sorted(f for f in os.listdir(out) if f.endswith('.png'))
    lines += ['## Figures', ''] + [f'![{f}]({f})' for f in figs]
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    w = max(len(r[1]) for r in R.rows)
    print()
    cur = None
    for sec, name, val, exp, st in R.rows:
        if sec != cur:
            print(f'--- {sec}')
            cur = sec
        print(f'  [{st:4s}] {name:<{w}}  {val}   (expected {exp})')
    counts = {s: sum(r[4] == s for r in R.rows) for s in (PASS, WARN, FAIL)}
    print(f'\n{counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail. '
          f'Report: {os.path.join(out, "report.md")}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bag', help='rosbag2 directory')
    ap.add_argument('--out', help='output dir (default <bag>/report)')
    ap.add_argument('--hall-width', type=float, default=2.0, help='expected hall width [m]')
    ap.add_argument('--voxel', type=float, default=0.05, help='RealSense voxel size [m]')
    ap.add_argument('--rs-max-range', type=float, default=3.0, help='RealSense max range [m]')
    ap.add_argument('--cloud-stride', type=int, default=1, help='use every Nth point cloud')
    ap.add_argument('--floor-every', type=int, default=5, help='floor fit on every Nth cloud')
    ap.add_argument('--pair-every', type=int, default=2,
                    help='lidar/RealSense comparison on every Nth cloud')
    ap.add_argument('--lidar-min-range', type=float, default=0.20,
                    help='drop lidar returns closer than this (robot body) [m]')
    ap.add_argument('--lidar-max-range', type=float, default=8.0)
    ap.add_argument('--still-min', type=float, default=1.0,
                    help='min duration of a stationary period [s]')
    ap.add_argument('--duty-min', type=float, default=0.15,
                    help='|duty| above which a wheel must move in that direction')
    args = ap.parse_args()

    bag = args.bag.rstrip('/')
    out = args.out or os.path.join(bag, 'report')
    os.makedirs(out, exist_ok=True)
    print(f'Reading {bag} ...')
    d = read_bag(bag, args)
    R = Results()
    ctx = {}
    steps = [('Topics', lambda: check_topics(d, R, out)),
             ('Encoders/IMU/Odometry', lambda: ctx.update(check_motion(d, R, out, args))),
             ('Lidar', lambda: check_lidar(d, R, out, ctx, args)),
             ('RealSense', lambda: check_realsense(d, R, out, ctx, args))]
    for name, fn in steps:
        print(f'Checking {name} ...')
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - keep going, report the failure
            import traceback
            traceback.print_exc()
            R.add(name, 'check crashed', f'{type(e).__name__}: {e}', '-', FAIL)
    write_report(R, out, bag, d)


if __name__ == '__main__':
    main()

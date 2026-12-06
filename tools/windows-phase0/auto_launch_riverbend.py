r"""Hands-free SimCity relaunch to Riverbend (after golden_reset.ps1 -NoLaunch or its EA-dialog exit 3).

Stages (each with a timeout; any miss -> out\launch_fail.png + non-zero exit, nothing clicked blind):
  1. launch      : start SimCity.exe if not running (skip with --no-start)
  2. ea_ok       : EA Desktop "This game requires permissions" -> click Ok (blue-button pixel check)
  3. patcher     : 900x576 SimCity patcher -> click green Play (pixel check)
  4. intro/menu  : main window -> wait for the menu (blue SINGLE-PLAYER tab + light RESUME body);
                   at most ONE Esc (intro skip) - Esc on the menu itself opens OPTIONS
  5. resume      : click RESUME (light button pixel check)
  6. city        : read-only RPM until a sim (vtable 0xD20888) has tick in [--tick-lo, --tick-hi]
If SimCity is already in Riverbend (tick in range) it clicks/keys nothing and just reports.

usage:
  auto_launch_riverbend.py [--no-start] [--tick-lo 28390] [--tick-hi 28520] [--stage-timeout 90] [--esc-after 8]
  auto_launch_riverbend.py --cheetah PID        (press '3' once unless already Cheetah; verify pause 0 / speed 2.0)

stdout (machine-readable, last lines):
  launch : RIVERBEND_SIM=0x...  then  RIVERBEND_PID=<pid> TICK=<tick>          exit 0
  cheetah: CHEETAH_OK PID=<pid> PAUSE=0 SPEED=2.00                               exit 0
  failure: RIVERBEND_FAIL stage=<stage> error=<msg> + JSON line; screenshot out\launch_fail.png   exit 2

Coordinates were measured on 2026-12-02 (3440x1440 desktop):
  EA dialog Ok      : EA window centre + (+378, -173) px
  patcher Play      : (850, 498) in the 900x576 patcher window
  menu tab / Resume : (540, 271) / (624, 320) in a 1600-px-wide screenshot of the 1926x849 game window
Uses SendInput; only run when the user asked for automated relaunches.
"""
import argparse, ctypes, json, os, struct, subprocess, sys, time
from ctypes import wintypes as W

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from capture_od_snapshot import Proc  # noqa: E402

u32 = ctypes.WinDLL('user32', use_last_error=True)
g32 = ctypes.WinDLL('gdi32')
k32 = ctypes.WinDLL('kernel32', use_last_error=True)
u32.SendInput.argtypes = [W.UINT, ctypes.c_void_p, ctypes.c_int]
u32.GetDC.restype = W.HDC
u32.GetDC.argtypes = [W.HWND]
u32.ReleaseDC.argtypes = [W.HWND, W.HDC]
u32.SetForegroundWindow.argtypes = [W.HWND]
g32.GetPixel.restype = W.DWORD
g32.GetPixel.argtypes = [W.HDC, ctypes.c_int, ctypes.c_int]
k32.OpenProcess.restype = W.HANDLE
EXE = r'C:\Program Files\EA Games\SimCity\SimCity\SimCity.exe'


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [('dx', W.LONG), ('dy', W.LONG), ('mouseData', W.DWORD), ('dwFlags', W.DWORD), ('time', W.DWORD), ('dwExtraInfo', ctypes.c_size_t)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [('wVk', W.WORD), ('wScan', W.WORD), ('dwFlags', W.DWORD), ('time', W.DWORD), ('dwExtraInfo', ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [('mi', MOUSEINPUT), ('ki', KEYBDINPUT), ('pad', ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [('type', W.DWORD), ('u', _U)]


def send(*ins):
    arr = (INPUT * len(ins))(*ins)
    if u32.SendInput(len(ins), arr, ctypes.sizeof(INPUT)) != len(ins):
        raise OSError('SendInput failed (%d)' % ctypes.get_last_error())


def windows():
    out = []

    @ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def cb(h, _):
        if u32.IsWindowVisible(h) and not u32.IsIconic(h):
            b = ctypes.create_unicode_buffer(256); u32.GetWindowTextW(h, b, 256)
            r = W.RECT(); u32.GetWindowRect(h, ctypes.byref(r))
            out.append((h, b.value, r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True
    u32.EnumWindows(cb, 0)
    return out


def find(pred):
    for w in windows():
        if pred(w):
            return w
    return None


def pixel(x, y):
    dc = u32.GetDC(0); c = g32.GetPixel(dc, int(x), int(y)); u32.ReleaseDC(0, dc)
    return (c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff)


def focus(h):
    send(INPUT(1, _U(ki=KEYBDINPUT(0x12, 0, 0, 0, 0))), INPUT(1, _U(ki=KEYBDINPUT(0x12, 0, 2, 0, 0))))
    u32.SetForegroundWindow(h); time.sleep(0.3)


def click(h, sx, sy):
    focus(h)
    vx, vy, vw, vh = (u32.GetSystemMetrics(i) for i in (76, 77, 78, 79))
    ax, ay = int((sx - vx) * 65535 / (vw - 1)), int((sy - vy) * 65535 / (vh - 1))
    for fl in (0x1, 0x2, 0x4):
        send(INPUT(0, _U(mi=MOUSEINPUT(ax, ay, 0, fl | 0x8000 | 0x4000, 0, 0)))); time.sleep(0.1)


def key(h, vk):
    focus(h)
    sc = u32.MapVirtualKeyW(vk, 0)
    send(INPUT(1, _U(ki=KEYBDINPUT(vk, sc, 0, 0, 0)))); time.sleep(0.06)
    send(INPUT(1, _U(ki=KEYBDINPUT(vk, sc, 2, 0, 0))))


def fail(stage, msg):
    path = os.path.join(HERE, 'out', 'launch_fail.png')
    ps = ("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;$b=[System.Windows.Forms.SystemInformation]::VirtualScreen;"
          "$m=New-Object System.Drawing.Bitmap $b.Width,$b.Height;$g=[System.Drawing.Graphics]::FromImage($m);"
          "$g.CopyFromScreen($b.X,$b.Y,0,0,$m.Size);$m.Save('%s',[System.Drawing.Imaging.ImageFormat]::Png)" % path)
    subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True)
    print(json.dumps({'ok': False, 'stage': stage, 'error': msg, 'screenshot': path}))
    print('RIVERBEND_FAIL stage=%s error=%s' % (stage, msg.replace(' ', '_')), flush=True)
    sys.exit(2)


def wait(stage, timeout, fn, every=1.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = fn()
        if r:
            return r
        time.sleep(every)
    fail(stage, 'timeout %ds' % timeout)


def is_blue(c): return c[2] > 180 and c[0] < 110
def is_green(c): return c[1] > 140 and c[0] < 120 and c[2] < 140
def is_light(c): return min(c) > 185


def simcity_pid():
    out = subprocess.run(['tasklist', '/fi', 'imagename eq SimCity.exe', '/fo', 'csv', '/nh'], capture_output=True, text=True).stdout
    rows = [l.split('","') for l in out.strip().splitlines() if l.startswith('"SimCity')]
    return int(rows[0][1]) if len(rows) == 1 else None


def find_city(pid, lo, hi):
    class MBI(ctypes.Structure):
        _fields_ = [('BaseAddress', ctypes.c_void_p), ('AllocationBase', ctypes.c_void_p), ('AllocationProtect', W.DWORD),
                    ('RegionSize', ctypes.c_size_t), ('State', W.DWORD), ('Protect', W.DWORD), ('Type', W.DWORD)]
    p = Proc(pid); h = k32.OpenProcess(0x0410, False, pid); vt = struct.pack('<I', 0xD20888)
    addr, mbi = 0x10000, MBI()
    while addr < 0x7FFF0000 and k32.VirtualQueryEx(W.HANDLE(h), ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi)):
        base, size = mbi.BaseAddress or 0, mbi.RegionSize
        if mbi.State == 0x1000 and mbi.Protect in (0x04, 0x08, 0x40) and size <= 512 << 20:
            try:
                blk = p.rd(base, size)
            except Exception:
                blk = None
            i = blk.find(vt) if blk else -1
            while i != -1:
                if i % 4 == 0:
                    try:
                        t = p.u(base + i + 0x17a0)
                        if lo <= t <= hi:
                            return base + i, t
                    except Exception:
                        pass
                i = blk.find(vt, i + 4)
        addr = base + size
    return None


APP_PTR, APP_PAUSE, APP_SPEED = 0xE4FF44, 0x180, 0x184   # App singleton: +0x180 pause byte, +0x184 speed float


def app_state(pid):
    p = Proc(pid)
    app = p.u(APP_PTR)
    return p.rd(app + APP_PAUSE, 1)[0], struct.unpack('<f', p.rd(app + APP_SPEED, 4))[0]


def cheetah(pid, timeout):
    """Press '3' ONCE (only if not already Cheetah), then verify pause == 0 && speed == 2.0 via RPM."""
    if simcity_pid() != pid:
        fail('cheetah', 'pid %d is not the single running SimCity.exe' % pid)
    pause, speed = app_state(pid)
    if not (pause == 0 and abs(speed - 2.0) < 1e-3):
        gw = find(lambda w: w[1].startswith('SimCity') and w[4] > 1200)
        if not gw:
            fail('cheetah', 'SimCity game window not found')
        key(gw[0], 0x33)
        print('cheetah: sent key 3 once', flush=True)
        t0 = time.time()
        while time.time() - t0 < timeout:
            pause, speed = app_state(pid)
            if pause == 0 and abs(speed - 2.0) < 1e-3:
                break
            time.sleep(0.25)
        else:
            fail('cheetah', 'after key 3: pause %d speed %.2f (want 0 / 2.00)' % (pause, speed))
    print('CHEETAH_OK PID=%d PAUSE=%d SPEED=%.2f' % (pid, pause, speed), flush=True)


def main():
    ap = argparse.ArgumentParser(description='Hands-free SimCity relaunch to Riverbend, or --cheetah PID.')
    ap.add_argument('--no-start', action='store_true', help='do not start SimCity.exe (attach to a running launch)')
    ap.add_argument('--cheetah', type=int, metavar='PID', help='only: press 3 once and verify pause 0 / speed 2.0, then exit')
    ap.add_argument('--tick-lo', type=int, default=28390)
    ap.add_argument('--tick-hi', type=int, default=28520)
    ap.add_argument('--stage-timeout', type=int, default=90)
    ap.add_argument('--esc-after', type=float, default=8.0, help='send ONE Esc after this many s without the menu (-1: never)')
    a = ap.parse_args()
    T = a.stage_timeout

    if a.cheetah is not None:
        cheetah(a.cheetah, 10)
        return

    pid0 = simcity_pid()
    if pid0 and find(lambda w: w[1].startswith('SimCity') and w[4] > 1200):
        hit = find_city(pid0, a.tick_lo, a.tick_hi)   # already in Riverbend: no clicks, no keys
        if hit:
            print('RIVERBEND_SIM=%#x' % hit[0])
            print('RIVERBEND_PID=%d TICK=%d' % (pid0, hit[1]), flush=True)
            return
        other = find_city(pid0, 1, 0x7FFFFFFF)
        if other:   # a city is loaded but not the fresh golden one: never press keys in-city
            fail('city', 'a city is already loaded at tick %d (outside [%d, %d]) - run golden_reset.ps1 first'
                 % (other[1], a.tick_lo, a.tick_hi))
    if not a.no_start and not pid0:
        subprocess.Popen([EXE], cwd=os.path.dirname(EXE))
        print('launch: started SimCity.exe', flush=True)

    # 2+3: EA permission dialog (optional) until the 900x576 patcher (or an already-open game window) shows.
    def ea_or_patcher():
        pw = find(lambda w: w[1].startswith('SimCity') and (w[4], w[5]) == (900, 576))
        if pw:
            return ('patcher', pw)
        gw = find(lambda w: w[1].startswith('SimCity') and w[4] > 1200)
        if gw:
            return ('game', gw)
        ea = find(lambda w: w[1] == 'EA' and w[4] > 800)
        if ea:
            h, _, l, t, w, hh = ea
            ox, oy = l + w // 2 + 378, t + hh // 2 - 173
            for dx, dy in ((0, 0), (-20, 0), (20, 0), (0, -6), (0, 6)):
                if is_blue(pixel(ox + dx, oy + dy)):
                    click(h, ox + dx, oy + dy)
                    print('ea_ok: clicked Ok at', ox + dx, oy + dy, flush=True)
                    time.sleep(3)
                    return None
        return None
    kind, pw = wait('ea_ok/patcher', T * 2, ea_or_patcher, 1.5)
    if kind == 'patcher':
        h, _, l, t, w, hh = pw
        wait('patcher_ready', T, lambda: is_green(pixel(l + 850, t + 498)) or is_green(pixel(l + 860, t + 498)))
        click(h, l + 850, t + 498)
        print('patcher: clicked Play', flush=True)

    # 4: game window -> wait for the main menu (blue SINGLE-PLAYER tab + light RESUME button body).
    # Esc on the menu opens OPTIONS, so never loop it: at most ONE Esc (intro skip), only after the game
    # window has been up --esc-after seconds without the menu showing. Points measured 2026-12-02:
    # tab (540,271)=(0,149,255); RESUME body (600,322)/(700,322)=(228,229,230); (560,345) is the gap.
    esc = {'sent': False, 'seen': None}

    def menu():
        gw = find(lambda w: w[1].startswith('SimCity') and w[4] > 1200)
        if not gw:
            return None
        h, _, l, t, w, hh = gw
        s = w / 1600.0 if w > 1600 else 1.0
        if (is_blue(pixel(l + 540 * s, t + 271 * s)) and is_light(pixel(l + 600 * s, t + 322 * s))
                and is_light(pixel(l + 700 * s, t + 322 * s))):
            return gw
        esc['seen'] = esc['seen'] or time.time()
        if a.esc_after >= 0 and not esc['sent'] and time.time() - esc['seen'] >= a.esc_after:
            key(h, 0x1B)
            esc['sent'] = True
            print('menu: sent one Esc (intro skip)', flush=True)
        return None
    gw = wait('menu', T * 2, menu, 2.0)
    h, _, l, t, w, hh = gw
    s = w / 1600.0 if w > 1600 else 1.0
    click(h, l + 624 * s, t + 320 * s)
    print('resume: clicked RESUME', flush=True)

    pid = simcity_pid()
    if not pid:
        fail('city', 'no single SimCity.exe')
    hit = wait('city', T * 3, lambda: find_city(pid, a.tick_lo, a.tick_hi), 3.0)
    print('RIVERBEND_SIM=%#x' % hit[0])
    print('RIVERBEND_PID=%d TICK=%d' % (pid, hit[1]), flush=True)


if __name__ == '__main__':
    main()

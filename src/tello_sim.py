import argparse
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from tello_paths import ROOT
from types import ModuleType, SimpleNamespace
from tello_firmware import Firmware

import cv2
import mujoco as mj
import numpy as np

import tello_settings as settings
import tello_launch as launcher
import tello_vision as vision
import tello_collision
from tello_body import assets, catalog, visuals
from tello_dynamics import MASS, RADIUS, RESERVE, Airframe
from tello_scripts import execute

RESEARCH = launcher.RESEARCH
COLORS = catalog(RESEARCH)
PAD_IMAGE = ROOT / "assets" / "tello-pad.png"
PAD_SIDE = 3.0
PAD_BOUNDS = (16, 91, 258, 333)
# Default for direct SimFlight users. The launcher reads the checkout's LAUNCH_SPOTS.
PARK_X_CM = ((-120,-120), (120,-120), (120,120), (-120,120), (0,0))
HUB_PIXELS = ((137,212), (43,305), (230,305), (230,120), (43,120))


def pad_xy(pixel):
    left,top,right,bottom = PAD_BOUNDS
    horizontal,vertical = pixel
    return (PAD_SIDE*((horizontal-left)/(right-left)-.5),
            PAD_SIDE*(.5-(vertical-top)/(bottom-top)))


LAUNCH_X_CM = tuple(tuple(round(value*100,2) for value in pad_xy(pixel)) for pixel in HUB_PIXELS)
ARMS = [(-.044,-.041),(-.044,.041),(.044,-.041),(.044,.041)]
MIX = np.linalg.inv([[1]*4, [point[1] for point in ARMS],
                     [-point[0] for point in ARMS], [.008,-.008,-.008,.008]])


@lru_cache(maxsize=1)
def pad_texture():
    return PAD_IMAGE.read_bytes()


def scene(starts):
    meshes, files = assets()
    files["pad.png"] = pad_texture()
    bodies = []
    motors = []
    for index, ((east,north),color) in enumerate(zip(starts,COLORS),1):
        heading = np.degrees(np.arctan2(-north,-east)) if east or north else 0
        bodies.append(f"""
        <body name="Tello{index}" euler="0 0 {heading}" pos="{east/100} {north/100} .022">
          <freejoint/>
          <inertial mass="{MASS}" pos="0 0 0" diaginertia=".00009 .00010 .00016"/>
          <geom type="box" size=".035 .019 .012" rgba="0 0 0 0"/>
          <geom type="ellipsoid" pos="0 0 .01" size=".036 .021 .009" rgba="0 0 0 0"/>
          <geom type="box" pos="-.012 0 .018" size=".005 .014 .002" rgba="0 0 0 0"/>
          <geom type="cylinder" pos=".036 0 0" size=".007 .003" euler="0 90 0" rgba="0 0 0 0"/>
          <camera name="front{index}" pos=".042 0 0" xyaxes="0 -1 0 0 0 1" fovy="{vision.FRONT_VFOV}" resolution="1280 720"/>
          <camera name="down{index}" pos="{' '.join(map(str,vision.MOUNT))}" xyaxes="0 -1 0 1 0 0"
                  fovy="{vision.vfov(vision.DEFAULT_HFOV)}" resolution="320 240"/>
          {visuals(index,color,ARMS)}
        """)
        for rotor,(side,end) in enumerate(ARMS):
            name = f"motor{index}_{rotor}"
            spin = .008 if rotor in (0,3) else -.008
            bodies.append(f"""
              <geom type="capsule" fromto="0 0 0 {side} {end} 0" size=".005" rgba="0 0 0 0"/>
              <geom type="cylinder" pos="{side} {end} -.003" size=".008 .017" rgba="0 0 0 0"/>
              <geom name="disk{index}_{rotor}" type="cylinder" pos="{side} {end} .016" size="{RADIUS} .0015" rgba="0 0 0 0"/>
              <site name="{name}" pos="{side} {end} 0" size=".001" rgba="0 0 0 0"/>
            """)
            motors.append(f'<motor site="{name}" gear="0 0 1 0 0 {spin}" ctrlrange="0 .42"/>')
        bodies.append("</body>")
    return mj.MjModel.from_xml_string(f"""
    <mujoco model="Tello EDU formation lab">
      <option timestep=".002"/>
      <visual><headlight ambient=".27 .27 .29" diffuse=".14 .14 .14" specular=".08 .08 .08"/></visual>
      <asset>
        {meshes}
        <texture name="print" type="2d" file="pad.png"/>
        <material name="Slate" texture="print" rgba=".85 .85 .85 1" specular=".03"/>
        <material name="Grid" texture="print" rgba=".85 .85 .85 1" specular=".03"/>
        <material name="Original" texture="print" rgba=".74 .74 .74 1" specular=".025"/>
        <mesh name="artwork" scale="{PAD_SIDE} {PAD_SIDE} 1"
          vertex="-.5 -.5 0  .5 -.5 0  .5 .5 0  -.5 .5 0  0 0 -.001"
          texcoord="0 1  1 1  1 0  0 0  .5 .5"
          face="0 1 2  0 2 3  1 0 4  2 1 4  3 2 4  0 3 4"/>
      </asset>
      <worldbody>
        <light name="ceiling" pos="-.45 .4 3.2" dir=".12 -.1 -1" cutoff="54" exponent="1" attenuation="1 0 .015" castshadow="true"/>
        <light name="daylight" pos="3 1.5 3" dir="-1 -.38 -1" directional="true" castshadow="true"/>
        <light pos="1 0 0" dir="-.5 0 1" directional="true" castshadow="false" diffuse=".46 .45 .43" specular=".12 .12 .12"/>
        <geom group="3" type="plane" size="4 4 .1" rgba=".07 .10 .14 1"/>
        <geom group="3" name="m12" type="box" size="{PAD_SIDE/2} {PAD_SIDE/2} .01" pos="0 0 -.009" rgba=".06 .06 .06 1"/>
        <geom group="3" name="pad_surface" type="mesh" mesh="artwork" pos="0 0 .002" material="Original" contype="0" conaffinity="0"/>
        {''.join(bodies)}
      </worldbody>
      <actuator>{''.join(motors)}</actuator>
    </mujoco>""",assets=files)


class Finished(Exception):
    pass


class SimFlight:
    def __init__(self, plan, args):
        self.colors = COLORS
        self.model = scene(getattr(args, "starts", PARK_X_CM))
        self.radio = Firmware()
        self.leader = None
        self.notice = ""
        self.fall_until = None
        self.fleet(5)
        self.data = mj.MjData(self.model)
        self.damage = tello_collision.RotorDamage(self.model)
        mj.mj_forward(self.model,self.data)
        self.xyz = self.data.qpos.reshape(5,7)[:,:3]
        self.rates = self.data.qvel.reshape(5,6)
        self.target = self.xyz.copy()
        self.speed = np.full((5,1),.45)
        self.viewer = None
        self.rounds = 0
        self.cycle_length = len(plan.origin_cycle) if plan else 0
        self.limit = args.cycles*self.cycle_length
        self.entry_rounds = getattr(args, "entry_rounds", 2)
        self.single = False
        self.single_index=0
        self.central = False
        self.flying = np.zeros(5,dtype=bool)
        self.yaw_goal = np.arctan2(self.data.xmat[1:,3],self.data.xmat[1:,0])
        self.phase = "Ready"
        self.output = None
        self.commanded = False
        self.ticks = 0
        self.closest = np.inf
        self.rng = np.random.default_rng(args.seed)
        self.pairs = np.triu_indices(5,1)
        self.landing = False
        self.pad = False
        self.air = Airframe(self.rng, self.xyz, self.model.opt.timestep)
        self.queued = {}
        self.mat = "Original"
        self.waiting_since = None
        self.optics = getattr(args,"optics",settings.CAMERA_DEFAULTS).copy()
        self.sensor_rng = np.random.default_rng(args.seed+101)
        self.down_ids=[self.model.camera(f"down{i}").id for i in range(1,6)]
        self.configure_position(getattr(args,"position","realistic"),getattr(args,"hfov",vision.DEFAULT_HFOV))
        self.floor_ids = {self.model.geom("m12").id, 0}

    def configure_position(self,mode,hfov,optics=None):
        if getattr(self,"position_mode",None)==mode and self.hfov==hfov and (optics is None or optics==self.optics):
            return
        if optics is not None:
            self.optics=optics.copy()
        self.position_mode=mode
        self.hfov=hfov
        self.model.cam_fovy[self.down_ids]=vision.vfov(hfov)
        self.print_png=pad_texture()
        texture,ref=vision.artwork(self.print_png)
        previous=getattr(self,"camera",None)
        self.camera=vision.Camera(texture,hfov,self.sensor_rng,self.optics)
        if previous is not None and self.optics["auto_exposure"]:
            self.camera.gain[:]=previous.gain
        self.trackers=[vision.Tracker(ref,hfov) for _ in range(5)]
        if mode=="perfect":
            self.air.position[:]=self.xyz
            self.air.velocity[:]=self.rates[:,:3]

    @property
    def launch_height(self):
        # Bring the downward camera into the M12 recognition band.
        return 1.0 if self.position_mode=="realistic" else .84

    def navigation(self,rotation):
        air=self.air
        perfect=self.position_mode=="perfect"
        if not perfect:
            air.predict(self.data.qacc.reshape(5,6)[:,:3],self.flying)
        if self.ticks%25==0:
            height=air.sample_height(self.xyz[:,2])
            if not perfect:
                air.correct_height(height)
        if perfect and not (self.viewer and self.viewer.vision_debug):
            return
        self.camera.record(self.data.time,self.data.cam_xpos[self.down_ids],self.data.cam_xmat[self.down_ids])
        # Integer phase accumulator keeps non-divisors of 100 Hz on schedule.
        if (self.ticks//5*self.optics["camera_fps"])%100 >= self.optics["camera_fps"]:
            return
        for i in np.flatnonzero(self.flying):
            image,dt=self.camera.capture(i,self.mat,self.xyz)
            if dt>.25:
                self.trackers[i].prev=None
            attitude=rotation[i]@cv2.Rodrigues(air.attitude_bias[i])[0]
            fix,flow=self.trackers[i].observe(image,air.position[i,2],attitude,self.pad,dt,air.velocity[i])
            if not perfect:
                air.correct_image(i,fix,flow)

    def switching(self):
        return self.viewer is not None and self.viewer.pending is not None

    def change_routine(self, plan, cycles):
        self.single = False
        self.single_index=0
        self.landing = False
        self.leader = None
        self.fleet(5)
        self.notice = ""
        self.start_keepalive()
        self.radio.held.fill(False)
        self.queued.clear()
        self.commanded = False
        self.rounds = 0
        self.closest = np.inf
        self.cycle_length = len(plan.origin_cycle) if plan else 0
        self.limit = cycles*self.cycle_length
        holding = self.radio.link & ~self.radio.descending
        self.target[holding] = self.air.position[holding]
        self.speed.fill(.45)
        self.yaw_goal[:] = np.arctan2(self.data.xmat[1:,3],self.data.xmat[1:,0])

    def fleet(self, count):
        self.count = count
        self.tello_mgr = SimpleNamespace(tellos=[SimpleNamespace(num=i+1) for i in range(count)])

    def start_keepalive(self):
        self.radio.keepalive = True

    def stop_keepalive(self):
        self.radio.keepalive = False

    def keepalive_hold(self, num):
        self.radio.held[num-1] = True

    def keepalive_release(self, num):
        self.radio.held[num-1] = False

    def monitor_leader(self):
        self.radio.monitor = True

    def begin_descent(self, i):
        self.queued.pop(i, None)
        self.target[i, :2] = self.air.position[i, :2]
        self.target[i, 2] = -.08
        self.speed[i] = .45

    def safety(self):
        fw = self.radio
        for i, cause in fw.update(self.data.time, self.flying, self.air.charge, self.leader):
            self.begin_descent(i)
            self.notice = f"Drone {i+1} auto-land / {cause}"
            print(f"{self.data.time:.2f}s {self.notice}")
        if fw.descending.any():
            for contact in self.data.contact:
                if self.floor_ids.intersection(contact.geom):
                    i = int(max(self.model.geom_bodyid[contact.geom])) - 1
                    if i >= 0 and fw.descending[i]:
                        self.flying[i] = False
                        fw.descending[i] = False
                        self.target[i] = self.air.position[i]
                        fw.ack[i] = "landed"
                        if fw.reason[i]:
                            print(f"{self.data.time:.2f}s drone {i+1} landed / {fw.reason[i]}")
            if not self.flying.any() and not self.landing:
                raise Finished

    def control(self):
        self.safety()
        rotation = self.data.xmat[1:].reshape(5,3,3)
        for index, (due, point, speed) in list(self.queued.items()):
            if self.data.time >= due:
                del self.queued[index]
                if not self.flying[index] or not self.radio.receive(index,self.data.time,"go"):
                    self.radio.ack[index] = "no ACK"
                    continue
                self.target[index] = point
                self.speed[index] = speed
        gyro = self.air.navigate(self.rates)
        self.navigation(rotation)
        request = (self.target-self.air.position)*1.65
        request *= np.minimum(1,self.speed/np.maximum(.001,np.linalg.norm(request,axis=1,keepdims=True)))
        acceleration = np.clip(4*(request-self.air.velocity),[-1.,-1.,-1.6],[1.,1.,1.6])
        acceleration[:,2] += 9.81
        local = np.einsum("nji,nj->ni",rotation,acceleration)
        local -= np.cross(self.air.attitude_bias,local)
        yaw = np.arctan2(rotation[:,1,0],rotation[:,0,0]) + self.air.attitude_bias[:,2]
        error = (yaw-self.yaw_goal+np.pi)%(2*np.pi)-np.pi
        torque = np.column_stack((-.004*local[:,1],.004*local[:,0],-.006*error))
        torque -= gyro*[.0034,.0036,.0018]
        thrust = MASS*acceleration[:,2]/np.maximum(.8,rotation[:,2,2])
        demand = np.column_stack((thrust,torque)) @ MIX.T
        self.power = self.air.motors(demand, self.data.ctrl)
        self.power[~self.flying] = 0
        self.damage.apply(self.power,self.data.time)
        self.data.xfrc_applied[1:,:3] = self.air.forces(self.xyz,self.rates,rotation,self.data.ctrl)
        minimum = np.linalg.norm(self.xyz[self.pairs[0]]-self.xyz[self.pairs[1]],axis=1).min()
        self.closest = min(self.closest,minimum)

    def sleep(self, seconds):
        for tick in range(round(seconds/self.model.opt.timestep)):
            if self.ticks%5==0:
                self.control()
            self.data.ctrl[:] += self.air.response*(self.power.ravel()-self.data.ctrl)
            mj.mj_step(self.model,self.data)
            self.damage.contacts(self.model,self.data)
            if self.damage.damaged.any():
                self.power[self.damage.failed]=0
                self.flying[self.data.time>=self.damage.cutoff]=False
            if self.position_mode=="perfect":
                self.air.position[:]=self.xyz
                self.air.velocity[:]=self.rates[:,:3]
            self.ticks += 1
            if self.fall_until is not None and self.data.time >= self.fall_until:
                self.fall_until = None
                if not self.flying.any() and not self.landing:
                    raise Finished
            if self.viewer and self.ticks%10==0:
                self.viewer.sync()
                if self.viewer.stop and not self.landing:
                    raise Finished

    def takeoff(self, tello="All", sync=True):
        selected = np.arange(5) < self.count
        if self.single:
            selected = np.arange(5) == self.single_index
        if tello != "All":
            selected &= np.arange(5) == tello-1
        launching = selected & ~self.flying & ~self.damage.damaged
        if np.any(launching & ((self.air.charge <= RESERVE) | ~self.radio.link)):
            raise ValueError("Takeoff refused / battery reserve or link offline")
        for i in np.flatnonzero(launching):
            self.radio.reason[i] = ""
            self.radio.receive(i,self.data.time,"takeoff")
        self.phase = "Takeoff" if launching.any() else "Transition"
        self.target[launching,2] = self.launch_height
        self.flying[launching] = True
        self.settle()

    def land(self, tello="All", sync=True):
        self.phase = "Landing"
        self.landing = tello == "All"
        selected = np.ones(5, bool) if self.landing else np.arange(5) == tello-1
        # Each aircraft must receive the land command. A disconnected drone
        # continues until its own watchdog fires or a retry reaches it.
        deadline = self.data.time + self.radio.TIMEOUT + 6
        while (self.flying & selected).any():
            for i in np.flatnonzero(self.flying & selected & ~self.radio.descending):
                if self.radio.receive(i,self.data.time,"land"):
                    self.radio.descending[i] = True
                    self.begin_descent(i)
            if not sync:
                return
            self.sleep(.1)
            if self.data.time > deadline:
                raise RuntimeError("Landing incomplete")
        if self.landing:
            self.sleep(.3)

    def hover_check(self):
        self.phase = "Hover check"
        self.sleep(2)
        positions, ranges, barometers = [], [], []
        for sample in range(60):
            self.sleep(.5)
            positions.append(self.xyz.copy())
            ranges.append(self.air.range_cm.copy())
            barometers.append(self.air.barometer.copy())
        print("30 s simulated hover, five aircraft sampled at 2 Hz")
        print("Mean physical XYZ standard deviations (cm):",
              (100*np.std(positions,axis=0).mean(axis=0)).round(2))
        print(f"Range mean {np.mean(ranges):.2f} cm, mean within-drone SD "
              f"{np.std(ranges,axis=0).mean():.2f} cm, barometer SD "
              f"{100*np.std(barometers,axis=0).mean():.2f} cm")
        for filename, stop in [("hover_test_20260930_153224.csv",9),
                               ("movement_test_20260930_153308.csv",5.6)]:
            path = RESEARCH / filename
            if not path.exists():
                continue
            samples = np.genfromtxt(path, names=True, delimiter=",")
            hover = samples[samples["t_s"]<stop]
            print(f"{filename} ({len(hover)} samples): range mean "
                  f"{hover['tof'].mean():.2f} cm, SD {hover['tof'].std():.2f} cm, "
                  f"barometer SD {100*hover['baro'].std():.2f} cm")

    def cut_motors(self, i):
        self.queued.pop(i,None)
        self.flying[i] = self.radio.descending[i] = False
        self.radio.reason[i] = "motor cut"
        self.data.ctrl.reshape(5,4)[i] = 0
        if hasattr(self,"power"):
            self.power[i] = 0
        self.fall_until = self.data.time+1
        self.notice = f"Drone {i+1} emergency motor cut"

    def emergency(self, tello):
        for i in np.flatnonzero(self.flying):
            if tello == "All" or tello == i+1:
                self.cut_motors(i)
        self.sleep(1)
        raise Finished

    def straight_from_pad(self, *, x, y, z, speed, pad, tello, sync=True):
        if not self.pad or pad!="m12" or tello not in range(1,6) or speed<=0:
            raise ValueError("Expected m12, drone 1–5 and positive speed")
        if not self.central:
            phases = ("Scatter","Converge","Align")[-self.entry_rounds:]
            self.phase = phases[self.rounds] if self.rounds < len(phases) else f"Cruise {self.rounds-len(phases)+1}"
        point = np.array([x,y,z],dtype=float)/100
        if not self.flying[tello-1] or self.radio.descending[tello-1]:
            self.commanded = True
            return
        self.queued[tello-1] = (self.data.time+self.rng.uniform(.035,.11),
                                point, speed/100)
        self.commanded = True

    def settle(self):
        # A drifting estimate can miss a waypoint indefinitely. Keep stepping
        # physics and polling the viewer until arrival or a flight interruption.
        stable = 0
        self.waiting_since = self.data.time
        try:
            while stable < 3:
                self.sleep(.1)
                active = self.flying & ~self.damage.damaged
                if self.single:
                    active[np.arange(5)!=self.single_index]=False
                if not active.any():
                    if self.fall_until is not None:
                        self.sleep(1)
                    if self.damage.damaged.any():
                        raise Finished
                    return
                error = (self.target - self.air.position)[active]
                close = np.linalg.norm(error, axis=1).max() < .055
                slow = np.linalg.norm(self.air.velocity[active], axis=1).max() < .105
                stable = stable + 1 if close and slow and not self.queued else 0
            for i in np.flatnonzero(active & self.radio.link):
                if self.radio.ack[i] in ("takeoff","go"):
                    self.radio.ack[i] += " ok"
        finally:
            self.waiting_since = None

    def wait_sync(self):
        if not self.commanded:
            return
        self.settle()
        self.commanded = False
        self.rounds += 1
        if self.limit and self.rounds >= self.entry_rounds+self.limit:
            raise Finished

    @contextmanager
    def individual_behaviours(self):
        yield
        if self.central:
            self.wait_sync()

    sync_these = individual_behaviours
    pause = sleep

    def _get_tello_ip(self, sn):
        return "sim-" + sn

    def level(self, pad, sync):
        self.wait_sync()
        self.sleep(3.5)
        for i in np.flatnonzero(self.flying):
            if self.radio.receive(i,self.data.time,"level"):
                self.target[i,2] = self.air.position[self.leader-1,2]
        self.speed.fill(.5)
        self.settle()

    def run_individual(self, behaviour, **kwargs):
        behaviour(**kwargs)

    def pad_detection_on(self, **kwargs):
        self.pad = True

    def pad_detection_off(self, **kwargs):
        self.pad = False

    def set_pad_direction(self, direction, **kwargs):
        if direction != "downward":
            raise ValueError(direction)


def run_builtin(flight, sim, name, control, cycles, argv):
    if name in ("hover_test", "movement_test"):
        from tello_bench import run_script
        return run_script(RESEARCH,name,sim,argv)
    if name=="hover-check":
        sim.pad=True
        sim.takeoff()
        return sim.hover_check()
    return launcher.run_main(flight,sim,argv,control,cycles,Finished)


def main():
    sys.path.insert(0,str(RESEARCH))
    transport = ModuleType("tello_sdk.fly_tello")
    transport.FlyTello = SimFlight
    sys.modules[transport.__name__] = transport
    from formations import formation_control as flight

    parser = argparse.ArgumentParser(description="Offline MuJoCo Tello formation lab")
    parser.set_defaults(starts=LAUNCH_X_CM, entry_rounds=3)  # Legacy checkout
    if hasattr(flight,"LAUNCH_SPOTS"):
        parser.set_defaults(entry_rounds=2, starts=[(spot["x"],spot["y"]) for spot in flight.LAUNCH_SPOTS])
    names = sorted(flight.SLOT_OFFSETS)+["hover_test","movement_test","hover-check"]
    parser.add_argument("formation",choices=names+["collision-demo","line_hold"],nargs="?")
    parser.add_argument("--hover-check",action="store_true",help="Compare 30 s simulated hover with recorded sensor data")
    parser.add_argument("--underside",action="store_true",help="Inspect the first drone from beneath")
    parser.add_argument("--manual",action="store_true",help="Open the placement and manual flight panel")
    parser.add_argument("--close-up",action="store_true",help="Start the viewer following drone 1")
    parser.add_argument("--paused",action="store_true",help="Show the launch layout before takeoff")
    parser.add_argument("--headless",action="store_true")
    parser.add_argument("--cycles",type=int,default=1,help="Cruise cycles, 0 for continuous")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--control",choices=("centralized","decentralized"))
    parser.add_argument("--position",choices=("perfect","realistic"))
    parser.add_argument("--down-hfov",type=float,dest="hfov")
    parser.add_argument("--camera-fps",type=int,choices=range(5,31),metavar="5..30")
    launcher.flight_options(parser)
    args = parser.parse_args()
    layout=settings.load(names)
    args.optics={k:layout[k] for k in settings.CAMERA_DEFAULTS}
    if args.camera_fps is not None:
        args.optics["camera_fps"]=args.camera_fps
    args.position=args.position or layout.get("position","realistic")
    if args.hfov is None:
        args.hfov=layout.get("hfov",vision.DEFAULT_HFOV)
    if not 35<=args.hfov<=115:
        parser.error("Downward horizontal FOV must be 35 to 115 degrees")
    args.control = args.control or layout["control"]
    flight.random.seed(args.seed)
    if args.cycles<0 or (args.headless and not args.cycles):
        parser.error("Headless runs require a positive cycle count")
    if args.manual and args.headless:
        parser.error("Manual controls require a window")
    first = "manual" if args.manual else "hover-check" if args.hover_check else args.formation
    if args.headless:
        run(flight,args,first or "diamond",None)
        return
    from tello_window import Window
    window = Window(names,first or "idle",args.cycles,args.control)
    window.optics=args.optics
    window.position_mode,window.hfov=args.position,args.hfov
    if args.manual:
        window.start_edit = True
    if args.underside:
        window.run("underside")
    elif args.close_up:
        window.run("focus")
    try:
        while True:
            if window.pending:
                window.selected = window.pending
                window.pending = None
                args.optics=window.optics
                args.position,args.hfov=window.position_mode,window.hfov
                args.cycles = window.cycles
                args.control = window.running_mode = window.control
                window.running_item = (window.scripts[int(window.selected.split("-")[1])]
                                       if window.selected.startswith("script-") else None)
                try:
                    run(flight,args,window.selected,window)
                except (RuntimeError, ValueError, OSError) as error:
                    print(error)
                    if hasattr(window,"sim") and window.sim.flying.any() and not window.pending:
                        sim=window.sim
                        window.paused=False
                        try:
                            sim.land()
                            window.status=f"{error} / landed"
                        except RuntimeError:
                            window.status="Landing incomplete / R to reset"
                    else:
                        window.status=str(error)[:70]
                window.active = False
            window.draw()
            time.sleep(.02)
    finally:
        window.close()


def run(flight,args,name,window):
    control=args.control
    argv=[]
    if name not in ("manual","idle"):
        item=window.running_item if window and window.running_item else launcher.preset(name)
        if not (window and window.running_item) and item["file"]=="main.py":
            item["args"] += launcher.extra_args(args)
        name,control,argv=launcher.resolve(item,control)
        if window:
            window.running_mode=control
        print("Launch",item["file"],argv)
    def plan_for(routine):
        if control=="decentralized" and routine in flight.SLOT_OFFSETS:
            return flight.build_plan(routine,5)
        return None

    plan = plan_for(name)
    if window and not window.reset_requested and hasattr(window,"sim"):
        sim = window.sim
        if sim.damage.damaged.any() and name not in ("manual","idle"):
            if sim.flying.any():
                sim.land()
            window.status="Rotor damage / reset with R"
            return
        if name != "idle":
            sim.change_routine(plan,args.cycles)
    else:
        sim = SimFlight(plan,args)
    sim.central = False
    sim.viewer = window
    if window:
        window.attach(sim)
        if name=="idle" and not sim.flying.any():
            window.status = "Select a routine, M or P"
            return
        if args.paused:
            args.paused = False
            window.paused = True
            window.sync()
    flight.TELLO = sim
    flight.time = sim
    try:
        if name=="idle":
            sim.phase = "Holding position"
            while True:
                sim.sleep(.02)
        elif name=="manual":
            window.pilot.begin(window.start_edit)
            window.start_edit = False
            window.pilot.fly()
        elif name=="collision-demo":
            tello_collision.demo(sim)
        elif name.endswith(".py"):
            sim.phase="Python"
            def launch(routine):
                routine,mode,words=launcher.resolve(launcher.preset(routine),control)
                sim.change_routine(plan_for(routine),args.cycles)
                run_builtin(flight,sim,routine,mode,args.cycles,words)
            execute(RESEARCH/name,argv,sim,window.builtins,launch,Finished)
        else:
            run_builtin(flight,sim,name,control,args.cycles,argv)
    except (ValueError,OSError,SyntaxError,SystemExit,ImportError,TypeError,AttributeError) as error:
        if not window or (isinstance(error,SystemExit) and not error.code):
            raise
        print("Launch failed",error)
        if sim.flying.any() and not sim.landing and not sim.switching():
            sim.land()
        window.status=f"Launch failed  {error}"[:85]
        return
    except (Finished,KeyboardInterrupt):
        if sim.flying.any() and not sim.landing and not sim.switching():
            sim.land()
    if sim.switching():
        return
    if sim.flying.any() and not sim.landing:
        sim.land()
    if window:
        window.status = sim.notice or "Landed - select a run"
    print(f"{name}: {sim.rounds} moves, {sim.data.time:.1f}s simulated, minimum separation {100*sim.closest:.1f} cm")
    print(f"Battery remaining: {sim.air.charge.min():.1%}–{sim.air.charge.max():.1%}, missed pad updates: {sim.air.missed}")
    if sim.damage.damaged.any():
        print("Damaged drones:",np.flatnonzero(sim.damage.damaged)+1)
        if window:
            window.status="Rotor damage / reset with R"
    elif 100*sim.closest < flight.MIN_SLOT_SEPARATION_CM:
        print(f"WARNING: simulated separation fell below {flight.MIN_SLOT_SEPARATION_CM} cm during flight")
        if window:
            window.status = "Landed - spacing warning"


if __name__ == "__main__":
    main()

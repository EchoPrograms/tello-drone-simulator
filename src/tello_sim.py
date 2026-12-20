import argparse
import json
from pathlib import Path
import tello_research as research
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from tello_paths import ROOT
from types import ModuleType, SimpleNamespace
from tello_firmware import Firmware
from tello_link import Link, PROFILES

import mujoco as mj
import numpy as np

import tello_settings as settings
import tello_launch as launcher
import tello_vision as vision
from tello_dynamics import AIRFLOW, PACKS
import lab_config
import tello_collision
from tello_body import assets, catalog, visuals
from tello_dynamics import MASS, RADIUS, RESERVE, Airframe, ranges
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


def scene(starts,c=None,fragments=(), *, templates=None):
    meshes, files = assets()
    tiles,base=lab_config.floor(c)
    tiles+='<texture name="bare" type="2d" builtin="flat" rgb1=".18 .22 .27" width="64" height="64"/><texture name="checks" type="2d" builtin="checker" rgb1=".18 .22 .27" rgb2=".23 .27 .32" width="256" height="256"/>'
    slab,grid="bare","checks"
    files["pad.png"] = pad_texture()
    bodies = []
    motors = []
    for index, ((east,north),color) in enumerate(zip(starts,COLORS),1):
        hw=c["hardware"][color] if c else {}
        paint=hw.get("paint",color) if c and c["skin"] else color
        if paint not in ("BLUE","BLACK","RED","YELLOW","GREEN"):paint=color
        heading = np.degrees(np.arctan2(-north,-east)) if east or north else 0
        mass=hw.get("mass_g",87)*.001
        mass+={"Standard":-.007,"TT":.009}.get(hw.get("model"),0)
        com="0 0 0" if not c else f"{hw['trim_x_mm']*.001+.00012*np.sin(index)} {hw['trim_y_mm']*.001+.00012*np.cos(index)} 0"
        if c:heading+=c.get("yaw_error",[0]*5)[index-1]
        bodies.append(f"""
        <body name="Tello{index}" euler="0 0 {heading}" pos="{east/100} {north/100} .022">
          <freejoint/>
          <inertial mass="{mass}" pos="{com}" diaginertia="{.00009*mass/MASS} {.0001*mass/MASS} {.00016*mass/MASS}"/>
          <geom type="box" size=".035 .019 .012" rgba="0 0 0 0"/>
          <geom type="ellipsoid" pos="0 0 .01" size=".036 .021 .009" rgba="0 0 0 0"/>
          <geom type="box" pos="-.012 0 .018" size=".005 .014 .002" rgba="0 0 0 0"/>
          <geom type="cylinder" pos=".036 0 0" size=".007 .003" euler="0 90 0" rgba="0 0 0 0"/>
          <camera name="front{index}" pos=".042 0 0" xyaxes="0 -1 0 0 0 1" fovy="{vision.FRONT_VFOV}" resolution="1280 720"/>
          <camera name="down{index}" pos="{' '.join(map(str,vision.MOUNT))}" xyaxes="0 -1 0 1 0 0"
                  fovy="{vision.vfov(vision.DEFAULT_HFOV)}" resolution="320 240"/>
          {visuals(index,paint,ARMS)}
        """)
        for rotor,(side,end) in enumerate(ARMS):
            if c:bodies.append(lab_config.guards(index,rotor,side,end))
            name = f"motor{index}_{rotor}"
            spin = .008 if rotor in (0,3) else -.008
            bodies.append(f"""
              <geom name="arm{index}_{rotor}" type="capsule" fromto="0 0 0 {side} {end} 0" size=".005" rgba="0 0 0 0"/>
              <geom name="hub{index}_{rotor}" type="cylinder" pos="{side} {end} -.003" size=".008 .017" rgba="0 0 0 0"/>
              <geom name="disk{index}_{rotor}" type="cylinder" pos="{side} {end} .016" size="{RADIUS} .0015" rgba="0 0 0 0"/>
              <site name="{name}" pos="{side} {end} 0" size=".001" rgba="0 0 0 0"/>
            """)
            motors.append(f'<motor site="{name}" gear="0 0 1 0 0 {spin}" ctrlrange="0 .42"/>')
        bodies.append("</body>")
    slabs = c.get("footprint") if c else None
    if slabs:
        ground = "".join(
            f'<geom name="slab_{i}" group="3" type="box" pos="{(a+u)/2} {(b+v)/2} -.05" '
            f'size="{(u-a)/2} {(v-b)/2} .05" {base}/>'
            for i,(a,b,u,v) in enumerate(slabs)
        )
    else:
        floor_extent = "4 4 .1"
        if c and c.get("room") == "Furnished apartment":
            w, d, _ = c["dimensions"]
            floor_extent = f"{w/2} {d/2} .1"
        ground = f'<geom group="3" type="plane" size="{floor_extent}" {base}/>'
    xml = f"""
    <mujoco model="Tello EDU formation lab">
      <option timestep="{1/c['physics_hz'] if c else .002}"/>
      <visual><global offwidth="1280" offheight="720"/><headlight ambient=".27 .27 .29" diffuse=".14 .14 .14" specular=".08 .08 .08"/></visual>
      <asset>
        {meshes}
        {tiles}
        <texture name="print" type="2d" file="pad.png"/>
        <material name="Slate" texture="{slab}" rgba=".85 .85 .85 1" specular=".03"/>
        <material name="Grid" texture="{grid}" texrepeat="{'3 3' if c else '1 1'}" rgba=".85 .85 .85 1" specular=".03"/>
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
        {ground}
        <!-- Extend the collision volume below the floor so the underside
             cannot trap landing feet against the plane during impact. -->
        <geom group="3" name="m12" type="box" size="{PAD_SIDE/2} {PAD_SIDE/2} .1" pos="0 0 -.099" rgba=".06 .06 .06 1"/>
        <geom group="3" name="pad_surface" type="mesh" mesh="artwork" pos="0 0 .002" material="Original" contype="0" conaffinity="0"/>
        {lab_config.geometry(c)}
        {''.join(bodies)}
      </worldbody>
      <actuator>{''.join(motors)}</actuator>
    </mujoco>"""
    if c and c.get("go2"):
        from go2 import assemble
        return assemble(xml, files, fragments, templates)
    return mj.MjModel.from_xml_string(xml, assets=files)


class Finished(Exception):
    pass


class SimFlight:
    def __init__(self, plan, args):
        self.colors = COLORS
        self.config=getattr(args,"config",None)
        self.hw=None
        self.starts = getattr(args, "starts", PARK_X_CM)
        self.fragments = ()
        self.templates = []
        self.model = scene(self.starts,self.config, templates=self.templates)
        self.asset_set = self.model
        if self.config:
            # Small body details share display group 5. Contact bodies stay in group 0.
            mask=(self.model.geom_group==2)&(self.model.geom_rbound<.009)
            self.model.geom_group[mask]=5
        self.stride=round(.01/self.model.opt.timestep)
        self.radio = Firmware()
        self.queue_fleet_takeoff = False
        self.leader = None
        self.notice = ""
        self.fall_until = None
        self.fleet(5)
        self.data = mj.MjData(self.model)
        self.dog = None
        if self.config and self.config.get("go2"):
            from go2 import Go2
            self.dog = Go2(self.model, self.data, self.config["go2"])
        self.tumble_time = np.zeros(5)
        self.damage = tello_collision.RotorDamage(self.model)
        mj.mj_forward(self.model,self.data)
        self.xyz = self.data.qpos[:35].reshape(5,7)[:,:3]
        self.rates = self.data.qvel[:30].reshape(5,6)
        self.target = np.zeros((5,3))
        self.mapped = np.zeros(5,bool)
        self.speed = np.full((5,1),.45)
        self.stick_xy = np.zeros((5,2))
        self.stick_limit = np.zeros(5)
        self.stick_until = np.zeros(5)
        self.viewer = None
        self.rounds = 0
        self.cycle_length = len(plan.origin_cycle) if plan else 0
        self.limit = args.cycles*self.cycle_length
        self.entry_rounds = getattr(args, "entry_rounds", 2)
        self.single = False
        self.single_index=0
        self.central = False
        self.flying = np.zeros(5,dtype=bool)
        self.yaw_goal = np.zeros(5)
        self.phase = "Ready"
        self.output = None
        self.commanded = False
        self.ticks = 0
        self.fractional_ticks = 0.
        self.power=np.zeros((5,4))
        self.closest = np.inf
        self.scenario_seed = args.seed
        self.rng = np.random.default_rng(args.seed)
        self.pairs = np.triu_indices(5,1)
        self.landing = False
        self.external_control = False
        self.pad_enabled = np.zeros(5, bool)
        self.pad_since = np.zeros(5)
        self.air = Airframe(self.rng, self.target, self.model.opt.timestep)
        self.air.airflow = getattr(args,"airflow","indoor")
        self.air.set_pack(getattr(args,"pack","fresh"))
        self.recorder = None
        defaults = self.config or {}
        self.net = Link(self,args.seed,getattr(args,"network",defaults.get("network","normal")))
        self.radio.transport = self.net
        self.mat = "Original"
        self.waiting_since = None
        self.optics = settings.CAMERA_DEFAULTS.copy()
        for key in ("camera_fps", "window", "overhead"):
            if key in defaults:
                self.optics[key] = defaults[key]
        self.optics.update(getattr(args,"optics",{}))
        self.sensor_rng = np.random.default_rng(args.seed+101)
        self.down_ids=[self.model.camera(f"down{i}").id for i in range(1,6)]
        mode = "perfect" if defaults.get("profile") == "Perfect" else "realistic"
        self.configure_position(getattr(args,"position",mode),getattr(args,"hfov",vision.DEFAULT_HFOV))
        self.floor_ids = {self.model.geom("m12").id, 0}
        for i in range(len(defaults.get("footprint", []))):
            self.floor_ids.add(self.model.geom(f"slab_{i}").id)
        if self.dog:
            self.floor_ids.update(self.dog.back)
        if self.config:
            from lab_physics import Hardware
            self.air.advanced=True
            self.hw=Hardware(self,self.config,args.seed)
            self.damage.enable_guards(self.model, structural=self.dog is not None)
            self.floor_ids.update(self.hw.surfaces)
            self.net.configure(self.config,args.seed)
            self.air.airflow=self.config["airflow"]
            self.camera.room.apply_view(self.model,self.mat,self.camera.maps[self.mat],self.print_png)

    def down_frame(self, i):
        from down_scene import render
        return render(self, i)

    def configure_position(self,mode,hfov,optics=None):
        if getattr(self,"position_mode",None)==mode and self.hfov==hfov and (optics is None or optics==self.optics):
            return
        if optics is not None:
            self.optics=optics.copy()
        if self.hw:
            self.hw.pending=[None]*5
            self.hw.jobs=[None]*5
            self.hw.filters.pending.fill(False)
            self.hw.filters.flow_ticks.fill(0)
            self.hw.filters.flow_delta.fill(0)
        previous_mode=getattr(self,"position_mode",None)
        self.position_mode=mode
        self.hfov=hfov
        self.model.cam_fovy[self.down_ids]=vision.vfov(hfov)
        self.print_png=pad_texture()
        texture,ref=vision.artwork(self.print_png)
        previous=getattr(self,"camera",None)
        self.camera=vision.Camera(texture,hfov,self.sensor_rng,self.optics)
        if previous is not None and self.optics["auto_exposure"]:
            self.camera.gain[:]=previous.gain
        self.fix_time = np.full(5,-np.inf)
        self.trackers=[vision.Tracker(ref,hfov) for _ in range(5)]
        if mode!=previous_mode:
            for i in range(5):
                self.initialize_pose(i)

    def initialize_pose(self,i):
        air=self.air
        if self.hw:
            self.hw.filters.reset(i)
            self.hw.pending[i] = self.hw.jobs[i] = None
            self.hw.trim[i] = 0.
            self.hw.touch[i] = 0.
        self.fix_time[i]=-np.inf
        self.mapped[i]=self.position_mode=="perfect"
        self.trackers[i].prev=None
        self.trackers[i].candidate=None
        self.trackers[i].heading_delta=None
        air.prev_rate[i]=0
        if self.mapped[i]:
            air.position[i]=self.xyz[i]
            air.velocity[i]=self.rates[i,:3]
            air.rotation[i]=self.data.xmat[i+1].reshape(3,3)
        else:
            # Start in a local, level frame with no launch coordinates or
            # compass reference. The first range/barometer sample supplies Z.
            air.position[i,:2]=0
            air.velocity[i,:2]=0
            air.rotation[i]=np.eye(3)
        self.yaw_goal[i]=air.yaw[i]
        self.target[i,:2]=air.position[i,:2]
        if not self.flying[i]:
            self.target[i,2]=air.position[i,2]

    def end_flight(self, i):
        """Disarm without carrying an in-flight camera update into the next launch."""
        self.stick_limit[i] = 0
        self.flying[i] = False
        self.tumble_time[i] = 0.
        self.radio.descending[i] = False
        self.fix_time[i] = -np.inf
        self.camera.times[i] = -1
        self.trackers[i].prev = None
        self.trackers[i].candidate = None
        if self.hw:
            h = self.hw
            h.pending[i] = h.jobs[i] = None
            h.filters.pending[i] = False
            h.filters.flow_ticks[i] = 0
            h.filters.flow_delta[i] = 0
            h.touch[i] = h.trim[i] = 0

    def anchor(self,i,xy,angle):
        c,s=np.cos(angle),np.sin(angle)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        air=self.air
        # Transform outstanding relative goals along with the estimator so
        # acquiring map coordinates cannot pull a hovering aircraft sideways.
        self.target[i,:2]=xy+R[:2,:2]@(self.target[i,:2]-air.position[i,:2])
        air.position[i,:2]=xy
        self.stick_xy[i] = R[:2,:2] @ self.stick_xy[i]
        air.velocity[i]=R@air.velocity[i]
        air.rotation[i]=R@air.rotation[i]
        self.yaw_goal[i]+=angle
        self.mapped[i]=True
        self.trackers[i].prev=None
        self.net.log(i,"M12 acquired",detail=round(float(np.rad2deg(air.yaw[i])),2))

    @property
    def launch_height(self):
        # Same Lab target in both estimator modes. The local hover logs
        # show ~84 cm ToF, with the sensor below the body reference.
        if self.hw:
            return .86
        return 1.0 if self.position_mode=="realistic" else .84

    @property
    def pad(self):
        return bool(self.pad_enabled.any())

    @pad.setter
    def pad(self, enabled):
        if enabled:
            self.pad_since[~self.pad_enabled] = self.data.time
        self.pad_enabled.fill(enabled)
        if not enabled:
            self.fix_time.fill(-np.inf)

    def locked(self,i):
        return bool(self.pad_enabled[i] and self.mapped[i] and self.flying[i] and (self.position_mode=="perfect"
                    or self.data.time-self.fix_time[i] <= max(.5, 2/self.optics["camera_fps"])))

    def navigation(self,rotation,gyro):
        air=self.air
        perfect=self.position_mode=="perfect"
        air.sense(rotation,self.data.qacc[:30].reshape(5,6)[:,:3])
        if self.hw:self.hw.transducers(gyro)
        if perfect:
            air.rotation[:] = rotation
            air.prev_rate[:] = gyro
        elif self.hw:self.hw.filters.predict(gyro,self.flying)
        else:
            air.predict(gyro,self.flying)
        if self.ticks%(5*self.stride)==0:
            height=air.sample_height(self.xyz[:,2],self.hw.ranges(rotation) if self.hw else ranges(self.model,self.data,self.xyz,rotation))
            if not perfect:
                if self.hw:self.hw.filters.height()
                else:air.correct_height(height)
        if perfect and not (self.viewer and self.viewer.vision_debug):
            return
        self.camera.record(self.data.time,self.data.cam_xpos[self.down_ids],self.data.cam_xmat[self.down_ids])
        if self.hw:
            for i in np.flatnonzero(self.flying):self.hw.vision(i,perfect)
            return
        # Integer phase accumulator keeps non-divisors of 100 Hz on schedule.
        if (self.ticks//5*self.optics["camera_fps"])%100 >= self.optics["camera_fps"]:
            return
        for i in np.flatnonzero(self.flying):
            image,dt=self.camera.capture(i,self.down_frame(i))
            if dt>.25:
                self.trackers[i].prev=None
            attitude=air.rotation[i]
            prior=air.position[i] if self.data.time-self.fix_time[i]<1 else None
            fix,flow=self.trackers[i].observe(image,air.position[i,2],attitude,self.pad_enabled[i],dt,
                                              air.velocity[i],prior,self.camera.maps["Original"],not self.mapped[i])
            if not perfect:
                if fix is not None:
                    if not self.mapped[i]:
                        self.anchor(i,fix,self.trackers[i].heading_delta)
                        flow=None
                    self.fix_time[i]=self.data.time
                air.correct_image(i,fix,flow)

    def switching(self):
        return self.viewer is not None and self.viewer.pending is not None

    def change_routine(self, plan, cycles):
        self.stick_limit.fill(0)
        self.single = False
        self.single_index=0
        self.landing = False
        self.leader = None
        self.fleet(5)
        self.notice = ""
        self.external_control = False
        self.start_keepalive()
        self.radio.held.fill(False)
        self.net.reset()
        self.commanded = False
        self.rounds = 0
        self.closest = np.inf
        self.cycle_length = len(plan.origin_cycle) if plan else 0
        self.limit = cycles*self.cycle_length
        holding = self.radio.link & ~self.radio.descending
        self.target[holding] = self.air.position[holding]
        self.speed.fill(.45)
        self.yaw_goal[:] = self.air.yaw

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
        self.stick_limit[i] = 0
        self.target[i, :2] = self.air.position[i, :2]
        self.target[i, 2] = -.08
        self.speed[i] = .45

    def safety(self):
        fw = self.radio
        for i, cause in fw.update(self.data.time, self.flying, self.air.charge, self.leader):
            self.begin_descent(i)
            self.net.log(i,"auto-land",detail=cause)
            self.notice = f"Drone {i+1} auto-land / {cause}"
            print(f"{self.data.time:.2f}s {self.notice}")
        if fw.descending.any():
            touched=set()
            for contact in self.data.contact:
                if self.floor_ids.intersection(contact.geom):
                    support,other = contact.geom
                    if support not in self.floor_ids:
                        support,other = other,support
                    i = int(self.model.geom_bodyid[other]) - 1
                    if 0 <= i < 5 and fw.descending[i]:
                        # A vertical face scraping a guard cannot support a landing.
                        normal_z = contact.frame[2] if contact.geom[0] in self.floor_ids else -contact.frame[2]
                        if contact.efc_address < 0 or normal_z < .7:
                            continue
                        if self.hw:
                            touched.add(i)
                            if self.hw.touch[i]<.05:continue
                        self.end_flight(i)
                        self.target[i] = self.air.position[i]
                        fw.ack[i] = "landed"
                        if fw.reason[i]:
                            print(f"{self.data.time:.2f}s drone {i+1} landed / {fw.reason[i]}")
            if self.hw:
                for j in range(5):
                    self.hw.touch[j] = self.hw.touch[j]+.01 if j in touched and fw.descending[j] else 0.
            if not self.flying.any() and not self.landing and not (self.viewer and getattr(self.viewer,"manual",False)):
                if not self.external_control and not self.net.busy and not getattr(self,"sdk_replies",None):
                    raise Finished

    def control(self):
        if self.damage.structural and self.damage.damaged.any():
            self.damage.recover_jams(self)
        self.safety()
        rotation = self.data.xmat[1:6].reshape(5,3,3)
        self.net.step()
        if getattr(self,"sdk_replies",None):
            pending=[]
            for req,reply in self.sdk_replies:
                if req.result:reply(req.result)
                else:pending.append((req,reply))
            self.sdk_replies=pending
        if self.recorder and self.ticks%(10*self.stride)==0:
            self.recorder.frame(self)
        gyro = self.air.navigate(self.rates)
        self.navigation(rotation,gyro)
        if self.flying.any():
            # Estimated tilt or fast roll/pitch, independent of part failures.
            # A new takeoff always gets its own attitude observation window.
            unstable = (self.air.rotation[:,2,2] < .42) | (np.abs(gyro[:,:2]) > 12.).any(axis=1)
            self.tumble_time[~unstable] = 0.
            self.tumble_time[unstable & self.flying] += self.stride*self.model.opt.timestep
            for i in np.flatnonzero(self.tumble_time + 1e-9 >= .10):
                self.end_flight(i)
                self.radio.reason[i] = "excessive tilt or rotation"
                self.net.log(i, "disarm", detail=self.radio.reason[i])
        if not self.flying.any():
            # Disarmed motors receive zero demand. Residual shaft load,
            # battery sag, startup noise and contact damage still evolve.
            if self.hw:
                self.hw.trim.fill(0)
            demand = None
        else:
            demand = self.motor_demand(gyro)
        shaft_load = (self.hw.rpm/self.hw.base_rpm)**2 if self.hw else None
        self.power = self.air.motors(demand, self.data.ctrl[:20], shaft_load)
        self.power[~self.flying] = 0
        self.damage.apply(self.power,self.data.time)
        self.data.xfrc_applied[1:6,:3] = self.air.forces(self.xyz,self.rates,rotation,self.data.ctrl[:20])
        if self.hw:
            self.data.xfrc_applied[1:6,3:] = self.air.wake_torque
            self.hw.effects(rotation)
        minimum = np.linalg.norm(self.xyz[self.pairs[0]]-self.xyz[self.pairs[1]],axis=1).min()
        self.closest = min(self.closest,minimum)

    def motor_demand(self, gyro):
        error_xyz=self.target-self.air.position
        request=error_xyz*1.65
        if self.hw:
            request[:,:2]=error_xyz[:,:2]*self.hw.position_gain
        request *= np.minimum(1,self.speed/np.maximum(.001,np.linalg.norm(request,axis=1,keepdims=True)))
        acceleration = np.clip(4*(request-self.air.velocity),[-1.,-1.,-1.6],[1.,1.,1.6])
        if self.hw:
            # Integrate velocity error for hover thrust trim, with anti-windup.
            h=self.hw
            acceleration[:,:2]=np.clip(h.velocity_gain*(request[:,:2]-self.air.velocity[:,:2]),-1.,1.)
            h.trim[~self.flying]=0
            h.trim[self.flying]=np.clip(h.trim[self.flying]+.035*(request-self.air.velocity)[self.flying,2],-1.5,1.5)
            acceleration[:,2]+=h.trim
        # Manual velocity loop, using only onboard estimates. Expired sticks
        # brake first, then capture a hover target where braking finished.
        for i in np.flatnonzero(self.stick_limit):
            if self.radio.descending[i] or not self.flying[i]:
                self.stick_limit[i] = 0
                continue
            self.target[i,:2] = self.air.position[i,:2]
            velocity = self.air.velocity[i,:2]
            active = self.data.time < self.stick_until[i]
            desired = self.stick_xy[i] if active else 0.
            gain = self.hw.velocity_gain[i,0] if self.hw else 4.
            command = gain*(desired-velocity)
            acceleration[i,:2] = command * min(1., self.stick_limit[i]/max(1e-6,np.linalg.norm(command)))
            if not active and np.linalg.norm(velocity) < .08:
                self.stick_limit[i] = 0
        acceleration[:,2] += 9.81
        local = np.einsum("nji,nj->ni",self.air.rotation,acceleration)
        yaw = self.air.yaw
        error = (yaw-self.yaw_goal+np.pi)%(2*np.pi)-np.pi
        torque = np.column_stack((-.004*local[:,1],.004*local[:,0],-.006*error))
        torque -= gyro*[.0034,.0036,.0018]
        torque[:,2] += .0018*self.net.yaw_rate
        mass = self.hw.mass if self.hw else MASS
        thrust = mass*acceleration[:,2]/np.maximum(.8,self.air.rotation[:,2,2])
        if self.hw:
            # Bleed off lift near a measured surface so the rotor cushion and
            # vertical trim cannot keep the feet bouncing during touchdown.
            beam = self.air.range_cm
            near = self.radio.descending & (beam >= 0) & (beam < 6)
            fade = np.clip((6 - beam[near]) / 5, 0., 1.)
            thrust[near] *= 1 - .29 * fade
            self.hw.trim[near] *= 1 - .5 * fade
        return np.column_stack((thrust,torque)) @ MIX.T

    def sleep(self, seconds):
        if seconds < 0 or not np.isfinite(seconds):
            raise ValueError("Invalid simulation duration")
        ticks = seconds/self.model.opt.timestep + self.fractional_ticks
        steps = int(np.floor(ticks + 1e-9))
        self.fractional_ticks = ticks - steps
        for tick in range(steps):
            if self.ticks%self.stride==0:
                self.control()
            if self.hw:self.hw.motor_step()
            else:self.data.ctrl[:20] += self.air.response*(self.power.ravel()-self.data.ctrl[:20])
            if self.dog: self.dog.step(self.data)
            mj.mj_step(self.model,self.data)
            previous = self.damage.contacts_now
            broken = self.damage.contacts(self.model,self.data)
            if self.damage.contacts_now:
                for a,b in sorted(self.damage.contacts_now - previous):
                    if b > 5:
                        body = self.model.body(b).name
                        detail = body if body.startswith("fragment") else "Go2 " + body
                        self.net.log(a-1, "aircraft contact", detail=detail)
                    else:
                        self.net.log(a-1, "aircraft contact", detail=b)
            if broken:
                from tello_fracture import fracture
                fracture(self, broken)
            if self.damage.damaged.any():
                self.power[self.damage.failed]=0
            if self.position_mode=="perfect":
                self.air.position[:]=self.xyz
                self.air.velocity[:]=self.rates[:,:3]
            self.ticks += 1
            if self.config and self.data.time>self.config.get("time_limit",float("inf")) and not self.landing:
                self.incomplete=True;raise Finished
            if self.fall_until is not None and self.data.time >= self.fall_until:
                self.fall_until = None
                if (not self.flying.any() and not self.landing
                        and self.phase != tello_collision.RACE
                        and not getattr(self.viewer, "manual", False)):
                    raise Finished
            if self.viewer and self.ticks%(2*self.stride)==0:
                self.viewer.sync()
                if self.viewer.stop and not self.landing:
                    raise Finished

    def takeoff(self, tello="All", sync=True):
        selected = np.arange(5) < self.count
        if self.single:
            selected = np.arange(5) == self.single_index
        if tello != "All":
            selected &= np.arange(5) == tello-1
        launching = selected & ~self.flying
        if np.any(launching & ((self.air.charge <= RESERVE) | ~self.radio.link)):
            raise ValueError("Takeoff refused / battery reserve or link offline")
        self.phase = "Takeoff" if launching.any() else "Transition"
        for i in np.flatnonzero(launching):
            self.net.submit(i,"takeoff")
        # Formation startup starts keepalives between queueing takeoff and
        # wait_sync. Bench, hover and staggered commands remain blocking.
        if sync and not (self.queue_fleet_takeoff and tello=="All"):
            self.wait_network()

    def land(self, tello="All", sync=True):
        self.phase = "Landing"
        self.landing = tello == "All"
        if self.landing:
            self.stop_keepalive()
        selected = np.ones(5, bool) if self.landing else np.arange(5) == tello-1
        for i in np.flatnonzero(selected):
            self.net.cancel(i)
            if self.flying[i] and not self.radio.descending[i]:
                self.net.submit(i,"land")
        if not sync:
            return
        deadline=self.data.time+30
        while (self.flying & selected).any() or self.net.busy:
            for i in np.flatnonzero(selected & self.flying & ~self.radio.descending):
                if not self.net.active[i] and not self.net.queues[i]:
                    self.net.submit(i,"land")
            self.sleep(.1)
            if self.data.time>deadline:
                raise RuntimeError("Landing incomplete")
        if self.landing:
            self.sleep(.3)

    def rotate_cw(self,angle,tello="All",sync=True):
        self.rotate(angle,-1,tello,sync)

    def rotate_ccw(self,angle,tello="All",sync=True):
        self.rotate(angle,1,tello,sync)

    def rotate(self,angle,direction,tello,sync):
        if not 1<=angle<=360:
            raise ValueError("Expected 1–360 degrees")
        for i in range(self.count):
            if tello=="All" or tello==i+1:
                self.net.submit(i,"rotate",direction*np.deg2rad(angle))
        if sync:
            self.wait_network()

    def get_yaw(self,tello="All",sync=False):
        if sync:
            self.wait_network()
        return {i+1:{"yaw":row["yaw"]} for i,row in enumerate(self.net.telemetry[:self.count])
                if row and tello in ("All",i+1)}

    def wait_network(self):
        # The client only sees responses and deadline expiry. Firmware checks
        # its own estimate of completion on the aircraft side.
        self.waiting_since = self.data.time
        try:
            while self.net.busy:
                self.sleep(.02)
        finally:
            self.waiting_since = None

    def hover_check(self):
        self.phase = "Hover check"
        self.sleep(2)
        from tello_link import state
        from hover_spectrum import compare
        telemetry = []
        positions, ranges, barometers = [], [], []
        for sample in range(60):
            self.sleep(.5)
            telemetry.append([state(self,i) for i in range(5)])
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

            compare(hover,telemetry)

    def cut_motors(self, i):
        self.net.cancel(i)
        self.net.log(i,"motor cut")
        self.end_flight(i)
        self.radio.reason[i] = "motor cut"
        self.data.ctrl[:20].reshape(5,4)[i] = 0
        self.power[i] = 0
        if self.hw:
            self.hw.rpm[i] = 0
            self.hw.armed[i] = -1
        self.fall_until = self.data.time+1
        self.notice = f"Drone {i+1} emergency motor cut"

    def emergency(self, tello):
        for i in np.flatnonzero(self.flying):
            if tello == "All" or tello == i+1:
                self.cut_motors(i)
        self.sleep(1)
        raise Finished

    def straight_from_pad(self, *, x, y, z, speed, pad, tello, sync=True):
        if pad!="m12" or tello not in range(1,self.count+1) or not 10<=speed<=100 or max(abs(x),abs(y),abs(z))>500:
            raise ValueError("Expected m12, active drone, coordinates within ±500 cm and speed 10–100 cm/s")
        if not self.central:
            phases = ("Scatter","Converge","Align")[-self.entry_rounds:]
            self.phase = phases[self.rounds] if self.rounds < len(phases) else f"Cruise {self.rounds-len(phases)+1}"
        self.net.submit(tello-1,"go",x,y,z,speed)
        self.commanded = True

    def settle(self):
        # A drifting estimate can miss a waypoint indefinitely. Keep stepping
        # physics and polling the viewer until arrival or a flight interruption.
        stable = 0
        self.waiting_since = self.data.time
        try:
            while stable < 3:
                self.sleep(.1)
                active = self.flying.copy()
                if self.single:
                    active[np.arange(5)!=self.single_index]=False
                if not active.any():
                    if self.fall_until is not None:
                        self.sleep(1)
                    return
                error = (self.target - self.air.position)[active]
                close = np.linalg.norm(error, axis=1).max() < .055
                slow = np.linalg.norm(self.air.velocity[active], axis=1).max() < .105
                stable = stable + 1 if close and slow else 0
        finally:
            self.waiting_since = None

    def wait_sync(self):
        self.wait_network()
        if not self.commanded:
            return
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
        self.sleep(3)
        # Snapshot delivered telemetry before the SDK's half-second pause.
        rows = self.net.telemetry[:self.count]
        leader=rows[self.leader-1]
        self.sleep(.5)
        if not leader or leader["mid"]!=12:
            self.notice="Level skipped / no leader pad fix"
            return
        for i,row in enumerate(rows):
            if row and row["mid"]==12 and i!=self.leader-1:
                self.sleep(.001)
                self.net.submit(i,"go",row["x"],row["y"],leader["z"],50)
        if sync:
            self.wait_network()

    def run_individual(self, behaviour, **kwargs):
        behaviour(**kwargs)

    def pad_detection_on(self, **kwargs):
        self.pad_command("mon", **kwargs)

    def pad_detection_off(self, **kwargs):
        self.pad_command("moff", **kwargs)

    def pad_command(self, name, tello="All", sync=True):
        if sync and tello == "All":
            self.wait_network()
        for i in range(self.count):
            if tello in ("All", i+1):
                self.net.submit(i, name)

    def set_pad_direction(self, direction, **kwargs):
        if direction != "downward":
            raise ValueError(direction)
        self.pad_command("mdirection 0", **kwargs)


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
    parser.add_argument("--randomize",action="store_true")
    parser.add_argument("--offset-cm",type=float,default=5.)
    parser.add_argument("--angle-deg",type=float,default=10.)
    parser.add_argument("--min-health",type=float,default=.75)
    parser.add_argument("--variation",type=float,default=.03)
    parser.add_argument("--trace",type=Path)
    parser.add_argument("--classic",action="store_true",help="Use the compact GLFW viewer")
    parser.add_argument("--lab",action="store_true",help="PySide6 flight lab")
    parser.add_argument("--enhanced",action="store_true",help="Hardware, environment and filter models")
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--airflow",choices=AIRFLOW,default="indoor")
    parser.add_argument("--pack",choices=PACKS,default="fresh")
    parser.add_argument("--network",choices=PROFILES,default="normal")
    parser.add_argument("--record",action="store_true",help="Log poses, command history and telemetry")
    parser.add_argument("--trials",type=int,default=1,help="Headless consecutive seeds")
    parser.add_argument("--replay",type=Path,help="Recording directory under sim-runs, or absolute path")
    parser.add_argument("--compare",type=Path,help="Reference hover or movement CSV")
    parser.add_argument("--compare-drone",type=int,choices=range(1,6),default=1)
    parser.add_argument("--go2", choices=["Stand","Forward","Reverse","Turn left","Turn right"],
                        nargs="?", const="Stand", help="Add the SDK2 Go2 in the selected gait")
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
    if args.randomize and (not args.headless or not 0<=args.offset_cm<=50 or not 0<=args.angle_deg<=180 or not .45<=args.min_health<=1 or not 0<=args.variation<=.2):parser.error("Use headless trials and valid randomization ranges")
    if not (args.headless or args.classic or args.replay or args.close_up or args.underside or args.paused):args.lab=True
    if args.go2 or args.lab or args.enhanced or args.profile or args.randomize or args.trace:
        path=args.profile or lab_config.CONFIG
        c=args.config=lab_config.load(path if path.exists() or args.profile else None,COLORS)
        if args.go2:c["go2"]=args.go2
        if args.trace:c["trace"]=str(args.trace)
        if c.get("trace") and not Path(c["trace"]).is_file():
            if args.trace:parser.error("Channel trace does not exist")
            c.pop("trace");print("Missing channel trace. Using the selected radio profile.")
        if not any(x.startswith("--position") for x in sys.argv):args.position="perfect" if c["profile"]=="Perfect" else "realistic"
        if not any(x.startswith("--network") for x in sys.argv):args.network=c["network"]
        if any(x.startswith("--airflow") for x in sys.argv):c["airflow"]=args.airflow
        args.optics.update(camera_fps=args.camera_fps or c["camera_fps"],overhead=c["overhead"],window=c["window"])
    flight.random.seed(args.seed)
    if args.cycles<0 or (args.headless and not args.cycles):
        parser.error("Headless runs require a positive cycle count")
    if args.manual and args.headless:
        parser.error("Manual controls require a window")
    first = "manual" if args.manual else "hover-check" if args.hover_check else args.formation
    if args.trials<1 or (args.trials>1 and (not args.headless or args.replay)):
        parser.error("Use --trials N with a headless flight and a positive count")
    if args.compare:
        if not args.compare.is_absolute():
            args.compare=RESEARCH/args.compare
        if not args.compare.is_file() or args.replay or not args.headless:
            parser.error("--compare needs a headless flight and a valid CSV path")
    if args.headless:
        if args.replay:
            research.replay(args.replay,SimFlight(None,args))
            return
        base=args.seed
        import lab_study
        base_config=getattr(args,"config",None)
        starts=args.starts
        batch=research.folder("batch") if args.trials>1 or args.randomize else None
        if args.randomize:args.record=True
        if batch:
            print("Batch",batch)
        for trial in range(args.trials):
            args.seed=base+trial
            flight.random.seed(args.seed)
            args.output_dir=None
            if args.randomize:lab_study.randomized(args,base_config,starts)
            if batch:
                args.output_dir=batch/f"seed-{args.seed}"
                args.output_dir.mkdir()
            run(flight,args,first or "diamond",None)
            if batch:
                with (batch/"summary.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(args.summary)+"\n")
                if base_config:lab_study.report(batch)
        return
    if args.lab:
        from lab_ui import desktop
        return desktop(flight,args,names,run)
    from tello_window import Window
    window = Window(names,first or "idle",args.cycles,args.control)
    window.launch_args=args
    window.record=args.record
    window.network=args.network
    window.optics=args.optics
    window.position_mode,window.hfov=args.position,args.hfov
    if args.manual:
        window.start_edit = True
    if args.underside:
        window.run("underside")
    elif args.close_up:
        window.run("focus")
    try:
        if args.replay:
            research.replay(args.replay,SimFlight(None,args),window)
            return
        while True:
            if window.pending=="replay":
                original=window.sim
                saved=(window.mat_index,window.vision_debug,window.safety_panel,window.status)
                try:
                    research.replay(window.latest,SimFlight(None,args),window)
                finally:
                    window.replaying=False
                    window.pending=None
                    window.mat_index,window.vision_debug,window.safety_panel,window.status=saved
                    window.attach(original)
                    window.active=False
            if window.pending:
                window.selected = window.pending
                window.pending = None
                args.network=window.network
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
    if name not in ("manual","idle","go2-dock"):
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
        if name != "idle":
            sim.change_routine(plan,args.cycles)
    else:
        sim = SimFlight(plan,args)
    sim.central = False
    sim.viewer = window
    if window:
        window.attach(sim)
        if name=="idle" and not sim.flying.any() and not sim.net.busy:
            window.status = "Select a routine, M or P"
            return
        if args.paused:
            args.paused = False
            window.paused = True
            window.sync()
    automatic = None
    lab = window if hasattr(window, "start_recording") else None
    if lab:
        lab.routine = (name, control, argv)
        if sim.recorder and name != "idle":
            sim.recorder.meta["routines"].append(name)
        elif lab.record and not sim.recorder and name != "idle":
            automatic = lab.start_recording(automatic=True)
    elif (window.record if window else args.record or args.trials>1 or args.compare):
        directory=getattr(args,"output_dir",None) or research.folder("flight")
        sim.recorder=research.Recorder(directory,sim,args,name,control,argv)
        if window:
            window.latest=directory
    try:
        sim.incomplete=False
        execute_routine(flight,sim,name,control,argv,args,window,plan_for)
    except BaseException:
        sim.incomplete=True
        raise
    finally:
        if lab:
            # A manual clip can outlive this routine, even if F9 replaced
            # its automatic recording while the script was running.
            if automatic is not None and sim.recorder is automatic:
                lab.finish_recording()
        elif sim.recorder:
            recorder=sim.recorder
            sim.recorder=None
            recorder.close(sim)
            args.summary=recorder.meta
            if args.compare:
                args.summary["comparison"]=research.compare(recorder.path,args.compare,args.compare_drone)


def execute_routine(flight,sim,name,control,argv,args,window,plan_for):
    flight.TELLO = sim
    flight.time = sim
    try:
        if name=="idle":
            sim.phase = "Holding position"
            while True:
                sim.sleep(.02)
                if not sim.flying.any() and not sim.net.busy and not getattr(sim,"sdk_replies",None):
                    break
        elif name=="manual":
            window.pilot.begin(window.start_edit)
            window.start_edit = False
            window.pilot.fly()
        elif name=="go2-dock":
            from go2_motion import dock
            dock(sim)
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
        sim.incomplete=True
        print("Launch failed",error)
        if sim.flying.any() and not sim.landing and not sim.switching():
            sim.land()
        window.status=f"Launch failed  {error}"[:85]
        return
    except (Finished,KeyboardInterrupt):
        if sim.flying.any() and not sim.landing and not sim.switching():
            sim.land()
    if sim.switching():
        sim.incomplete=True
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
            window.status = sim.damage.notice(sim)
    elif 100*sim.closest < flight.MIN_SLOT_SEPARATION_CM:
        print(f"WARNING: simulated separation fell below {flight.MIN_SLOT_SEPARATION_CM} cm during flight")
        if window:
            window.status = "Landed - spacing warning"


if __name__ == "__main__":
    main()

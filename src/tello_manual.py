"""Mouse editing and body-relative pilot controls for the local MuJoCo world."""

import math

from tello_dynamics import RESERVE

import glfw
import mujoco as mj
import numpy as np


class Pilot:
    def __init__(self, window):
        self.window = window
        self.index = 0
        self.edit = False
        self.drag = None
        self.notice = ""

    def begin(self, edit):
        self.sim = self.window.sim
        self.sim.pad = True
        self.sim.speed[~self.sim.radio.descending] = .8
        self.sim.yaw_goal[:] = self.sim.air.yaw
        self.mode(edit)

    def mode(self, edit):
        self.edit = edit
        self.drag = None
        self.notice = ""
        self.window.paused = edit
        self.window.drag = None
        if edit:
            self.window.reset_camera()
            self.window.overview = False
            self.window.camera.azimuth = 90
            self.window.camera.elevation = -89.99
        self.sim.phase = "Placement" if edit else "Pilot"

    def select(self, index):
        self.index = index % 5
        self.drag = None
        self.notice = ""
        if self.window.focus is not None:
            self.window.focus = self.index

    def point(self, east, north, altitude):
        window = self.window
        width,height = glfw.get_window_size(window.window)
        pixels,lines = glfw.get_framebuffer_size(window.window)
        camera = mj.mjv_averageCamera(*window.scene.camera)
        scale = (camera.frustum_top-camera.frustum_bottom)/max(1,lines)
        right = np.cross(camera.forward,camera.up)
        horizontal = east*pixels/max(1,width)-(pixels+window.sidebar)/2
        vertical = (.5-north/max(1,height))*lines
        ray = camera.forward*camera.frustum_near+scale*(horizontal*right+vertical*camera.up)
        if abs(ray[2]) < 1e-6:
            return None
        return (camera.pos+ray*((altitude-camera.pos[2])/ray[2]))[:2]

    def press(self, button, east, north):
        for index, xyz in enumerate(self.sim.xyz):
            point = self.point(east,north,xyz[2])
            if point is not None and np.linalg.norm(point-xyz[:2])<.12:
                self.select(index)
                break
        if button == glfw.MOUSE_BUTTON_RIGHT:
            self.drag = (east,self.physical_heading(self.index))
        elif button == glfw.MOUSE_BUTTON_LEFT:
            self.drag = "move"
            self.motion(east,north)

    def motion(self, east, north):
        if self.drag == "move":
            point = self.point(east,north,self.sim.xyz[self.index,2])
            if point is not None:
                self.place(point,self.physical_heading(self.index))
        elif self.drag:
            start,heading = self.drag
            self.place(self.sim.xyz[self.index,:2],heading+(start-east)*.012)

    def physical_heading(self,index):
        # Editor-only orientation for moving the physical model.
        return math.atan2(self.sim.data.xmat[index+1,3],self.sim.data.xmat[index+1,0])

    def place(self, point, yaw):
        sim = self.sim
        index = self.index
        if sim.radio.descending[index]:
            self.notice="Auto-landing"
            return
        point = np.clip(point,-1.35,1.35)
        if np.any(np.linalg.norm(np.delete(sim.xyz[:,:2],index,axis=0)-point,axis=1)<.4):
            self.notice = "Keep 40 cm apart"
            return
        self.notice = ""
        pose = sim.data.qpos[:35].reshape(5,7)[index]
        pose[:2] = point
        pose[2] = max(.2,pose[2]) if sim.flying[index] else .022
        pose[3:] = [math.cos(yaw/2),0,0,math.sin(yaw/2)]
        sim.stick_limit[index] = 0
        sim.rates[index] = 0
        sim.data.qacc_warmstart[:30].reshape(5,6)[index] = 0
        mj.mj_forward(sim.model,sim.data)
        sim.initialize_pose(index)

    def toggle_flight(self):
        sim = self.sim
        index = self.index
        if sim.radio.descending[index] or not sim.radio.link[index]:
            self.notice="Auto-landing or link offline"
            return
        if not sim.flying[index] and sim.air.charge[index] <= RESERVE:
            self.notice="Battery reserve / reset with R"
            return
        self.notice=""
        if sim.damage.damaged[index]:
            self.notice = sim.damage.notice(sim, index)
            return
        if self.edit:
            self.mode(False)
        self.window.paused = False
        active = sim.net.active[index]
        if active and active.name == "takeoff" and sim.flying[index]:
            # Stick movement can prevent the takeoff target from settling.
            # A pilot must still be able to request landing immediately.
            sim.net.cancel(index)
        elif active or sim.net.queues[index]:
            return
        sim.net.submit(index,"land" if sim.flying[index] else "takeoff")

    def update(self, pressed):
        sim = self.sim
        index = self.index
        if not sim.flying[index] or sim.radio.descending[index]:
            return
        turn = (pressed(glfw.KEY_Q) or pressed(glfw.KEY_LEFT)) - (
            pressed(glfw.KEY_E) or pressed(glfw.KEY_RIGHT)
        )
        forward = pressed(glfw.KEY_W)-pressed(glfw.KEY_S)
        left = pressed(glfw.KEY_A)-pressed(glfw.KEY_D)
        climb = pressed(glfw.KEY_UP)-pressed(glfw.KEY_DOWN)
        sim.net.send(index,"sticks",(forward,left,climb,turn))

    def apply(self,index,forward,left,climb,turn,speed=1.5):
        sim=self.sim
        sim.yaw_goal[index] += turn*.027
        heading=sim.air.yaw[index]
        cosine,sine = math.cos(heading),math.sin(heading)
        direction = np.array([cosine*forward-sine*left,sine*forward+cosine*left])
        target = sim.target[index]
        if forward or left:
            sim.stick_xy[index] = direction * speed / max(1, np.linalg.norm(direction))
            sim.stick_limit[index] = min(5.7, .8 + 1.1*speed)
            sim.stick_until[index] = sim.data.time + .15
        else:
            sim.stick_until[index] = 0.
        if climb:
            target[2] = np.clip(target[2]+.02*climb,.12,10.)

    def fly(self):
        def pressed(key):
            return int(glfw.get_key(self.window.window,key)==glfw.PRESS)
        while True:
            self.sim.sleep(.02)
            self.update(pressed)

    def mark(self, scene):
        if scene.ngeom >= scene.maxgeom:
            return
        arrow = scene.geoms[scene.ngeom]
        start = self.sim.xyz[self.index]+[0,0,.06]
        direction = self.sim.data.xmat[self.index+1].reshape(3,3)[:,0]
        mj.mjv_initGeom(arrow,mj.mjtGeom.mjGEOM_ARROW,np.zeros(3),start,
                        np.eye(3).ravel(),np.array([.17,1,.77,1],dtype=np.float32))
        mj.mjv_connector(arrow,mj.mjtGeom.mjGEOM_ARROW,.009,start,start+.19*direction)
        scene.ngeom += 1

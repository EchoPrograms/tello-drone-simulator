"""Native MuJoCo viewport and flight selector."""

import json
import subprocess
import sys
import time

import glfw
import mujoco as mj
import tello_debug

import tello_settings as settings
from tello_body import Blades
from tello_manual import Pilot


class Window:
    mats = ("Original", "Slate", "Grid")

    def __init__(self, names, first, cycles, control=None):
        if not glfw.init():
            raise RuntimeError("Cannot open display. Use --headless for offline runs.")
        self.window = glfw.create_window(1230,820,"Tello EDU formation lab | MuJoCo",None,None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("GLFW window creation failed")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.pilot = Pilot(self)
        self.network="normal"
        self.record=False
        self.latest=None
        self.replaying=False
        self.start_edit = False
        self.builtins = names
        self.settings_process = None
        self.open_editor = False
        self.load_layout()
        self.control = control or self.control
        self.running_mode = self.control
        self.running_item = None
        self.selected = first
        self.pending = first
        self.reset_requested = True
        self.cycles = cycles
        self.active = self.paused = self.stop = False
        self.speed = 1
        self.buttons = []
        self.drag = None
        self.context = None
        self.mat_index = 0
        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.reset_camera()
        self.status = "Ready"
        glfw.set_window_size_limits(self.window,700,640,glfw.DONT_CARE,glfw.DONT_CARE)
        glfw.set_mouse_button_callback(self.window,self.click)
        glfw.set_scroll_callback(self.window,self.zoom)
        glfw.set_cursor_pos_callback(self.window,self.motion)
        glfw.set_key_callback(self.window,self.key)
        glfw.set_framebuffer_size_callback(self.window,self.resize)

    def load_layout(self):
        layout = settings.load(self.builtins)
        self.control = layout["control"]
        self.position_mode=layout["position"]
        self.optics={k:layout[k] for k in settings.CAMERA_DEFAULTS}
        self.hfov=layout["hfov"]
        self.ghosts=layout["ghosts"]
        self.vision_debug=layout["vision_debug"]
        self.safety_panel = False
        self.debug_index=0
        self.view=layout["view"]
        self.scripts = layout["scripts"]
        self.page = 0
        self.pages = max(1,(len(self.scripts)+8)//9)

    @property
    def names(self):
        return [f"script-{i}" for i in range(self.page*9,min(len(self.scripts),self.page*9+9))]

    def settings(self):
        nav=dict(**self.optics,position=self.position_mode,hfov=self.hfov,ghosts=self.ghosts,vision_debug=self.vision_debug,view=self.view)
        args = [sys.executable, "-EsB", "-X", "utf8", settings.__file__, self.control, json.dumps(nav), *self.builtins]
        with subprocess.Popen(args) as editor:
            self.settings_process = editor
            try:
                while editor.poll() is None:
                    glfw.wait_events_timeout(.05)
                    if glfw.window_should_close(self.window):
                        editor.terminate()
                        return
                if editor.returncode == 0:
                    self.load_layout()
                    self.sim.configure_position(self.position_mode,self.hfov,self.optics)
                    self.apply_mat()
                    if not self.active:
                        self.running_item = None
                        self.selected = "idle"
                        self.status = "Layout saved"
                elif editor.returncode != 2:
                    self.status = "Settings failed to open"
            finally:
                self.settings_process = None
                self.deadline = time.monotonic()

    def reset_camera(self):
        self.focus = None
        self.options.geomgroup[3] = 1
        width,height = glfw.get_framebuffer_size(self.window)
        aspect = (width-min(288,width//2))/max(1,height)
        self.camera.distance = max(5.05, .55+5.35/max(.3,aspect))
        self.camera.elevation = -35
        self.camera.azimuth = 119
        self.camera.lookat[:] = [0,0,.04]
        self.overview = True

    def resize(self, window, width, height):
        if self.overview and width and height:
            self.reset_camera()

    def attach(self, sim):
        if self.context is None or self.sim is not sim:
            if self.context:
                self.context.free()
            self.context = mj.MjrContext(sim.model,mj.mjtFontScale.mjFONTSCALE_150)
            self.scene = mj.MjvScene(sim.model,maxgeom=1000)
            self.sim = sim
            self.apply_mat()
            self.blades = Blades(sim.model)
            self.blade_model = sim.model
        self.reset_requested = False
        self.active = True
        self.stop = self.paused = False
        self.deadline = time.monotonic()

    def apply_mat(self):
        self.sim.mat=self.mats[self.mat_index]
        model = self.sim.model
        model.geom("pad_surface").matid[0] = model.material(self.sim.mat).id
        camera=self.sim.camera
        assets = self.sim.asset_set
        # Grid and Slate have their own materials. Preserve the lit print for
        # both observer and sensor contexts when changing mats mid-flight.
        texture=camera.room.apply_view(assets,"Original",camera.maps["Original"],self.sim.print_png)
        mj.mjr_uploadTexture(assets,self.context,texture)

    def zoom(self, window, horizontal, vertical):
        self.overview = False
        self.camera.distance = max(.25,min(12,self.camera.distance*.9**vertical))

    def motion(self, window, east, north):
        if self.manual and self.pilot.edit and self.pilot.drag:
            self.pilot.motion(east,north)
            return
        if self.drag:
            self.overview = False
            previous = self.drag
            self.drag = east,north
            height = max(1,glfw.get_window_size(window)[1])
            action = mj.mjtMouse.mjMOUSE_ROTATE_V if self.rotate else mj.mjtMouse.mjMOUSE_MOVE_V
            mj.mjv_moveCamera(self.sim.model,action,(east-previous[0])/height,
                              (north-previous[1])/height,self.camera)

    def click(self, window, button, action, mods):
        if action != glfw.PRESS:
            self.pilot.drag = None
            self.drag = None
            return
        east,north = glfw.get_cursor_pos(window)
        width,height = glfw.get_window_size(window)
        pixel_width,pixel_height = glfw.get_framebuffer_size(window)
        for top,bottom,command in self.buttons:
            if east*pixel_width/width < self.sidebar and top<=north*pixel_height/height<bottom:
                self.run(command)
                return
        if east*pixel_width/width < self.sidebar:
            return
        if self.manual and self.pilot.edit:
            self.pilot.press(button,east,north)
            return
        self.drag = east,north
        self.rotate = button == glfw.MOUSE_BUTTON_LEFT

    @property
    def manual(self):
        return self.active and self.selected=="manual" and not self.sim.landing

    def key(self, window, key, scan, action, mods):
        if action != glfw.PRESS:
            return
        if self.replaying and key not in (glfw.KEY_SPACE,glfw.KEY_L,glfw.KEY_S,glfw.KEY_G,glfw.KEY_F,glfw.KEY_HOME):
            return
        if key==glfw.KEY_F8:
            from tello_link import PROFILES
            profiles=list(PROFILES)
            self.network=profiles[(profiles.index(self.network)+1)%len(profiles)]
            self.sim.net.profile=self.network
            self.sim.net.log(-1,"profile",detail=self.network)
            self.safety_panel=True
            return
        if key==glfw.KEY_F9:
            self.record=not self.record
            self.safety_panel=True
            return
        if key==glfw.KEY_F10:
            if self.latest and not self.active:
                self.pending="replay"
            else:
                self.status="Record and land first"
            return
        if key == glfw.KEY_F4:
            self.safety_panel = not self.safety_panel
            return
        if self.safety_panel and key in (glfw.KEY_F5,glfw.KEY_F6,glfw.KEY_F7,glfw.KEY_C):
            sim = self.sim
            index = self.debug_index
            if key == glfw.KEY_C:
                self.debug_index = (index+1)%5
            elif key == glfw.KEY_F5:
                sim.radio.link[index] = not sim.radio.link[index]
            elif key == glfw.KEY_F6:
                sim.radio.monitor = not sim.radio.monitor
            elif sim.flying[index]:
                sim.cut_motors(index)
            return
        if key in (glfw.KEY_M,glfw.KEY_P):
            self.run("manual" if key==glfw.KEY_M else "place")
        elif self.manual and key in (glfw.KEY_TAB,glfw.KEY_T,glfw.KEY_S):
            if key==glfw.KEY_TAB:
                self.run("next")
            elif key==glfw.KEY_T:
                self.run("takeoff")
        elif glfw.KEY_1 <= key < glfw.KEY_1+len(self.names):
            self.run(self.names[key-glfw.KEY_1])
        else:
            self.run({glfw.KEY_SPACE:"pause",glfw.KEY_L:"land",glfw.KEY_R:"restart",
                      glfw.KEY_K:"collision-demo",glfw.KEY_X:"view",glfw.KEY_F3:"position",glfw.KEY_V:"vision",glfw.KEY_G:"ghosts",glfw.KEY_C:"cam_next",
                      glfw.KEY_F2:"settings",glfw.KEY_PAGE_DOWN:"page",glfw.KEY_B:"mat",glfw.KEY_U:"underside",glfw.KEY_F:"focus",glfw.KEY_HOME:"camera",glfw.KEY_S:"speed"}.get(key))

    def run(self, command):
        if self.replaying and command not in ("pause","land","speed","ghosts","focus","camera"):
            return
        if self.settings_process:
            return
        if command=="safety":
            self.safety_panel = not self.safety_panel
            return
        if command=="position":
            self.position_mode="perfect" if self.position_mode=="realistic" else "realistic"
            self.sim.configure_position(self.position_mode,self.hfov)
            return
        if command=="ghosts":
            self.ghosts=not self.ghosts
            return
        if command=="vision":
            self.vision_debug=not self.vision_debug
            if self.manual:
                self.debug_index=self.pilot.index
            return
        if command=="view":
            views=tello_debug.VIEWS
            self.view=views[(views.index(self.view)+1)%len(views)]
            self.vision_debug=True
            return
        if command=="cam_next":
            self.debug_index=(self.debug_index+1)%5
            self.vision_debug=True
            return
        if command=="settings":
            self.open_editor = True
            return
        if command=="page":
            self.page=(self.page+1)%self.pages
            return
        if command=="manual" and self.manual and not self.pilot.edit:
            self.pending = "idle"
            self.stop = True
            self.paused = False
        elif command in ("manual","place"):
            if self.manual:
                self.pilot.mode(command=="place" and not self.pilot.edit)
            else:
                self.start_edit = command=="place"
                self.pending = "manual"
                self.stop = self.active
                self.paused = self.reset_requested = False
        elif self.manual and command=="next":
            self.pilot.select(self.pilot.index+1)
        elif self.manual and command=="takeoff":
            self.pilot.toggle_flight()
        elif command in self.names or command in ("restart","collision-demo"):
            self.reset_requested = command=="restart"
            self.start_edit = False
            self.pending = "idle" if self.reset_requested else command
            self.stop = self.active
            self.paused = False
        elif command=="land":
            self.pending = None
            self.stop = self.active
            self.paused = False
        elif command=="pause" and self.active:
            if self.manual and self.pilot.edit:
                self.pilot.mode(False)
            else:
                self.paused = not self.paused
        elif command=="mat":
            self.mat_index = (self.mat_index+1)%len(self.mats)
            self.apply_mat()
        elif command=="speed":
            self.speed = {1:2,2:4,4:1}[self.speed]
        elif command=="cycle":
            self.cycles = 1 if not self.cycles else 0
            if not self.sim.central:
                self.sim.limit = self.cycles*self.sim.cycle_length
        elif command=="focus":
            self.overview = False
            self.focus = self.pilot.index if self.manual else (0 if self.focus is None else (self.focus+1)%5)
            width,height = glfw.get_framebuffer_size(self.window)
            aspect = (width-min(288,width//2))/max(1,height)
            self.camera.distance = max(.32,.31/max(.3,aspect))
            self.camera.azimuth = 136
            self.camera.elevation = 34 if not self.options.geomgroup[3] else -34
        elif command=="underside":
            if self.focus is None:
                self.run("focus")
            below = bool(self.options.geomgroup[3])
            self.options.geomgroup[3] = int(not below)
            self.camera.azimuth = 148
            self.camera.elevation = 34 if below else -34
        elif command=="camera":
            self.reset_camera()

    def draw(self):
        glfw.poll_events()
        if self.open_editor and not self.pending:
            self.open_editor=False
            self.settings()
        if glfw.window_should_close(self.window):
            raise SystemExit
        width,height = glfw.get_framebuffer_size(self.window)
        if width<2 or height<2:
            time.sleep(.02)
            return
        self.sidebar = min(288,width//2)
        sim = self.sim
        if self.focus is not None:
            self.camera.lookat[:] = sim.xyz[self.focus]
        if self.blade_model is not sim.model:
            self.blades = Blades(sim.model)
            self.blade_model = sim.model
        self.blades.update(sim.data)
        mj.mjv_updateScene(sim.model,sim.data,self.options,None,self.camera,mj.mjtCatBit.mjCAT_ALL,self.scene)
        if self.ghosts:
            tello_debug.ghosts(self.scene,sim)
        if self.manual:
            self.pilot.mark(self.scene)
        mj.mjr_render(mj.MjrRect(self.sidebar,0,width-self.sidebar,height),self.scene,self.context)
        mj.mjr_rectangle(mj.MjrRect(0,0,self.sidebar,height),.043,.075,.11,1)
        self.buttons.clear()
        row = min(44,(height-8)//28)
        def line(slot, text, command=None, selected=False):
            top = slot*row+6
            area = mj.MjrRect(10,height-top-row+3,self.sidebar-20,row-3)
            if command:
                self.buttons.append((top,top+row-3,command))
                color = (.04,.40,.35) if selected else (.12,.19,.26)
                if command=="land":
                    color = (.52,.21,.15)
                mj.mjr_rectangle(area,*color,1)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_LEFT,area,text,"",self.context)
        if self.pages>1:
            line(0,f"Scripts {self.page+1}/{self.pages}   Next >","page")
        else:
            line(0,"TELLO EDU   /   OFFLINE")
        for number,name in enumerate(self.names,1):
            item = self.scripts[self.page*9+number-1]
            label = item["label"]
            if len(label)>18:
                label=label[:16]+".."
            line(number,f"{number}   {label}",name,self.selected==name and self.running_item==item)
        line(24,f"Pos   {self.position_mode.title()}  [F3]","position")
        line(25,"Ghosts   [G]","ghosts",self.ghosts)
        line(26,"Crash test   [K]","collision-demo",self.selected=="collision-demo")
        line(27,"Settings   [F2]","settings")
        if not self.manual:
            line(22,"Vision   [V]","vision",self.vision_debug)
            line(23,f"Camera {self.debug_index+1}   Next [C]","cam_next")
        line(10,"Resume   [Space]" if self.paused else "Pause   [Space]","pause",self.paused)
        line(11,"Land & stop   [L]","land")
        line(12,"Reset to X   [R]","restart")
        line(13,f"Speed   {self.speed}x"+("" if self.manual else "   [S]"),"speed")
        line(14,"Cruise   "+(str(self.cycles)+" cycle(s)" if self.cycles else "continuous"),"cycle")
        line(15,"Reset camera   [Home]","camera")
        line(16,f"{sim.data.time:.0f}s   {sim.air.charge.min():.0%}   Safety [F4]","safety",self.safety_panel)
        line(17,"Min gap   %.1f cm" % (100*sim.closest) if not sim.single else f"Aircraft   {sim.single_index+1:02d}")
        focus = "Close-up" if self.focus is None else f"{self.focus+1}  {sim.colors[self.focus]}"
        line(18,focus+"   [F]", "focus",self.focus is not None)
        line(19,"Manual flight   [M]","manual",self.manual and not self.pilot.edit)
        line(20,"Place / rotate   [P]","place",self.manual and self.pilot.edit)
        line(21,f"Mat   {self.mats[self.mat_index]}  [B]","mat")
        if self.manual:
            index = self.pilot.index
            line(22,f"{index+1} {sim.colors[index]}   Next [Tab]","next")
            line(23,("Land selected" if sim.flying[index] else "Take off")+"   [T]","takeoff")
            prompt = ("Left drag: move    Right drag: rotate" if self.pilot.edit
                      else "WASD: fly    Left/Right or Q/E: yaw    Up/Down: altitude")
            if width-self.sidebar<500:
                prompt = prompt.replace("    ","\n")
            detail = self.pilot.notice or f"{sim.colors[index]}    {sim.xyz[index,2]:.2f} m"
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                           mj.MjrRect(self.sidebar+8,8,width-self.sidebar-8,height-16),
                           detail+"\n"+prompt,"",self.context)
        status = sim.phase if self.active else self.status
        if self.active and sim.waiting_since is not None:
            elapsed=sim.data.time-sim.waiting_since
            if elapsed>=5:
                status+=f"   /   Waiting for target {elapsed:.0f}s"
        if sim.recorder:
            status+="   /   REC"
        if self.active and sim.notice:
            status += "   /   " + sim.notice
        if sim.damage.damaged.any():
            ids=", ".join(str(i+1) for i,damaged in enumerate(sim.damage.damaged) if damaged)
            status = f"Drone {ids} / " + sim.damage.notice(sim)
        if self.pending:
            status = "Starting..."
        label = self.running_item["label"] if self.running_item else self.selected
        mode = self.running_mode if self.active else self.control
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPLEFT,
                       mj.MjrRect(self.sidebar+10,0,width-self.sidebar-10,height-10),
                       mode.capitalize()+"  /  "+label+"  /  "+status,"",self.context)
        if self.vision_debug:
            tello_debug.camera(sim,self.debug_index,width,height,self.context,self.view)
        if self.safety_panel:
            area=mj.MjrRect(self.sidebar+10,85 if self.manual else 10,width-self.sidebar-20,174)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                           area,sim.radio.report(sim,self.debug_index)+
                           f"\nF8 {self.network}    F9 record next {'on' if self.record else 'off'}    F10 replay    Drops {sim.net.dropped}   Timeouts {sim.net.timeouts}","",self.context)
        glfw.swap_buffers(self.window)

    def sync(self):
        self.deadline = max(self.deadline+.02/self.speed,time.monotonic()-.05)
        self.draw()
        while self.paused:
            time.sleep(.02)
            self.draw()
            self.deadline = time.monotonic()
        time.sleep(max(0,self.deadline-time.monotonic()))

    def close(self):
        if self.context:
            self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()

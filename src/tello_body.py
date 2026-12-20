"""Visual geometry for the Tello lab. Mesh coordinates are millimetres."""

import json
import math

import mujoco as mj
import numpy as np


PAINT = {
    "RED": ".88 .026 .036",
    "GREEN": ".018 .67 .16",
    "BLACK": ".064 .071 .085",
    "YELLOW": "1 .75 .012",
    "BLUE": ".025 .21 .93",
}


def catalog(root):
    entries = json.loads((root / "data/drone_catalog.json").read_text())
    return [entry["color"].upper() for entry in entries.values()]


def sweep(sections):
    """Join rectangular sections without filling the space under the curve."""
    vertices, faces = [], []
    for step, section in enumerate(sections):
        for x,y,z in section:
            vertices.append(f"v {x} {y} {z}")
        if step:
            for corner in range(4):
                first = 4*(step-1)+corner+1
                second = 4*(step-1)+(corner+1)%4+1
                faces.append(f"f {first} {first+4} {second+4} {second}")
    last = len(vertices)
    faces.extend(["f 1 2 3 4",f"f {last} {last-1} {last-2} {last-3}"])
    return ("\n".join(vertices+faces)+"\n").encode()


def rail(radius, span, thickness, height):
    return sweep([((radius+s*thickness/2)*math.cos(a),
                   (radius+s*thickness/2)*math.sin(a), t*height/2)
                  for s,t in [(1,-1),(1,1),(-1,1),(-1,-1)]]
                 for a in np.linspace(-span,span,49))


def guard_support():
    # Shallow root, then a steeper rise outside the 38 mm blade sweep.
    sections = []
    for u in np.linspace(0,1,33):
        x = 4 + 38.2*u
        z = -2 + 18*u**4
        slope = 72*u**3/38.2
        dz = 1.3/math.hypot(1,slope)
        sections.append([(x-t*slope*dz, s*1.05, z+t*dz)
                         for s,t in [(-1,-1),(-1,1),(1,1),(1,-1)]])
    return sweep(sections)


def mesh(name, vertices):
    coords = " ".join(str(value) for vertex in vertices for value in vertex)
    return f'<mesh name="{name}" scale=".001 .001 .001" vertex="{coords}"/>'


def assets():
    canopy = []
    for east, width, roof in [(-33,13,12),(-30,15,15),(-23,16,16),
                              (18,16,16),(28,15,14),(32,12,12),(34,8,9)]:
        for sign in (-1,1):
            canopy.extend([(east,sign*width,3),(east,sign*width,roof-4),
                           (east,sign*(width-2),roof-1),(east,sign*(width-5),roof)])
    blade = []
    for reach, center, half, pitch in [(1,0,1,0),(6,0,2,.4),(13,.2,3.1,.8),
                                       (20,.5,3,.55),(35,1.6,1.9,.25),(38,1.8,1.4,.15)]:
        for sign in (-1,1):
            blade.extend([(reach,center+sign*half,sign*pitch-.23),
                          (reach,center+sign*half,sign*pitch+.23)])
    belly = []
    for east,width,floor in [(-32,11,-8),(-28,14,-12),(-23,15,-13),
                             (21,15,-13),(29,14,-11),(33,11,-7)]:
        for sign in (-1,1):
            belly.extend([(east,sign*width,4),(east,sign*width,-5),
                          (east,sign*(width-2),floor+1),(east,sign*(width-4),floor)])
    foot = [(radius*math.cos(angle),radius*math.sin(angle),level)
            for radius,level in [(3.4,-19),(4,-18),(5,-9),(5,-6)]
            for angle in np.linspace(0,math.tau,24,endpoint=False)]
    xml = mesh("belly",belly) + mesh("foot",foot) + mesh("canopy",canopy) + mesh("blade",blade)
    xml += """
    <mesh name="guard" file="guard.obj" scale=".001 .001 .001"/>
    <mesh name="support" file="support.obj" scale=".001 .001 .001"/>
    <mesh name="brace" file="brace.obj" scale=".001 .001 .001"/>
    <material name="housing" rgba=".145 .15 .16 1" specular=".32" shininess=".45"/>
    <material name="recess" rgba=".009 .011 .014 1" specular=".04"/>
    <material name="brass" rgba=".69 .53 .32 1" specular=".7" shininess=".6"/>
    <material name="frame" rgba=".046 .052 .062 1" specular=".24" shininess=".36"/>
    <material name="prop" rgba=".063 .066 .075 1" specular=".22" shininess=".28"/>
    <material name="alloy" rgba=".58 .61 .66 1" specular=".85" shininess=".63"/>
    <material name="glass" rgba=".026 .08 .15 1" specular="1" shininess=".92"/>
    """
    for name, color in PAINT.items():
        xml += f'<material name="{name}" rgba="{color} 1" specular=".48" shininess=".43"/>'
    return xml, {"guard.obj":rail(42.5,1.085,1.85,3.6),
                 "support.obj":guard_support(),
                 "brace.obj":rail(18,.65,1.05,1.55)}


def visuals(index, color, arms):
    parts = []

    section = None
    def part(kind, attrs, material="frame"):
        if section and 'name="' not in attrs:
            attrs = f'name="{section}{index}_{rotor}_{len(parts)}" ' + attrs
        parts.append(f'<geom type="{kind}" contype="0" conaffinity="0" group="2" material="{material}" {attrs}/>')

    def strut(start, end, radius, material="frame"):
        coords = " ".join(map(str, (*start,*end)))
        part("capsule", f'fromto="{coords}" size="{radius}"',material)

    part("mesh",'mesh="belly"',"housing")
    part("box",'pos=".002 0 -.013" size=".018 .011 .0001"',"recess")
    for slot in range(-3,4):
        strut((-.016,slot*.0035,-.013),(.020,slot*.0035,-.013),.00094,"housing")
    for sign in (-1,1):
        for radius,level,finish in [(.0033,-.0126,"frame"),(.0026,-.013,"recess"),
                                    (.0017,-.0132,"glass")]:
            part("cylinder",f'pos="-.022 {sign*.0065} {level}" size="{radius} .00035"',finish)
        for east in (-.019,.019):
            part("cylinder",f'pos="{east} {sign*.0115} -.0126" size=".001 .00032"',"recess")
    part("box",'pos="-.022 0 -.013" size=".0015 .0016 .0003"',"recess")
    part("box",'pos=".032 0 -.001" size=".0012 .010 .0065"',"prop")
    part("ellipsoid",'pos=".0334 .007 .001" size=".0006 .0013 .0019"',"glass")
    part("mesh",'mesh="canopy"',color.removesuffix("-NEW"))
    lettering = [
        [(0,2),(2,2),(1,2),(1,0)],
        [(5,2),(3,2),(3,0),(5,0)],
        [(3,1),(4.5,1)],
        [(6,2),(6,0),(8,0)],
        [(9,2),(9,0),(11,0)],
        [(12,1.6),(12.4,2),(13.6,2),(14,1.6),(14,.4),(13.6,0),(12.4,0),(12,.4),(12,1.6)]
    ]
    ink = "alloy" if color=="BLACK" else "frame"
    for stroke in lettering:
        points = [(-.021+.001*vertical,.001*(7-horizontal),.0161) for horizontal,vertical in stroke]
        for start,end in zip(points,points[1:]):
            strut(start,end,.00017,ink)
    part("box",'size=".003 .007 .001" pos="-.030 0 .014"')
    part("box",'size=".002 .008 .003" pos="-.032 0 .01"')
    part("box",'size=".001 .005 .001" pos="-.034 0 .011"',"alloy")
    for depth, radius, material in [(.033,.005,"housing"),(.0338,.0042,"prop"),
                                    (.0348,.0039,"frame"),(.0354,.0029,"glass")]:
        part("cylinder",f'size="{radius} .001" pos="{depth} 0 -.002" euler="0 90 0"',material)
    for sign in (-1,1):
        # Keep the panel 0.3 mm proud of the 15 mm hull and ribs above it.
        part("box",f'size=".017 .001 .0038" pos="-.006 {sign*.0143} -.003"')
        for vent in range(7):
            part("box",f'size=".0005 .00045 .002" pos="{-.014+vent*.0027} {sign*.0153} -.003"',"prop")
    for rotor,(east,north) in enumerate(arms):
        section = "spar"
        pivot = f"{east} {north}"
        angle = math.atan2(north,east)
        for anchor in (.16,.69):
            strut((east*anchor,north*.32,.001),(east,north,0),.00125)
        part("mesh",f'mesh="foot" pos="{pivot} 0"',"housing")
        strut((east*.67,north*.32,-.005),(east,north,-.003),.00115)
        strut((east*.9,north*.83,-.003),(east*.9,north*.83,.001),.001)
        for height, radius, half, material in [(-.0195,.0033,.0005,"frame"),
                                                (-.005,.0052,.0018,"frame"),
                                                (0,.0056,.0036,"frame"),
                                                (.008,.0036,.005,"brass"),
                                                (.014,.0037,.0015,"frame"),
                                                (.017,.0021,.0022,"prop")]:
            part("cylinder",f'pos="{pivot} {height}" size="{radius} {half}"',material)
        section = "cage"
        for name,height in (("guard",.016),("brace",-.0014)):
            part("mesh",f'name="visual_{name}{index}_{rotor}" mesh="{name}" pos="{pivot} {height}" euler="0 0 {math.degrees(angle)}"')
        for offset in (-.65,.65):
            part("mesh",f'mesh="support" pos="{pivot} 0" euler="0 0 {math.degrees(angle+offset)}"')
        strut((east,north,-.002),(east+.018*math.cos(angle),
                                  north+.018*math.sin(angle),-.0014),.00085)
        for half in range(2):
            heading = math.degrees(angle)+90+180*half
            part("mesh",f'name="prop{index}_{rotor}_{half}" mesh="blade" pos="{pivot} .016" euler="0 0 {heading}"',"prop")
    return "".join(parts)


class Blades:
    def __init__(self, model):
        self.ids = np.array([model.geom(f"prop{index}_{rotor}_{half}").id
                             for index in range(1,6) for rotor in range(4) for half in range(2)])
        self.owners = model.geom_bodyid[self.ids]
        self.local = model.geom_pos[self.ids]
        self.pivots = np.repeat(model.site_pos[model.actuator_trnid[:20,0]],2,axis=0)
        self.rotation = np.empty((40,3,3))
        for matrix,number in zip(self.rotation,self.ids):
            mj.mju_quat2Mat(matrix.ravel(),model.geom_quat[number])
        self.angle = np.zeros(20)
        self.last = 0

    def update(self, data):
        self.angle += (data.time-self.last)*np.tile([1,-1,-1,1],5)*70*np.sqrt(data.ctrl[:20])
        self.last = data.time
        angle = np.repeat(self.angle,2)
        axis = data.xmat[self.owners].reshape(40,3,3)
        spin = np.broadcast_to(np.eye(3),(40,3,3)).copy()
        spin[:,0,0] = spin[:,1,1] = np.cos(angle)
        spin[:,0,1] = -np.sin(angle)
        spin[:,1,0] = np.sin(angle)
        basis = axis @ spin
        origins = data.xpos[self.owners]
        data.geom_xpos[self.ids] = origins + np.einsum("nij,nj->ni",axis,self.pivots) + np.einsum("nij,nj->ni",basis,self.local-self.pivots)
        data.geom_xmat[self.ids] = (basis @ self.rotation).reshape(40,9)

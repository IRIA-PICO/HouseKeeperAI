"""How the object missions look: tray, objects, speech bubbles and mission panel. Drawing only.

The tray and the objects are added to the picture AFTER MuJoCo has prepared it (mjvScene), never to the model, so
the mass, the collision shapes and the LiDAR of the robot are exactly the ones the navigation was trained with.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from housekeeper.fetch.missions import MissionState, RequestStatus
from housekeeper.fetch.objects import SPANISH, ObjectId
from housekeeper.fetch.sim import FetchSim

BLUE, YELLOW, PURPLE = (45, 120, 235), (240, 180, 20), (150, 80, 220)
RED, GREEN, GREY = (225, 45, 45), (35, 165, 85), (120, 128, 140)
COLORS = {"object": BLUE, "help": YELLOW, "company": PURPLE, "emergency": RED, "done": GREEN, "idle": GREY}

TRAY_HEIGHT = 1.13      # m: just above the antenna light, so that the object stands in the middle
HAND_FORWARD, HAND_HEIGHT = 0.30, 0.98
LIFT_S = 1.2            # s the object takes to move to the tray or to the person

STEPS = ((MissionState.GO_TO_OBJECT, "Ir a por el objeto"), (MissionState.PICK_UP, "Recogerlo"),
         (MissionState.GO_TO_PERSON, "Llevarlo a la persona"), (MissionState.DELIVER, "Entregarlo"),
         (MissionState.COMPLETED, "Completado"))
STATUS_SPANISH = {RequestStatus.PENDING: "Pendiente", RequestStatus.IN_PROGRESS: "En curso",
                  RequestStatus.COMPLETED: "Completada", RequestStatus.INTERRUPTED: "Interrumpida"}


# --------------------------------------------------------------------------- #
#  What is happening, in words
# --------------------------------------------------------------------------- #
def asked_object(sim: FetchSim) -> ObjectId | None:
    """The object of the errand in progress, or of the next one."""
    manager = sim.manager
    request = manager.request if manager.active else (manager.queue[0] if manager.queue else None)
    return request.object_id if request else None


def names(objects) -> str:
    """"el libro y el mando"; the short names when there are several."""
    if len(objects) == 1:
        return SPANISH[objects[0]]
    short = [SPANISH[o].replace("la botella de agua", "el agua").replace(" de la tele", "") for o in objects]
    return ", ".join(short[:-1]) + " y " + short[-1]


def anticipating(sim: FetchSim) -> bool:
    """The robot is getting something nobody has asked for (only the learned brain does it)."""
    manager = sim.manager
    return (manager.state in (MissionState.GO_TO_OBJECT, MissionState.PICK_UP)
            and manager.request.object_id not in manager.asked)


def bubbles(sim: FetchSim) -> list[tuple[str, str]]:
    """(kind, text) of what the person is saying, the most urgent first."""
    person, manager = sim.world.person, sim.manager
    if person.is_fallen:
        return [("emergency", "¡Me he caído!")]
    said = []
    if manager.state == MissionState.COMPLETED:
        said.append(("done", "¡Gracias!"))
    if person.is_asking_help:
        said.append(("help", "¿Me ayudas?"))
    if manager.asked:
        said.append(("object", f"¿Me traes {names(manager.asked)}?"))
    if sim.company is not None:
        said.append(("company", "¿Me haces compañía?"))
    return said


def robot_bubble(sim: FetchSim) -> tuple[str, str] | None:
    """(kind, text) of what the robot says at the moments that matter."""
    person, manager = sim.world.person, sim.manager
    if sim.emergency:
        fall = sim.falls[-1]
        if fall["reported"] is None:
            return "emergency", "¡Voy ahora mismo!"
        if sim.time - fall["reported"] < 4.0:
            return "emergency", "Llamando para pedir ayuda..."
        return "emergency", "Ya viene ayuda. Estoy contigo"
    if sim.falls and manager.active and not manager.paused and sim.time - sim.last_recovery < 3.0:
        return "object", "Ahora sigo con tu encargo"
    if manager.state == MissionState.GO_TO_OBJECT and sim.executor.blocked:
        return "idle", "¿Me dejas pasar?"
    if manager.state == MissionState.GO_TO_OBJECT and not manager.paused and manager.state_time < 3.0:
        if manager.putting_back:
            return "object", f"Esto no hace falta: devuelvo {names([manager.request.object_id])}"
        if anticipating(sim):
            return "object", f"Seguro que ahora quiere {names([manager.request.object_id])}"
        return "object", "¡Voy a por ello!"
    if manager.state == MissionState.DELIVER:
        return "object", "¡Aquí tienes!"
    if person.is_asking_help:
        return "help", "¡Te ayudo!"
    return None


def goal_text(sim: FetchSim) -> tuple[str, str]:
    """(kind, text) of the robot's current objective."""
    manager = sim.manager
    if sim.emergency:
        return "emergency", "Atender la caída"
    if sim.world.person.is_asking_help and (manager.paused or not manager.active):
        return "help", "Ayudar a la persona"
    if manager.putting_back:
        return "object", f"Devolver {names([manager.request.object_id])}"
    if anticipating(sim):
        return "object", f"Adelantarse: {names([manager.request.object_id])}"
    if manager.state == MissionState.GO_TO_OBJECT:
        return "object", f"Ir a {sim.layout[manager.request.object_id].spanish}".replace("a el ", "al ")
    if manager.state == MissionState.PICK_UP:
        return "object", f"Coger {SPANISH[manager.request.object_id]}"
    if manager.state == MissionState.GO_TO_PERSON:
        return "object", "Ir hasta la persona"
    if manager.state == MissionState.DELIVER:
        return "object", f"Dar {names(manager.handing)}"
    if manager.state == MissionState.COMPLETED:
        return "done", "Entrega completada"
    if sim.company is not None:
        return "company", "Hacer compañía"
    if manager.tray:
        return "idle", "Esperar con " + names(manager.tray).replace(" de la tele", "").replace("la botella de agua", "el agua")
    return "idle", "Esperar una petición"


def emergency_steps(sim: FetchSim) -> list[tuple[str, bool]]:
    """What the robot does after a fall, and whether it is already done."""
    fall = sim.falls[-1]

    def after(key):
        return f" ({fall[key] - fall['started']:.0f} s)" if fall[key] is not None else ""

    return [("Aviso de caída recibido", True),
            ("Llegar junto a la persona" + after("arrived"), fall["arrived"] is not None),
            ("Pedir ayuda, simulado" + after("reported"), fall["reported"] is not None),
            ("Acompañar hasta que llegue", False)]


# --------------------------------------------------------------------------- #
#  3D: tray and objects
# --------------------------------------------------------------------------- #
def _smooth(start, end, progress: float) -> np.ndarray:
    t = float(np.clip(progress, 0.0, 1.0))
    t = t * t * (3.0 - 2.0 * t)
    return np.asarray(start) + t * (np.asarray(end) - start) + np.array([0.0, 0.0, 0.15 * np.sin(np.pi * t)])


def tray_pose(sim: FetchSim) -> tuple[np.ndarray, float]:
    x, y, yaw = sim.world.robot.true_pose()
    return np.array([x, y, TRAY_HEIGHT]), yaw


def object_pose(sim: FetchSim, object_id: ObjectId) -> tuple[np.ndarray, float]:
    """Where to draw an object: on its furniture, on the tray or with the person."""
    manager = sim.manager
    home = np.array(sim.layout[object_id].position), 0.0
    if manager.putting_back and manager.state == MissionState.PICK_UP and manager.request.object_id == object_id:
        tray, yaw = _on_tray(sim, object_id)
        return _smooth(tray, home[0], (manager.state_time - 0.3) / LIFT_S), yaw
    if object_id in manager.tray and not (object_id in manager.handing and manager.state == MissionState.DELIVER):
        return _on_tray(sim, object_id)
    if object_id in manager.handing and manager.state in (MissionState.DELIVER, MissionState.COMPLETED):
        return _to_the_hand(sim, object_id)
    if manager.request is None or manager.request.object_id != object_id or manager.state in (
            MissionState.IDLE, MissionState.GO_TO_OBJECT):
        return home
    if manager.state == MissionState.PICK_UP:
        tray, yaw = _on_tray(sim, object_id)
        return _smooth(home[0], tray, (manager.state_time - 0.3) / LIFT_S), yaw
    return home


#: Where each object stands when there are several (m, robot frame)
TRAY_SLOTS = {ObjectId.WATER: (0.095, 0.10), ObjectId.REMOTE: (0.10, -0.05), ObjectId.BOOK: (-0.06, 0.0)}


def _on_tray(sim: FetchSim, object_id: ObjectId) -> tuple[np.ndarray, float]:
    tray, yaw = tray_pose(sim)
    arriving = [sim.manager.request.object_id] if sim.manager.state == MissionState.PICK_UP else []
    forward, left = TRAY_SLOTS[object_id] if len({*sim.manager.tray, *arriving}) > 1 else (0.0, 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    return tray + (c * forward - s * left, s * forward + c * left, 0.012), yaw


def _to_the_hand(sim: FetchSim, object_id: ObjectId) -> tuple[np.ndarray, float]:
    manager = sim.manager
    tray, yaw = _on_tray(sim, object_id)
    person = sim.world.person
    px, py = person.position
    x, y, _ = sim.world.robot.true_pose()
    towards = np.array([x - px, y - py]) / max(np.hypot(x - px, y - py), 1e-6)
    hand = np.array([px + HAND_FORWARD * towards[0], py + HAND_FORWARD * towards[1], HAND_HEIGHT])
    done = manager.state == MissionState.COMPLETED
    hand[2] += 0.16 * manager.handing.index(object_id)
    return _smooth(tray, hand, 1.0 if done else (manager.state_time - 0.4) / LIFT_S), yaw


class Caregiver:
    """The person who comes after the robot has called: only a drawing, to show that the call had an effect."""

    ENTRANCE, WALK_IN = (5.6, 0.0), 1.2     # m, m/s at most

    def __init__(self):
        self.fall: dict | None = None

    def pose(self, sim: FetchSim) -> tuple[float, float, float, float] | None:
        """(x, y, yaw, opacity), or None when nobody is there."""
        fall = sim.falls[-1] if sim.falls else None
        if fall is None or fall["reported"] is None:
            self.fall = None
            return None
        person = sim.world.person
        if fall is not self.fall:
            self.fall = fall
            arrival = sim.time + max(person.state_duration - person.time_in_state, 0.0)
            px, py = person.position
            path = sim.world.person_grid.plan(self.ENTRANCE, (px, py), avoid=[(px, py, 0.35)]) or [self.ENTRANCE]
            self.nodes = np.array([self.ENTRANCE, *path])
            self.lengths = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.nodes, axis=0).T))]
            self.end, self.leave = arrival - 1.5, arrival + 3.0
            self.begin = max(sim.time, self.end - self.lengths[-1] / self.WALK_IN)
        if not self.begin <= sim.time <= self.leave:
            return None
        travelled = self.lengths[-1] * min(1.0, (sim.time - self.begin) / max(self.end - self.begin, 0.1))
        x, y = (np.interp(travelled, self.lengths, self.nodes[:, k]) for k in (0, 1))
        ahead = [np.interp(travelled + 0.3, self.lengths, self.nodes[:, k]) for k in (0, 1)]
        if travelled >= self.lengths[-1] - 0.3:
            ahead = person.position
        opacity = min(1.0, sim.time - self.begin + 0.1, self.leave - sim.time)
        return float(x), float(y), float(np.arctan2(ahead[1] - y, ahead[0] - x)), float(max(opacity, 0.0))


def add_props(scene: mujoco.MjvScene, sim: FetchSim, caregiver: Caregiver | None = None,
              soft_shadows: bool = False) -> None:
    """Append the tray, the three objects, the route and the emergency effects to a scene.

    soft_shadows: a dark disc under robot and person, for when the real shadows are off."""
    cylinder, box, sphere = (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE)

    def add(kind, size, origin, yaw, offset, rgba, glow=0.0):
        if scene.ngeom >= scene.maxgeom:
            return
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.array([*size, 0.0, 0.0])[:3].astype(float),
                            np.asarray(origin) + rotation @ np.array(offset, float), rotation.ravel(),
                            np.array(rgba, np.float32))
        geom.emission = glow
        scene.ngeom += 1

    tray, yaw = tray_pose(sim)
    accent = np.array(COLORS[goal_text(sim)[0]]) / 255.0
    for angle in (0.6, 2.2, 3.8, 5.4):       # thin supports from the head to the tray
        add(cylinder, (0.006, 0.065), tray, yaw, (0.10 * np.cos(angle), 0.10 * np.sin(angle), -0.07),
            (0.75, 0.77, 0.8, 1.0))
    add(cylinder, (0.185, 0.007), tray, yaw, (0, 0, -0.004), (*accent, 1.0))      # rim, colour = current goal
    add(cylinder, (0.170, 0.006), tray, yaw, (0, 0, 0.002), (0.95, 0.95, 0.97, 1.0))

    pos, yaw = object_pose(sim, ObjectId.WATER)
    add(cylinder, (0.043, 0.085), pos, yaw, (0, 0, 0.085), (0.25, 0.62, 0.98, 0.75))
    add(cylinder, (0.045, 0.028), pos, yaw, (0, 0, 0.095), (1.0, 1.0, 1.0, 1.0))
    add(cylinder, (0.020, 0.022), pos, yaw, (0, 0, 0.190), (0.45, 0.75, 1.0, 0.9))
    add(cylinder, (0.023, 0.013), pos, yaw, (0, 0, 0.222), (0.05, 0.25, 0.85, 1.0))

    pos, yaw = object_pose(sim, ObjectId.REMOTE)
    add(box, (0.036, 0.125, 0.014), pos, yaw, (0, 0, 0.014), (0.10, 0.10, 0.12, 1.0))
    add(sphere, (0.012, 0.012, 0.012), pos, yaw, (0, 0.098, 0.026), (0.95, 0.1, 0.1, 1.0))
    for row in range(4):
        for column in (-0.016, 0.016):
            add(box, (0.009, 0.009, 0.004), pos, yaw, (column, 0.055 - 0.035 * row, 0.031), (0.85, 0.87, 0.9, 1.0))

    pos, yaw = object_pose(sim, ObjectId.BOOK)
    add(box, (0.085, 0.120, 0.005), pos, yaw, (0, 0, 0.005), (0.78, 0.16, 0.20, 1.0))
    add(box, (0.080, 0.114, 0.016), pos, yaw, (0.003, 0, 0.026), (0.97, 0.95, 0.88, 1.0))
    add(box, (0.085, 0.120, 0.005), pos, yaw, (0, 0, 0.047), (0.78, 0.16, 0.20, 1.0))
    add(box, (0.045, 0.012, 0.001), pos, yaw, (0, 0.05, 0.053), (0.98, 0.85, 0.35, 1.0))

    if soft_shadows:
        x, y, _ = sim.world.robot.true_pose()
        for cx, cy in ((x, y), *(c[:2] for c in sim.world.person.occupied_circles()[::2])):
            for radius, alpha in ((0.38, 0.12), (0.30, 0.16)):
                add(cylinder, (radius, 0.001), (cx, cy, 0.0125), 0.0, (0, 0, 0), (0.0, 0.0, 0.0, alpha))
    path = sim.executor._path if sim.manager.active or sim.emergency else None
    if path:                                 # the planned route, as dots on the floor
        nodes = np.array([sim.world.robot.true_pose()[:2], *path])
        lengths = np.r_[0.0, np.cumsum(np.hypot(*np.diff(nodes, axis=0).T))]
        for s in np.arange(0.45, lengths[-1], 0.35):
            add(cylinder, (0.045, 0.003), (np.interp(s, lengths, nodes[:, 0]), np.interp(s, lengths, nodes[:, 1]), 0.02),
                0.0, (0, 0, 0), (*accent, 0.9), glow=0.6)
    if sim.manager.state == MissionState.GO_TO_OBJECT and not sim.manager.paused:
        x, y, z = sim.layout[sim.manager.request.object_id].position     # bobbing marker over the object
        add(sphere, (0.055, 0.055, 0.08), (x, y, z + 0.5 + 0.05 * np.sin(4 * sim.time)), 0.0, (0, 0, 0),
            (*np.array(BLUE) / 255.0, 0.95), glow=0.6)
    if sim.world.person.is_fallen:           # red waves on the floor around the person
        px, py = sim.world.person.position
        for k in range(3):
            phase = (0.5 * sim.time + k / 3) % 1.0
            add(cylinder, (0.4 + 1.4 * phase, 0.002), (px, py, 0.014 + 0.004 * k), 0.0, (0, 0, 0),
                (0.95, 0.1, 0.1, 0.40 * (1.0 - phase)), glow=0.5)
    pose = caregiver.pose(sim) if caregiver is not None else None
    if pose is not None:
        x, y, yaw, opacity = pose
        green, skin, dark = (0.10, 0.62, 0.50, opacity), (0.93, 0.76, 0.63, opacity), (0.18, 0.2, 0.28, opacity)
        capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
        for side in (-0.09, 0.09):
            add(capsule, (0.065, 0.32), (x, y, 0), yaw, (0, side, 0.42), dark)
            add(capsule, (0.05, 0.22), (x, y, 0), yaw, (0, 2.7 * side, 1.12), green)
        add(capsule, (0.17, 0.22), (x, y, 0), yaw, (0, 0, 1.08), green)
        add(sphere, (0.12, 0.12, 0.13), (x, y, 0), yaw, (0, 0, 1.60), skin)
        add(sphere, (0.125, 0.13, 0.10), (x, y, 0), yaw, (-0.02, 0, 1.66), (0.25, 0.15, 0.1, opacity))
        add(box, (0.005, 0.018, 0.055), (x, y, 0), yaw, (0.17, 0, 1.2), (1, 1, 1, opacity))
        add(box, (0.005, 0.055, 0.018), (x, y, 0), yaw, (0.17, 0, 1.2), (1, 1, 1, opacity))


# --------------------------------------------------------------------------- #
#  2D: icons, bubbles and panel. Small RGBA pictures that the video and the window put on top of the house
# --------------------------------------------------------------------------- #
SMOOTH = 2      # drawn at twice the size and reduced, so that the edges are not jagged
OVERLAY = 0.75  # size of the bubbles and panels over the house: smaller covers less of it
WHITE, INK, DIM, NIGHT = (255, 255, 255), (25, 28, 36), (150, 158, 172), (20, 24, 32)


@lru_cache(maxsize=16)
def font(size: int):
    from housekeeper.rlhf.rollout import caption_font
    return caption_font(size * SMOOTH)


def canvas(width: float, height: float):
    image = Image.new("RGBA", (int(width * SMOOTH), int(height * SMOOTH)), (0, 0, 0, 0))
    return image, ImageDraw.Draw(image)


def finish(image: Image.Image, scale: float = 1.0) -> Image.Image:
    return image.resize((round(image.width * scale / SMOOTH), round(image.height * scale / SMOOTH)), Image.LANCZOS)


def draw_icon(draw, kind: str, object_id: ObjectId | None, cx: float, cy: float, r: float, color) -> None:
    """White symbol on a coloured disc."""
    white = (255, 255, 255)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    u = r / 10.0

    def rect(x0, y0, x1, y1, fill=white, radius=1.0):
        draw.rounded_rectangle((cx + x0 * u, cy + y0 * u, cx + x1 * u, cy + y1 * u), radius * u, fill=fill)

    if kind == "object" and object_id == ObjectId.WATER:
        rect(-1.5, -7, 1.5, -4.5)
        rect(-3, -4, 3, 7, radius=1.5)
        rect(-3, 0, 3, 3, fill=color, radius=0)
    elif kind == "object" and object_id == ObjectId.REMOTE:
        rect(-2.8, -7, 2.8, 7, radius=1.5)
        for y in (-4.5, -1.5, 1.5, 4.5):
            draw.ellipse((cx - 1.1 * u, cy + (y - 1.1) * u, cx + 1.1 * u, cy + (y + 1.1) * u), fill=color)
    elif kind == "object":
        rect(-6, -5, -0.4, 5.5, radius=0.8)
        rect(0.4, -5, 6, 5.5, radius=0.8)
        for y in (-2.5, 0, 2.5):
            rect(-4.8, y - 0.4, -1.6, y + 0.4, fill=color, radius=0)
            rect(1.6, y - 0.4, 4.8, y + 0.4, fill=color, radius=0)
    elif kind == "emergency":
        rect(-1.2, -6.5, 1.2, 2, radius=1.2)
        draw.ellipse((cx - 1.5 * u, cy + 3.5 * u, cx + 1.5 * u, cy + 6.5 * u), fill=white)
    elif kind == "help":
        rect(-1.6, -6, 1.6, 6, radius=0.6)
        rect(-6, -1.6, 6, 1.6, radius=0.6)
    elif kind == "company":
        draw.ellipse((cx - 5.6 * u, cy - 5 * u, cx + 0.4 * u, cy + 1 * u), fill=white)
        draw.ellipse((cx - 0.4 * u, cy - 5 * u, cx + 5.6 * u, cy + 1 * u), fill=white)
        draw.polygon([(cx - 5.2 * u, cy - 0.4 * u), (cx + 5.2 * u, cy - 0.4 * u), (cx, cy + 6 * u)], fill=white)
    elif kind == "done":
        draw.line([(cx - 5 * u, cy), (cx - 1.5 * u, cy + 4 * u), (cx + 5.5 * u, cy - 4 * u)], fill=white,
                  width=max(2, int(2.4 * u)), joint="curve")
    else:
        for x in (-4.5, 0, 4.5):
            draw.ellipse((cx + (x - 1.5) * u, cy - 1.5 * u, cx + (x + 1.5) * u, cy + 1.5 * u), fill=white)


@lru_cache(maxsize=64)
def bubble_image(kind: str, text: str, object_id: ObjectId | None, robot: bool, tail: int | None) -> Image.Image:
    """Speech bubble. tail: x of the pointer from the left edge, or None without it (the speaker is off screen).
    The person's bubbles are filled with the colour of the request; the robot's are dark with a coloured edge."""
    k, color = SMOOTH, COLORS[kind]
    letters = font(21 if robot else 25)
    width = 60 + letters.getlength(text) / k + 22
    image, draw = canvas(width, 70)
    ink = WHITE if robot or kind != "help" else INK
    if tail is not None:
        draw.polygon([((tail - 11) * k, 50 * k), ((tail + 11) * k, 50 * k), (tail * k, 69 * k)], fill=color)
    draw.rounded_rectangle((0, 0, width * k - 1, 54 * k), 20 * k, fill=NIGHT if robot else color,
                           outline=color if robot else WHITE, width=3 * k)
    draw_icon(draw, kind, object_id, 30 * k, 27 * k, 19 * k, color)
    if not robot:
        draw.ellipse((11 * k, 8 * k, 49 * k, 46 * k), outline=WHITE, width=k)
    draw.text((57 * k, 27 * k), text, font=letters, anchor="lm", fill=ink)
    return finish(image, OVERLAY)


@lru_cache(maxsize=64)
def _panel_image(kind: str, goal: str, header: tuple | None, steps: tuple) -> Image.Image:
    """steps: (text, "done" | "now" | "paused" | "todo")"""
    k, width = SMOOTH, 340
    height = 78 + (62 if header else 0) + 32 * len(steps) + (8 if steps else 0)
    image, draw = canvas(width, height)
    draw.rounded_rectangle((0, 0, width * k - 1, height * k - 1), 16 * k, fill=(*NIGHT, 235))
    draw.rounded_rectangle((0, 0, 8 * k, height * k - 1), 4 * k, fill=COLORS[kind])
    draw.text((24 * k, 10 * k), "OBJETIVO DEL ROBOT", font=font(14), fill=DIM)
    draw.text((24 * k, 30 * k), goal, font=font(23), fill=WHITE)
    y = 78
    if header:
        object_id, status, status_color = header
        draw_icon(draw, "object", object_id, 44 * k, (y + 24) * k, 21 * k, BLUE)
        draw.text((76 * k, y * k), SPANISH[object_id].split(" ", 1)[1].capitalize(), font=font(20), fill=WHITE)
        draw.text((76 * k, (y + 26) * k), status, font=font(16), fill=status_color)
        y += 62
    for text, state in steps:
        dot = {"done": GREEN, "now": COLORS[kind], "paused": RED, "todo": (62, 70, 84)}[state]
        if state == "done":
            draw_icon(draw, "done", None, 44 * k, (y + 14) * k, 11 * k, dot)
        else:
            draw.ellipse((33 * k, (y + 3) * k, 55 * k, (y + 25) * k), fill=dot)
        draw.text((76 * k, (y + 14) * k), text, font=font(17), anchor="lm", fill=DIM if state == "todo" else WHITE)
        y += 32
    return finish(image, OVERLAY)


def panel_image(sim: FetchSim) -> Image.Image:
    manager, request = sim.manager, sim.manager.request
    kind, goal = goal_text(sim)
    header, steps = None, []
    if manager.state != MissionState.IDLE and not anticipating(sim):
        color = {RequestStatus.INTERRUPTED: (255, 120, 120), RequestStatus.COMPLETED: (110, 225, 150)}.get(
            request.status, (120, 180, 255))
        text = "En pausa: la persona es lo primero" if manager.paused else STATUS_SPANISH[request.status]
        header = request.object_id, text, color
    if sim.emergency:
        current = True
        for text, done in emergency_steps(sim):
            steps.append((text, "done" if done else "now" if current else "todo"))
            current = current and done
    elif header:
        order = [s for s, _ in STEPS]
        now = order.index(manager.state)
        for i, (state, text) in enumerate(STEPS):
            done = i < now or manager.state == MissionState.COMPLETED
            steps.append((text, "done" if done else "todo" if i > now else "paused" if manager.paused else "now"))
    return _panel_image(kind, goal, header, tuple(steps))


OPTION_NAMES = ("Coger el agua", "Coger el mando", "Coger el libro", "Entregar lo que lleva", "Ayudar",
                "Hacer compañía", "Volver a la base", "Esperar cerca", "Esperar aquí")
OPTION_COLORS = (BLUE, BLUE, BLUE, GREEN, YELLOW, PURPLE, GREY, (35, 140, 150), GREY)


@lru_cache(maxsize=64)
def _brain_image(title: str, values: tuple, chosen: int, on_tray: tuple = ()) -> Image.Image:
    """values: per option, a length from 0 to 1, or None if it is not possible now."""
    k, width = SMOOTH, 300
    image, draw = canvas(width, 62 + 27 * len(values))
    draw.rounded_rectangle((0, 0, image.width - 1, image.height - 1), 16 * k, fill=(*NIGHT, 235))
    draw.text((18 * k, 9 * k), "¿QUÉ HAGO PRIMERO?", font=font(14), fill=DIM)
    draw.text((18 * k, 27 * k), title, font=font(18), fill=WHITE)
    for i, value in enumerate(values):
        y = 57 + 27 * i
        if i == chosen:
            draw.rounded_rectangle((9 * k, y * k, (width - 9) * k, (y + 25) * k), 8 * k, fill=(52, 62, 80))
        ink = (90, 98, 112) if value is None else WHITE
        draw.text((18 * k, (y + 12.5) * k), OPTION_NAMES[i].replace("Coger", "Devolver") if i in on_tray else OPTION_NAMES[i], font=font(15), anchor="lm", fill=ink)
        if value is not None:
            draw.rounded_rectangle((180 * k, (y + 7) * k, (180 + 8 + 98 * value) * k, (y + 18) * k), 5 * k,
                                   fill=OPTION_COLORS[i])
    return finish(image, OVERLAY)


def brain_image(sim) -> Image.Image | None:
    """What the policy thinks of every option at its last decision. The longest bar is the one it chose.

    Values are costs expected from now on; a bar of half length means about 15 weighted seconds of waiting more."""
    view = sim.last_view
    if view is None:
        return None
    if sim.emergency:
        return _brain_image("Caída: regla fija, no decide", (None,) * len(OPTION_NAMES), -1)
    chosen = int(sim.manager.option)
    back = tuple(k for k in range(3) if view.tray[k] and not view.wanted[k])      # a guess can be put back
    if hasattr(sim.policy, "values"):
        q = sim.last_values
        bars = tuple(None if not np.isfinite(v) else round(float(np.exp((v - q.max()) / 22.0)), 2) for v in q)
        return _brain_image("Cerebro aprendido (DQN)", bars, chosen, back)
    bars = tuple(None if not ok else float(i == chosen) for i, ok in enumerate(view.mask()))
    return _brain_image("Reglas escritas a mano", bars, chosen, back)


def free_place(wanted, size, picture, taken, avoid=()) -> tuple[int, int]:
    """(left, top) nearest to `wanted` where a box fits in the picture without touching the ones in `taken`.

    avoid: pixels better not covered (the person and the robot). The nearest free place always has each side at the wanted position,
    against another box or against the edge of the picture, so it is enough to try those."""
    (w, h), (width, height), margin, gap = size, picture, 8, 4
    x0 = int(np.clip(wanted[0], margin, max(margin, width - w - margin)))
    y0 = int(np.clip(wanted[1], margin, max(margin, height - h - margin)))
    lefts = {x0, *(b[2] + gap for b in taken), *(b[0] - w - gap for b in taken)}
    tops = {y0, *(b[3] + gap for b in taken), *(b[1] - h - gap for b in taken)}
    best = None
    for left in lefts:
        for top in tops:
            if not (margin <= left <= width - w - margin and margin <= top <= height - h - margin):
                continue
            if any(left < b[2] and left + w > b[0] and top < b[3] and top + h > b[1] for b in taken):
                continue
            covered = sum(left <= x <= left + w and top <= y <= top + h for x, y in avoid)
            cost = abs(left - x0) + abs(top - y0) + 120 * covered
            if best is None or (cost, top, left) < best:
                best = cost, top, left
    return (best[2], best[1]) if best else (x0, y0)      # no room at all: a tiny window


def overlays(sim: FetchSim, project, size: tuple[int, int], bottom: int = 0) -> list[tuple[Image.Image, int, int]]:
    """(picture, left, top) of the panel and the bubbles. project: 3D point -> pixel. bottom: reserved height."""
    width, height = size[0], size[1] - bottom
    panel = panel_image(sim)
    placed = [(panel, 14, 14)]
    taken = [(14, 14, 14 + panel.width, 14 + panel.height)]
    brain = brain_image(sim) if hasattr(sim, "policy") else None
    if brain is not None:
        placed.append((brain, width - brain.width - 14, 14))
        taken.append((width - brain.width - 14, 14, width - 14, 14 + brain.height))

    x, y, _ = sim.world.robot.true_pose()
    person = sim.world.person
    bodies = [(*person.position, z) for z in ((0.2, 0.4) if person.is_fallen else (1.0, 1.35, 1.7))]
    bodies += [(x, y, 0.6), (x, y, 1.0)]
    faces = [pixel for pixel in map(project, bodies) if pixel is not None]

    def say(point, kind, text, object_id, robot):
        anchor = project(point)
        if anchor is None:
            anchor = width / 2, height + 1.0
        w, h = bubble_image(kind, text, object_id, robot, None).size
        left, top = free_place((anchor[0] - w / 2, anchor[1] - h), (w, h), (width, height), taken, faces)
        near = left < anchor[0] < left + w and abs(top + h - anchor[1]) < 30
        tail = None
        if near:                  # in the units in which the bubble is drawn, in steps so that the cache is useful
            tail = 6 * (int(np.clip((anchor[0] - left) / OVERLAY, 28, w / OVERLAY - 28)) // 6)
        placed.append((bubble_image(kind, text, object_id, robot, tail), left, top))
        taken.append((left, top, left + w, top + h))

    for kind, text in bubbles(sim):       # the most urgent first: it gets the place next to the person
        say((*person.position, 0.7 if person.is_fallen else 1.9), kind, text,
            asked_object(sim) if kind == "object" else None, False)
    speech = robot_bubble(sim)
    if speech is not None:
        carrying = bool(sim.manager.tray)
        say((x, y, 1.45 if carrying else 1.2), *speech, asked_object(sim), True)
    return placed


# --------------------------------------------------------------------------- #
#  Camera and video
# --------------------------------------------------------------------------- #
class Director:
    """Decides where the camera looks: wide at the beginning, close when something happens."""

    def __init__(self, sim: FetchSim):
        self.sim = sim
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.view: np.ndarray | None = None
        self.in_kitchen = False

    def _wanted_view(self) -> np.ndarray:
        """(x, y, z, distance, elevation)"""
        sim, manager = self.sim, self.sim.manager
        x, y, _ = sim.world.robot.true_pose()
        px, py = sim.world.person.position
        gap = float(np.hypot(x - px, y - py))
        middle = (x + px) / 2, (y + py) / 2
        if self.in_kitchen:
            sx, sy = sim.layout[manager.request.object_id].stand
            return np.array([sx, sy - 0.25, 0.9, 2.9, -32.0])
        if gap < 2.6 or (sim.world.person.is_fallen and gap < 5.0):
            return np.array([*middle, 0.7, float(np.clip(3.4 + 0.6 * gap, 4.4, 6.5)), -52.0])
        if manager.state == MissionState.PICK_UP and not manager.paused:
            return np.array([x, y, 0.8, 3.4, -50.0])
        starting = manager.state == MissionState.GO_TO_OBJECT and manager.state_time < 2.5
        if sim.emergency or manager.paused or starting or manager.state == MissionState.IDLE:   # both in the picture
            return np.array([*middle, 0.6, float(np.clip(4.5 + 0.95 * gap, 6.0, 13.5)), -62.0])
        return np.array([x, y, 0.5, 5.0, -58.0])

    def _behind_south_wall(self) -> bool:
        """The south wall hides the counter: film that pick-up from inside the kitchen."""
        manager = self.sim.manager
        if manager.request is None or not manager.active or manager.paused or self.sim.emergency:
            return False
        target = self.sim.layout[manager.request.object_id]
        x, y, _ = self.sim.world.robot.true_pose()
        return target.name.startswith("counter") and bool(np.hypot(x - target.stand[0], y - target.stand[1]) < 0.9)

    def update(self, dt: float) -> mujoco.MjvCamera:
        cut = self._behind_south_wall() != self.in_kitchen
        self.in_kitchen = self._behind_south_wall()
        wanted = self._wanted_view()
        if self.view is None or cut:
            self.view = wanted
        self.view = self.view + (1.0 - np.exp(-dt / 0.7)) * (wanted - self.view)
        self.camera.azimuth = -40.0 if self.in_kitchen else 90.0
        self.camera.lookat[:] = self.view[:3]
        self.camera.distance, self.camera.elevation = self.view[3], self.view[4]
        return self.camera


def projector(scene: mujoco.MjvScene, fovy: float, size: tuple[int, int]):
    """Function: 3D point -> (x, y) pixel, or None behind the camera."""
    cameras = scene.camera
    position = (np.array(cameras[0].pos) + cameras[1].pos) / 2
    forward, up = np.array(cameras[0].forward), np.array(cameras[0].up)
    right = np.cross(forward, up)
    focal = (size[1] / 2) / np.tan(np.radians(fovy) / 2)

    def project(point):
        delta = np.asarray(point, float) - position
        depth = float(delta @ forward)
        if depth <= 0.05:
            return None
        return size[0] / 2 + focal * float(delta @ right) / depth, size[1] / 2 - focal * float(delta @ up) / depth
    return project


def emergency_frame(size: tuple[int, int], time: float) -> tuple[int, tuple[int, int, int, int]]:
    """(thickness, RGBA) of the pulsing red edge of the picture during an emergency."""
    return max(6, size[1] // 70), (*RED, int(130 + 110 * np.sin(5.0 * time)))


class MissionVideo:
    """Writes the pictures straight to an mp4 (nothing is kept in memory). Pass on_step to FetchSim.run()."""

    def __init__(self, sim: FetchSim, path: Path | None, speed: float = 1.0, fps: int = 25,
                 size: tuple[int, int] = (1280, 720)):
        self.sim, self.size, self.writer = sim, size, None
        self.director, self.caregiver = Director(sim), Caregiver()
        quality = sim.world.model.vis.quality       # of this copy of the model only, and only for drawing
        quality.offsamples, quality.shadowsize = 4, 2048
        self.renderer = mujoco.Renderer(sim.world.model, height=size[1], width=size[0])
        self.options = mujoco.MjvOption()
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        self.every = max(1, round(speed / fps / sim.world.model.opt.timestep))
        if path is not None:
            import imageio.v2 as imageio
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p",
                                             macro_block_size=None, quality=8)

    def on_step(self) -> None:
        if self.sim.world._step_count % self.every == 0:
            self.writer.append_data(np.asarray(self.frame(self.every * self.sim.world.model.opt.timestep)))

    def frame(self, dt: float) -> Image.Image:
        sim = self.sim
        self.renderer.update_scene(sim.world.data, camera=self.director.update(dt), scene_option=self.options)
        add_props(self.renderer.scene, sim, self.caregiver)
        image = Image.fromarray(self.renderer.render())
        if sim.emergency:
            thickness, color = emergency_frame(self.size, sim.time)
            layer = Image.new("RGBA", self.size, (0, 0, 0, 0))
            ImageDraw.Draw(layer).rectangle((0, 0, self.size[0] - 1, self.size[1] - 1), outline=color, width=thickness)
            image.paste(layer, (0, 0), layer)
        project = projector(self.renderer.scene, sim.world.model.vis.global_.fovy, self.size)
        for picture, x, y in overlays(sim, project, self.size):
            image.paste(picture, (x, y), picture)
        return image

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.renderer.close()

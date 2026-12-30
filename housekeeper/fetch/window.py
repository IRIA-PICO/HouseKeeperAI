"""The live demo: one window with the house, the speech bubbles, the mission panel and the buttons.

It draws the MuJoCo scene itself (glfw + mjr_render) instead of using MuJoCo's viewer, whose labels are plain
text without colours. The simulation always takes the same 10 Hz decisions: the speed buttons only change how
fast it is shown, never how fast the robot drives, because the navigation was trained with its current limits.
"""

from __future__ import annotations

import time
from dataclasses import replace

import glfw
import mujoco
import numpy as np

from housekeeper.envs.person import SPOTS
from housekeeper.fetch.objects import ObjectId
from housekeeper.fetch.brain import BrainSim
from housekeeper.fetch.tasks import fixed_priority
from housekeeper.fetch.visuals import (BLUE, DIM, GREY, INK, NIGHT, PURPLE, RED, SMOOTH, WHITE, YELLOW, Caregiver, Director,
                                       add_props, canvas, draw_icon, emergency_frame, finish, font, overlays, projector)

BAR = 96                      # height of the button bar
SPEEDS = (1, 2, 3, 4)
FRAME_S = 1 / 30


class DemoWindow:
    def __init__(self, sim: BrainSim, seed: int = 0, speed: int = 2, shadows: bool = False,
                 size: tuple[int, int] = (1280, 760)):
        """shadows: real ones look better but make every picture two or three times slower."""
        self.sim, self.seed, self.speed = sim, seed, speed
        self.brains = list(dict.fromkeys([sim.policy, fixed_priority]))     # what the button switches between
        self.paused = self.sensors = self.free_camera = False
        self.pending: list = []             # button actions, run between two decisions and never in the middle of one
        sim.reset(seed)
        if not glfw.init():
            raise RuntimeError("Could not open a window (glfw)")
        glfw.window_hint(glfw.SAMPLES, 2)
        self.window = glfw.create_window(*size, "HK-01, tu robot en casa", None, None)
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        model = sim.world.model
        model.vis.quality.shadowsize = 1024   # drawing only, of this copy of the model
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.scene = mujoco.MjvScene(model, maxgeom=3000)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        self.shadows = shadows
        self.options = mujoco.MjvOption()
        self.director, self.caregiver = Director(sim), Caregiver()
        self.mouse = None
        self.buttons = self._buttons()
        glfw.set_mouse_button_callback(self.window, self._on_click)
        glfw.set_cursor_pos_callback(self.window, self._on_move)
        glfw.set_scroll_callback(self.window, self._on_scroll)
        glfw.set_key_callback(self.window, self._on_key)
        self.last_frame, self.draw_s = time.perf_counter(), 0.02
        self._sync_clock()

    # ------------------------------------------------------------------ #
    #  Buttons: (key, text, icon kind, object, colour, action)
    # ------------------------------------------------------------------ #
    def _buttons(self) -> list[tuple]:
        sim = self.sim
        return [
            ("1", "Agua", "object", ObjectId.WATER, BLUE, lambda: sim.request_object(ObjectId.WATER)),
            ("2", "Mando", "object", ObjectId.REMOTE, BLUE, lambda: sim.request_object(ObjectId.REMOTE)),
            ("3", "Libro", "object", ObjectId.BOOK, BLUE, lambda: sim.request_object(ObjectId.BOOK)),
            ("4", "Ayuda", "help", None, YELLOW, sim.request_help),
            ("5", "Compañía", "company", None, PURPLE, sim.request_company),
            ("6", "¡Caída!", "emergency", None, RED, self._fall),
            ("9", "¡Todo!", "idle", None, BLUE, self._everything),
            ("R", "Rutina", "idle", None, GREY, self._toggle_routine),
            ("B", "Cerebro", "idle", None, NIGHT, self._next_brain),
            ("7", "Se mueve", "idle", None, GREY, self._move_person),
            ("8", "Otra casa", "idle", None, GREY, self._restart),
            ("V", "Velocidad", "speed", None, NIGHT, self._next_speed),
            ("S", "Sensores", "idle", None, GREY, self._toggle_sensors),
            ("C", "Cámara", "idle", None, GREY, self._reset_camera),
        ]

    def _fall(self) -> None:
        if not self.sim.world.person.is_fallen:
            self.sim.make_person_fall()

    def _everything(self) -> None:
        """Several requests at once: here the order matters."""
        for object_id in ObjectId:
            self.sim.request_object(object_id)
        self.sim.request_company()

    def _toggle_routine(self) -> None:
        """The person asks for things alone, following their habits."""
        self.sim.config = replace(self.sim.config, auto_requests=not self.sim.config.auto_requests)

    def _next_brain(self) -> None:
        self.sim.set_policy(self.brains[(self.brains.index(self.sim.policy) + 1) % len(self.brains)])

    def _move_person(self) -> None:
        x, y = self.sim.world.person.position
        self.sim.send_person_to(max(SPOTS, key=lambda s: np.hypot(s.x - x, s.y - y)).name)

    def _restart(self) -> None:
        self.seed += 1
        self.sim.reset(self.seed)
        self.director.view, self.caregiver.fall = None, None
        self._sync_clock()

    def _next_speed(self) -> None:
        self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)]
        self._sync_clock()

    def _toggle_sensors(self) -> None:
        self.sensors = not self.sensors

    def _reset_camera(self) -> None:
        self.free_camera = not self.free_camera
        if self.free_camera:                    # the whole house; drag and scroll to look around
            camera = self.director.camera
            camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = (0.0, -0.3, 0.0), 15.5, 90.0, -65.0
        else:
            self.director.view = None

    def _button_rects(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        w = min(108, (width - 20) // len(self.buttons) - 6)
        left = (width - len(self.buttons) * (w + 6)) // 2
        return [(left + i * (w + 6), height - BAR + 10, w, BAR - 20) for i in range(len(self.buttons))]

    # ------------------------------------------------------------------ #
    #  Mouse and keyboard
    # ------------------------------------------------------------------ #
    def _on_click(self, window, button, action, mods) -> None:
        x, y = glfw.get_cursor_pos(window)
        if action != glfw.PRESS:
            self.mouse = None
            return
        for (left, top, w, h), spec in zip(self._button_rects(*glfw.get_framebuffer_size(window)), self.buttons):
            if left <= x <= left + w and top <= y <= top + h:
                self.pending.append(spec[-1])
                return
        self.mouse = button, x, y

    def _on_move(self, window, x, y) -> None:
        if self.mouse is None:
            return
        button, x0, y0 = self.mouse
        self.mouse, self.free_camera = (button, x, y), True
        move = mujoco.mjtMouse.mjMOUSE_ROTATE_V if button == glfw.MOUSE_BUTTON_LEFT else mujoco.mjtMouse.mjMOUSE_MOVE_H
        height = glfw.get_framebuffer_size(window)[1]
        mujoco.mjv_moveCamera(self.sim.world.model, move, (x - x0) / height, (y - y0) / height,
                              self.director.camera)

    def _on_scroll(self, window, dx, dy) -> None:
        self.free_camera = True
        mujoco.mjv_moveCamera(self.sim.world.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * dy,
                              self.director.camera)

    def _on_key(self, window, key, scancode, action, mods) -> None:
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
            self._sync_clock()
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        for spec in self.buttons:
            if key == ord(spec[0]):
                self.pending.append(spec[-1])

    # ------------------------------------------------------------------ #
    #  Drawing
    # ------------------------------------------------------------------ #
    def _bar_image(self, width: int, height: int):
        key = (width, height, self.speed, self.sensors, self.free_camera, self.paused, self.sim.policy,
               self.sim.config.auto_requests)
        if getattr(self, "_bar_key", None) == key:
            return self._bar
        k = SMOOTH
        image, draw = canvas(width, BAR)
        draw.rectangle((0, 0, width * k, BAR * k), fill=(*NIGHT, 235))
        for (left, top, w, h), (shortcut, text, kind, object_id, color, _) in zip(self._button_rects(width, height),
                                                                                  self.buttons):
            top -= height - BAR
            learned = hasattr(self.sim.policy, "values")
            active = {"Sensores": self.sensors, "Cámara": self.free_camera, "Cerebro": learned,
                      "Rutina": self.sim.config.auto_requests}.get(text, False)
            fill = (35, 140, 150) if active else (48, 56, 70) if color == NIGHT else color
            ink = INK if kind == "help" else WHITE
            draw.rounded_rectangle((left * k, top * k, (left + w) * k, (top + h) * k), 14 * k, fill=fill)
            center = (left + w / 2) * k
            if kind == "speed":
                label = "PAUSA" if self.paused else f"x{self.speed}"
                draw.text((center, (top + 27) * k), label, font=font(24), anchor="mm", fill=WHITE)
            elif text == "Cerebro":
                draw.text((center, (top + 27) * k), "DQN" if learned else "Reglas", font=font(20), anchor="mm", fill=WHITE)
            elif kind == "idle":
                symbol = {"¡Todo!": "✱", "Rutina": "↻", "Se mueve": "→", "Otra casa": "⌂", "Sensores": "◎", "Cámara": "◉"}[text]
                draw.text((center, (top + 25) * k), symbol, font=_symbols(28), anchor="mm", fill=WHITE)
            else:
                draw_icon(draw, kind, object_id, center, (top + 27) * k, 20 * k, fill)
            draw.text((center, (top + 60) * k), text, font=font(16), anchor="mm", fill=ink)
            draw.text(((left + 8) * k, (top + 5) * k), shortcut, font=font(12), fill=ink)
        self._bar_key, self._bar = key, finish(image)
        return self._bar

    def _blit(self, image, x: int, y: int, height: int) -> None:
        from OpenGL import GL
        GL.glWindowPos2i(int(x), int(height - y - image.height))
        pixels = np.asarray(image)[::-1]
        GL.glDrawPixels(image.width, image.height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels.tobytes())

    def draw(self) -> None:
        from OpenGL import GL
        sim, now = self.sim, time.perf_counter()
        dt, self.last_frame = min(now - self.last_frame, 0.2), now
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:          # minimised
            glfw.poll_events()
            return
        camera = self.director.camera if self.free_camera else self.director.update(dt * min(self.speed, 2))
        self.options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = int(self.sensors)
        mujoco.mjv_updateScene(sim.world.model, sim.world.data, self.options, None, camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        add_props(self.scene, sim, self.caregiver, soft_shadows=not self.shadows)
        view = mujoco.MjrRect(0, BAR, width, height - BAR)
        mujoco.mjr_render(view, self.scene, self.context)

        for flag in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_TEXTURE_2D, GL.GL_CULL_FACE):
            GL.glDisable(flag)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glViewport(0, 0, width, height)
        if sim.emergency:
            t, (r, g, b, a) = emergency_frame((width, height), time.perf_counter())
            for rect in ((0, BAR, width, t), (0, height - t, width, t), (0, BAR, t, height), (width - t, BAR, t, height)):
                mujoco.mjr_rectangle(mujoco.MjrRect(*rect), r / 255, g / 255, b / 255, a / 255)
            GL.glEnable(GL.GL_BLEND)       # mjr_rectangle switches it off
        size = width, height - BAR
        project = projector(self.scene, sim.world.model.vis.global_.fovy, size)
        for picture, x, y in overlays(sim, project, size):
            self._blit(picture, x, y, height)
        self._blit(self._bar_image(width, height), 0, height - BAR, height)
        glfw.swap_buffers(self.window)
        glfw.poll_events()
        self.draw_s += 0.1 * (time.perf_counter() - now - self.draw_s)

    def picture(self):
        """What the window shows now, as an image (for checks)."""
        from PIL import Image
        width, height = glfw.get_framebuffer_size(self.window)
        pixels = np.zeros((height, width, 3), np.uint8)
        self.draw()
        self.draw()                  # after the swap, the buffer that is read holds the previous picture
        mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0, 0, width, height), self.context)
        return Image.fromarray(pixels[::-1])

    # ------------------------------------------------------------------ #
    #  Main loop
    # ------------------------------------------------------------------ #
    def _sync_clock(self) -> None:
        self.clock = time.perf_counter(), self.sim.time

    def _on_step(self) -> None:
        """After every physics step: keep the pace and draw when a frame is due."""
        if self.sim.world._step_count % 5:
            return
        wall, simulated = self.clock
        due = wall + (self.sim.time - simulated) / self.speed
        now = time.perf_counter()
        # Leave time for the simulation: at most about half of it goes into drawing when it falls behind.
        if now - self.last_frame >= (FRAME_S if now <= due else max(FRAME_S, 2.0 * self.draw_s)):
            self.draw()
        if due > now:
            time.sleep(min(due - now, 0.05))
        elif now - due > 0.3:            # the laptop cannot keep up: do not try to catch up in a rush
            self._sync_clock()

    def run(self, seconds: float | None = None) -> None:
        """seconds: close by itself after this real time (for checks)."""
        end = np.inf if seconds is None else time.perf_counter() + seconds
        try:
            while not glfw.window_should_close(self.window) and time.perf_counter() < end:
                while self.pending:
                    self.pending.pop(0)()
                if self.paused:
                    self.draw()
                    time.sleep(FRAME_S)
                else:
                    self.sim.tick(self._on_step)
        finally:
            self.close()

    def close(self) -> None:
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


def _symbols(size: int):
    """The usual font has no symbols; Windows has them in Segoe UI Symbol."""
    from PIL import ImageFont
    try:
        return ImageFont.truetype("seguisym.ttf", size * SMOOTH)
    except OSError:
        return font(size)

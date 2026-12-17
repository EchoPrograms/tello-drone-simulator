"""Shared mat illumination for the viewer and the downward camera model."""

import cv2 as cv
import numpy as np


class Room:
    def __init__(self, options):
        self.options = options
        # Map coordinates in metres. Grazing daylight projects four window panes.
        y, x = np.mgrid[1.5:-1.5:600j, -1.5:1.5:600j].astype(np.float32)
        u = x + 0.36 * y - 0.53
        v = y - 0.16 * x - 0.12

        def soft_edge(d, width=0.025):
            return 0.5 + 0.5 * np.tanh(d / width)

        panes = (
            soft_edge(0.82 - abs(u))
            * soft_edge(1.04 - abs(v))
            * soft_edge(abs(u) - 0.035, 0.015)
            * soft_edge(abs(v) - 0.036, 0.016)
        )
        ceiling = sum(
            np.exp(-((x - cx) ** 2 / 0.98 + (y - cy) ** 2 / 0.72))
            for cx, cy in ((-0.85, 0.60), (0.6, -0.68))
        )
        self.overhead = options["overhead"] / 100
        self.window = options["window"] / 100
        self.light = (
            0.20
            + self.overhead * (0.34 + 0.49 * ceiling)
            + self.window * (0.11 * (x + 1.5) + 0.58 * panes)
        )
        glint = np.exp(-((u - 0.32) ** 2 / 0.064 + (v + 0.32) ** 2 / 0.18))
        self.glare = (options["glare"] / 100) * (
            self.window * glint * panes + self.overhead * 0.26 * ceiling**6
        )

    def illuminate(self, image):
        size = image.shape[1], image.shape[0]
        light = cv.resize(self.light, size)
        glare = cv.resize(self.glare, size)
        return cv.add(cv.multiply(image, light, dtype=cv.CV_32F), glare * 255)

    def apply_view(self, model, mat, texture, png):
        # Use the original 4096 px print for close-ups. Avoid accumulating
        # lighting changes by always starting from the unlit artwork.
        if mat == "Original":
            source = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_GRAYSCALE)
        else:
            source = texture
        tex_id = model.texture("print").id
        width, height = int(model.tex_width[tex_id]), int(model.tex_height[tex_id])
        start = int(model.tex_adr[tex_id])
        pixels = model.tex_data[start : start + width * height * 3].reshape(
            height, width, 3
        )
        # Render in strips to avoid several full-size floating point images.
        for top in range(0, height, 256):
            bottom = min(top + 256, height)

            def strip(image):
                scale = image.shape[0] / height
                transform = np.array(
                    [
                        [scale, 0, (scale - 1) * 0.5],
                        [0, scale, scale * (top + 0.5) - 0.5],
                    ]
                )
                return cv.warpAffine(
                    image,
                    transform,
                    (width, bottom - top),
                    flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                    borderMode=cv.BORDER_REPLICATE,
                )

            base = strip(source)
            light = strip(self.light)
            glint = strip(self.glare)
            if mat == "Original":
                # Preserve detail in bright areas by compressing highlights.
                light = np.minimum(light, 1.0) + 0.28 * np.maximum(light - 1, 0)
                tint = (1.0, 1.0, 1.0)
            else:
                tint = (0.86, 0.96, 1.1)
            gray = base * light + glint * 255
            for channel, gain in enumerate(tint):
                pixels[top:bottom, :, channel] = cv.convertScaleAbs(gray, alpha=gain)
        model.light_diffuse[0] = np.array([0.50, 0.52, 0.55]) * self.overhead
        model.light_diffuse[1] = np.array([0.56, 0.49, 0.38]) * self.window
        model.light_specular[:2] = model.light_diffuse[:2] * 0.45
        return tex_id

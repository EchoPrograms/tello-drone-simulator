"""Orbit the guest's registered LiDAR returns and latest registered LiDAR scan."""

import math

import cv2
import numpy as np
from PySide6 import QtCore as Q, QtGui as G, QtWidgets as W


class Cloud(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(90, 60)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.setAccessibleName("3D LiDAR point cloud")
        self.setFocusPolicy(Q.Qt.StrongFocus)
        self.setCursor(Q.Qt.OpenHandCursor)
        self.limit = 2.
        self.clear()

    def clear(self):
        self.points = self.scan = np.empty((0, 3), np.float32)
        self.stamp = self.skip_stamp = None
        self.reset()

    def reset(self):
        self.azimuth, self.elevation = -.55, .75
        self.pan = np.zeros(2)
        self.zoom = 1.
        self.drag = None
        self.update()

    def read(self, directory, running):
        path = directory / "world.npz"
        stamp = path.stat().st_mtime_ns if path.exists() else None
        if stamp != self.stamp:
            if stamp is None or stamp == self.skip_stamp:
                self.points = np.empty((0,3), np.float32)
            else:
                with np.load(path, allow_pickle=False) as world:
                    key = "preview_xyz" if "preview_xyz" in world.files else "points_xyz"
                    xyz = world[key].astype("f", copy=False)
                    if xyz.ndim != 2 or xyz.shape[1] != 3:
                        raise ValueError("Expected XYZ returns")
                    xyz = xyz[np.isfinite(xyz).all(axis=1)]
                # At each screen pixel, the highest point is closest when
                # viewing from above. Keep sorted order through projection.
                self.points = xyz[xyz[:,2].argsort(kind="stable")]
            self.stamp = stamp
        self.scan = np.empty((0,3), np.float32)
        if running or not len(self.points):
            with np.load(directory / "diagnostics.npz", allow_pickle=False) as packet:
                scan = packet["registered"]
                if scan.ndim != 2 or scan.shape[1] != 3:
                    raise ValueError("Expected registered XYZ returns")
                self.scan = scan[np.isfinite(scan).all(axis=1)]
        self.update()
        return len(self.points) + len(self.scan)

    def paintEvent(self, event):
        w,h = self.width(), self.height()
        painter = G.QPainter(self)
        painter.fillRect(self.rect(), G.QColor("#12171c"))
        cloud = self.points if len(self.points) else self.scan
        if not len(cloud):
            painter.end()
            return
        lo, hi = cloud.min(0), cloud.max(0)
        center = (lo+hi)*.5
        center[2] = min(center[2], self.limit/2)
        c,s = math.cos(self.azimuth), math.sin(self.azimuth)
        ca,sa = math.cos(self.elevation), math.sin(self.elevation)
        axes = np.array([[c,-s*sa],[-s,-c*sa],[0,-ca]], np.float32)
        span = (hi-lo) @ abs(axes)
        scale = .92*self.zoom*min(w/max(1.,span[0]), h/max(1.,span[1]))
        offset = np.array([w/2,h/2])+self.pan
        canvas = np.full((h,w,3), (18,23,28), np.uint8)
        for data, live in ((self.points,False),(self.scan,True)):
            pts = data[data[:,2] <= self.limit]
            if not len(pts):
                continue
            xy = cv2.transform(pts.reshape(-1,1,3), (axes.T*scale)).reshape(-1,2)
            x,y = np.rint(xy + offset - center @ (axes*scale)).astype(np.int32).T
            keep = (x>=0)&(x<w-1)&(y>=0)&(y<h-1)
            x,y = x[keep],y[keep]
            if live:
                colors = (243,244,229)
            else:
                colors = HEIGHT[np.clip(np.rint(pts[keep,2]*100),0,300).astype(int)]
            canvas[y,x] = colors
            if scale > 16:
                canvas[y+1,x] = canvas[y,x+1] = canvas[y+1,x+1] = colors
        image = G.QImage(canvas.data,w,h,3*w,G.QImage.Format_RGB888)
        painter.drawImage(0,0,image)
        painter.setPen(G.QPen(G.QColor("#e0e6ea"), 2))
        length = 1 if scale<.22*w else .25
        painter.drawLine(14,h-16,14+round(scale*length),h-16)
        painter.drawText(22+round(scale*length),h-12,f"{length} m")
        for j in range(101):
            painter.fillRect(w-67,14+100-j,7,1,G.QColor(*HEIGHT[round(j*self.limit)]))
        painter.drawText(w-54,24,f"{self.limit:g} m")
        painter.drawText(w-54,114,"0 m")
        painter.end()

    def mousePressEvent(self, e):
        self.drag = e.position()
        self.setCursor(Q.Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self.drag = None
        self.setCursor(Q.Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        delta = e.position() - self.drag
        self.drag = e.position()
        if e.buttons() & Q.Qt.LeftButton:
            self.azimuth += delta.x()*.008
            self.elevation = np.clip(self.elevation+delta.y()*.008, .04, math.pi/2)
        else:
            self.pan += (delta.x(),delta.y())
        self.update()

    def wheelEvent(self, e):
        factor = 1.15**np.clip(e.angleDelta().y()/120,-5,5)
        zoom = np.clip(self.zoom*factor,.25,12.)
        pos = np.array([e.position().x()-self.width()/2,e.position().y()-self.height()/2])
        self.pan = pos + (self.pan-pos)*(zoom/self.zoom)
        self.zoom = zoom
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset()

    def keyPressEvent(self, e):
        if e.key() == Q.Qt.Key_Home:
            self.reset()
        elif e.key() in (Q.Qt.Key_Left, Q.Qt.Key_Right):
            self.azimuth += .1 if e.key()==Q.Qt.Key_Right else -.1
        elif e.key() in (Q.Qt.Key_Up, Q.Qt.Key_Down):
            self.elevation = np.clip(self.elevation+(.1 if e.key()==Q.Qt.Key_Up else -.1),.04,math.pi/2)
        elif e.key() in (Q.Qt.Key_Plus, Q.Qt.Key_Equal, Q.Qt.Key_Minus):
            self.zoom = np.clip(self.zoom*(.85 if e.key()==Q.Qt.Key_Minus else 1.18),.25,12.)
        else:
            return super().keyPressEvent(e)
        self.update()


# Low-contrast floor, then blue through gold for furniture and walls.
HEIGHT = np.stack([np.interp(np.arange(301), [0,10,70,160,300], channel)
                   for channel in zip((73,90,109),(80,151,198),(100,204,198),
                                      (240,202,119),(243,132,88))],axis=1).astype(np.uint8)

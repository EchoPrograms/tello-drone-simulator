"""Read SDK2 and ROS PointCloud2 without assuming a packed XYZ layout."""
import numpy as np

# L2 sensor to trunk, nominal 45 degree downward installation.
HEAD = np.array([[2**-.5,0,2**-.5],[0,-1,0],[2**-.5,0,-2**-.5]])
TYPES = ("", "i1","u1","i2","u2","i4","u4","f4","f8")


def decode(msg):
    endian = ">" if msg.is_bigendian else "<"
    fields = {f.name: (endian + TYPES[f.datatype], f.offset)
              for f in msg.fields if 1 <= f.datatype < len(TYPES)}
    if not all(k in fields for k in "xyz"):
        raise ValueError("Cloud has no XYZ coordinates")
    step = msg.point_step
    if step <= 0:
        raise ValueError("Invalid point stride")
    width = getattr(msg, "width", len(msg.data)//step)
    height = getattr(msg, "height", 1)
    stride = getattr(msg, "row_step", step*width)
    if not width or not height or stride < step*width or len(msg.data) != stride*height:
        raise ValueError("Invalid PointCloud2 row size")
    dtype = np.dtype(dict(names=list(fields), formats=[v[0] for v in fields.values()],
                          offsets=[v[1] for v in fields.values()], itemsize=step))
    a = np.ndarray((height,width), dtype, buffer=bytes(msg.data), strides=(stride,step)).ravel()
    xyz = np.column_stack([a[k] for k in "xyz"]).astype(float)
    time = a["time"].astype(float) if "time" in fields else np.zeros(len(a))
    good = np.isfinite(xyz).all(axis=1) & np.isfinite(time) & (time >= 0) & (time < .4)
    if not good.any():
        raise ValueError("No valid points")
    return xyz[good], time[good]


def deskew(points, offsets, history, stamp, mount):
    """Transform returns to the last body pose using timestamped inertial/leg odometry."""
    from world_model import rotation
    end = stamp + offsets.max()
    ts = np.array([p[0] for p in history])
    poses = np.array([np.r_[p[1],p[2]] for p in history])
    poses[:, 3:] = np.unwrap(poses[:, 3:], axis=0)
    def at(t):
        row = np.array([np.interp(t, ts, col) for col in poses.T])
        return row[:3], row[3:]
    pos, angles = at(end)
    if not offsets.any() or len(history) < 2:
        return pos, angles, points
    out = np.empty_like(points)
    basis = rotation(angles)
    bins = (offsets/.008).astype(int)
    for b in np.unique(bins):
        ids = bins == b
        x, r = at(stamp + (b+.5)*.008)
        out[ids] = ((points[ids]+mount) @ rotation(r).T + x-pos) @ basis - mount
    return pos, angles, out

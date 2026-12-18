# Go2 simulation invariants

Prefer Unitree's SDK2 types, clients and MuJoCo model. Keep the hardware interface isolated in the guest. Describe omissions and compare against actual telemetry before making transfer claims.

After initialization or explicit reset, control the free base only through the 12 torque-limited motor actuators and genuine contacts. Never stabilize a demo with a supporting force, pose write, weld, altered gravity, hidden landing surface, or suppression of a failed contact. Test physical support and recovery. Preserve collision, sensor and control rates when optimizing.

Distinguish simulated sensor observations, external motion capture and ground truth. Label the source of each, including SDK fields. Document model assumptions and versions in the operator guide.

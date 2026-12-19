FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
COPY ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list && \
    apt-get -o Acquire::https::Verify-Peer=true update && \
    apt-get install -y --no-install-recommends openssh-server socat python3 python3-pip python-is-python3 python3-numpy python3-opencv ca-certificates git build-essential cmake iproute2 && \
    rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* && mkdir -p /run/sshd && useradd -m -s /bin/bash unitree
RUN pip install --no-cache-dir 'cyclonedds==0.10.2'
COPY unitree_sdk2_python /opt/unitree_sdk2_python
RUN pip install --no-deps /opt/unitree_sdk2_python
# The Python package omits the native CRC helper. Keep the vendor copy intact.
RUN cp -r /opt/unitree_sdk2_python/unitree_sdk2py/utils/lib /usr/local/lib/python3.10/dist-packages/unitree_sdk2py/utils/ && python -c 'from unitree_sdk2py.utils.crc import CRC; CRC()'
COPY unitree_sdk2 /opt/unitree_sdk2
RUN cmake -S /opt/unitree_sdk2 -B /tmp/cpp -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics && \
    cmake --install /tmp/cpp && echo /opt/unitree_robotics/lib >/etc/ld.so.conf.d/unitree.conf && ldconfig && rm -rf /tmp/cpp
RUN for app in go2_video_client go2_sport_client go2_stand_example; do \
    g++ -std=c++17 -O2 -I/opt/unitree_robotics/include/ddscxx -I/opt/unitree_robotics/include /opt/unitree_sdk2/example/go2/$app.cpp \
    -L/opt/unitree_robotics/lib -lunitree_sdk2 -lddscxx -lddsc -pthread -o /usr/local/bin/$app || exit 1; done

# Direct registration bindings and Pose2 graph solver. Use Ubuntu NumPy/OpenCV.
RUN pip install --no-cache-dir --no-deps 'kiss-icp==1.2.3' 'gtsam==4.2' && \
    python -c 'import gtsam; from kiss_icp.pybind import kiss_icp_pybind'

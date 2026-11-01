FROM ros:jazzy-ros-base-noble
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-venv \
    ros-jazzy-demo-nodes-cpp \
    ros-jazzy-turtlebot3-gazebo \
    libegl1 libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py robot_tools.py /app/
COPY simulation.launch.py .

CMD ["python", "main.py", "Liste les topics ROS2 en utilisant un outil. /no_think"]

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
COPY tests /app/tests

CMD ["python", "main.py", "Utilise get_robot_position pour donner la position du robot. /no_think"]

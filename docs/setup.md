# Setup and first run

[Overview](../README.md) · [Interface reference](interfaces.md) · [Troubleshooting](testing.md)

These steps reconstruct the project environment from development notes and the published scripts. The dependency versions were not frozen. The sequence still needs a clean installation test on the Pi.

## 1. Prepare the host

Use Ubuntu 24.04 with a graphical desktop and [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). The original target was a Raspberry Pi 5. Install a compatible Orbbec ROS 2 driver for the **Astra Mini S** separately. The project used a driver providing `orbbec_camera/astra.launch.py`. Its exact revision was not recorded.

With the ROS apt repository configured, run the following in Bash.

```bash
sudo apt update
sudo apt install git python3-venv ros-jazzy-cv-bridge ros-jazzy-rqt-image-view
git clone https://github.com/buibob120404/object-tracking-robot.git
cd object-tracking-robot
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'numpy<2' ultralytics opencv-python pyserial lap
python -m pip check
python -c 'import rclpy, cv_bridge, cv2, numpy, ultralytics, serial, lap, sensor_msgs, std_msgs'
```

The system interpreter and shared site packages let the environment use the ROS binary packages. The NumPy constraint is a compatibility precaution for binary extensions. Preserve a working environment if one already exists. Use a GUI-enabled OpenCV build for target selection.

Place the trusted YOLOv8n weights in the repository root as `yolov8n.pt`. The script uses a relative filename and the Ultralytics tracker configuration `bytetrack.yaml`.

## 2. Start the camera in terminal A

Source ROS in each terminal. If the driver was built from source, also source its workspace. The development notes use the following workspace path. Adjust it to match your installation.

```bash
source /opt/ros/jazzy/setup.bash
if [ -f ~/ws_ros2_camera/install/setup.bash ]; then
  source ~/ws_ros2_camera/install/setup.bash
fi
ros2 pkg prefix orbbec_camera
ros2 launch orbbec_camera astra.launch.py --show-args
```

Check that the driver exposes these arguments before starting the stream.

```bash
ros2 launch orbbec_camera astra.launch.py \
  color_width:=640 color_height:=480 color_fps:=30 color_format:=RGB888 \
  depth_width:=640 depth_height:=480 depth_fps:=30
```

The requested 30 FPS applies to each camera stream. Measure tracking throughput separately.

## 3. Run vision only in terminal B

Keep the motor supply disconnected. Start in the cloned repository root.

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
ros2 topic list
test -s yolov8n.pt && python src/yolo_astra_lock_node/yolo_astra_lock_node_v26_kalman.py
```

Confirm that the [two image topics](interfaces.md) are available. Use the left mouse button to select a target or drag a region in the image window. Press **c** to clear the selection, **r** to change rotation mode and **q** or **Esc** to quit vision.

In a separate terminal, inspect the output before and after selecting a target.

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo /target_tracking --once
ros2 topic hz /target_tracking
```

Stop the rate monitor with Ctrl+C. Check the [test procedure](testing.md) before continuing.

## 4. Connect the controller in terminal C

This step can send wheel commands. Keep drive power isolated for the first serial check. Confirm the matching ESP32 firmware, serial device, wheel direction and encoder configuration on the bench. Keep an independent motor power cutoff within reach. Do not assume that closing the vision window disables the drive.

From the repository root, with the ESP32 connected over USB, identify the correct port and replace the example if needed.

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
ls -l /dev/serial/by-id/
python src/control_uart_node/control_uart_node.py --ros-args -p serial_port:=/dev/ttyUSB0
```

Use the [UART reference](interfaces.md) to check feedback. Firmware build and flashing depend on the board and project configuration. Verify those against the [ESP32 files](../src/esp32/) before flashing.

## Original workspace versus this repository

The earlier workspace used `colcon build --symlink-install`, then `source install/setup.bash` and `ros2 run my_robot_controller yolo_tracker_node`. That command requires the original package metadata and console entry point. The published Python files have their own main functions, so the steps above invoke them directly. Building the source snapshot alone will not recreate the driver or original package.

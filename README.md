# Autonomous target-following robot

**Control and Automation Engineering · Nong Lam University, Ho Chi Minh City · 2026**

<p align="center">
  <img src="docs/images/robot-front.jpg" width="60%" alt="Autonomous target-following robot">
</p>

This two-wheel robot follows a selected person indoors. An Orbbec Astra Mini S supplies color and depth images. A Raspberry Pi 5 estimates where the target is and how far it is from the camera. An ESP32 drives the wheels and reports encoder counts.

[Setup and first run](docs/setup.md) · [ROS 2 and UART interfaces](docs/interfaces.md) · [Testing and troubleshooting](docs/testing.md)

## How it works
![System architecture](docs/images/system-architecture.png)
```mermaid
flowchart TD
    A["Astra Mini S"] -->|RGB and depth| B["YOLOv8n and ByteTrack"]
    B --> C["Target lock and depth estimation"]
    C -->|/target_tracking| D["ROS 2 motion controller"]
    A -->|Camera intrinsics| D
    D -->|CMD| E["ESP32"]
    E --> F["Differential drive"]
    F -->|Wheel encoders| E
    E -->|ENC| D
```

The vision node publishes the target's offset from the image center and its depth. The controller uses those observations to plan wheel motion and monitors encoder pulses over UART. Keeping perception and control in separate processes makes it possible to inspect tracking with the motors disconnected.

## Source map

| Component | What to look for |
| --- | --- |
| [Vision and target lock](src/yolo_astra_lock_node/yolo_astra_lock_node_v26_kalman.py) | RGB-D input, person tracking, manual region selection and target state |
| [Motion control and UART](src/control_uart_node/control_uart_node.py) | Encoder pulse targets, wheel commands and timeout checks |
| [ESP32 firmware](src/esp32/) | Low-level drive control and encoder reporting |

## Target detection and tracking

![Target tracking](docs/images/target-tracking.png)

Target locking and distance estimation using
YOLOv8, ByteTrack and RGB-D camera data.

## Indoor trials

The graduation thesis reports **81.8%–93.3% target retention** across indoor movement scenarios. The trials included straight motion, changes of direction and changes in distance. This range describes how consistently the system kept the selected target. It does not measure detector accuracy or frame rate.

Depth noise, occlusion and processing latency can interrupt tracking. The prototype was evaluated in controlled indoor conditions. It does not provide general obstacle avoidance or autonomous route planning.

## Project roles

Bui Bob developed the high-level ROS 2 software, including perception, target tracking and optimization on the Raspberry Pi. Cao Van Than handled hardware and contributed to the ESP32 firmware.

## Running the snapshot

This repository contains the application source from the project. The camera driver, trained weights and original ROS workspace are separate dependencies. Start with the [camera and vision checks](docs/setup.md) before connecting the drive controller.

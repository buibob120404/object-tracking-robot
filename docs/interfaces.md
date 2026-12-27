# ROS 2 and UART interfaces

[Overview](../README.md) · [Setup](setup.md) · [Bench checks](testing.md)

## ROS graph

![ROS 2 architecture](images/ros2-architecture.png)

| Topic | Type | Consumer |
| --- | --- | --- |
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | `yolo_astra_lock_node` |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | `yolo_astra_lock_node` |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | `control_z_node` for horizontal focal length |
| `/target_tracking` | `std_msgs/msg/Float32MultiArray` | `control_z_node` receives observations from `yolo_astra_lock_node` |

The file [control_uart_node.py](../src/control_uart_node/control_uart_node.py) registers the ROS name **control_z_node**. Use that name when inspecting parameters.

## Target observation

The [vision publisher](../src/yolo_astra_lock_node/yolo_astra_lock_node_v26_kalman.py) uses a fixed array order. If you change it, update the controller indices in the same revision.

| Index | Field | Interpretation |
| --- | --- | --- |
| 0 | locked | Target lock flag |
| 1 | error_x | Horizontal image offset in pixels |
| 2 | error_y | Vertical image offset in pixels |
| 3 | depth_mm | Target range in millimeters |
| 4 | lost_count | Lost-target counter |
| 5 | mode_id | 0 none, 1 person, 2 object |

Check lock and depth together. A stream of messages alone does not establish a valid range measurement.

## Serial link

The default device is `/dev/ttyUSB0` at **115200 baud**. The Pi writes newline-terminated commands.

| Direction | Line format | Meaning |
| --- | --- | --- |
| Pi to ESP32 | `CMD,left,right` | Left and right wheel commands in controller units |
| ESP32 to Pi | `ENC,left,right` | Left and right encoder counts |

![UART command and encoder feedback](images/uart-feedback.png)

*Actual CMD and ENC data captured during system testing.*

The default tracking and encoder timeouts are 0.50 s and 0.25 s. The command heartbeat interval is 0.06 s. The controller assumes 225 encoder pulses per revolution. Check these defaults against the running system before interpreting wheel travel.

```bash
ros2 node info /control_z_node
ros2 param get /control_z_node tracking_timeout_s
ros2 param get /control_z_node encoder_timeout_s
ros2 param get /control_z_node encoder_pulses_per_rev
```

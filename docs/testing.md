# Testing and troubleshooting

[Overview](../README.md) · [Setup](setup.md) · [Interfaces](interfaces.md)

Run these checks in order. Keep the motor supply disconnected while inspecting perception and serial traffic. Use a ROS-sourced terminal for each rate measurement and stop it with Ctrl+C before switching topics.

## 1. Inspect camera input

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic list -t
ros2 topic hz /camera/color/image_raw
ros2 topic hz /camera/depth/image_raw
ros2 run rqt_image_view rqt_image_view
```

Inspect each stream in the viewer. If either is missing, check the driver launch output, USB connection and namespace. If both streams work but the target depth looks implausible, compare the selected area across the two images and check depth units and alignment.

## 2. Separate detection from tracking

```bash
ros2 node info /yolo_astra_lock_node
ros2 topic info /target_tracking --verbose
ros2 topic echo /target_tracking
```

Select one person. Move the target left and right and observe the horizontal error. Move closer and farther and check that depth changes in the expected direction. Cover the target briefly and examine the lock flag and loss counter. Clear the selection and check that the old target is no longer active.

Measure output with `ros2 topic hz /target_tracking`. This gives the message rate. Measure inference latency separately if you need model performance.

## 3. Verify serial feedback

Confirm that the intended USB adapter belongs to the ESP32. Check port permissions and close any competing serial monitor. With the drive isolated and logic powered, observe the controller logs and verify that turning each wheel by hand changes the corresponding encoder channel. Check timeout behavior with commands monitored and the drive disconnected. Stop testing if stale feedback or a lost target can leave a drive command active.

## 4. Record repeatable results

For each indoor trial record the target distance, movement, trial duration, retention criterion, number of attempts and number retained. Keep raw observations with the software revision and camera settings. Compare runs only when the criterion and conditions match.

| Symptom | First check |
| --- | --- |
| ROS imports fail | Source Jazzy, then activate the system-site-packages environment. |
| Camera works but no detection | Check the working directory, weights, tracker dependencies and display session. |
| Output rate drops | Compare both input rates with tracking output. Inspect CPU and RAM with `top` and `free -h`. |
| No controller under the expected filename | Look for `/control_z_node` in `ros2 node list`. |
| Storage or recording issues | Check `lsblk` and `df -h`. |

## Earlier development tests

The first prototype sent MJPEG from a Pi camera over UDP to a local receiver. Its topics were `/video_frames` and `/tracking_frames`. One development run measured about 3.3 Hz on each, with individual inference times around 70–100 ms. These observations belong to the earlier pipeline only.

For the Astra version, start the Orbbec driver directly. The UDP sender, `vision_node` and the original development container are unnecessary for the direct-script procedure.

#!/usr/bin/env python3

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Teleoperation script for controlling Trossen X250 arm using SO101 Leader arm.

Example usage:
    python x250_so101_teleoperate.py \
        --x250-port /dev/tty.usbserial-FTA9DQBQ  \
        --so101-port /dev/tty.usbmodem5A7A0187011 

The script maps the SO101 leader (6 motors) to the X250 follower (7 motors).
By default, the 7th motor on the X250 will mirror the gripper motion.
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

# LeRobot imports
from lerobot.cameras import CameraConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.dynamixel import DynamixelMotorsBus, OperatingMode
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Motor Mapping Function
# ============================================================================

def map_so101_to_x250_action(leader_action: dict[str, float], mirror_gripper_to_tool: bool = True) -> dict[str, float]:
    """
    Map SO101 leader action (6 motors) to X250 follower action (7 motors).
    
    SO101 has: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
    X250 has: base, shoulder_1, shoulder_2, elbow, wrist, gripper, tool
    
    Key mapping:
    - SO101 shoulder_pan → X250 base (base rotation - INVERTED)
    - SO101 shoulder_lift → X250 shoulder_1 AND shoulder_2 (both shoulder servos move together)
    - SO101 elbow_flex → X250 elbow (INVERTED - opposite direction)
    - SO101 wrist_flex → X250 wrist (INVERTED - opposite direction)
    - SO101 gripper → X250 gripper (open/close)
    - SO101 wrist_roll → X250 tool (gripper rotation)
    
    Args:
        leader_action: Action dictionary from SO101 leader
        mirror_gripper_to_tool: Deprecated parameter (no longer used, kept for compatibility)
        
    Returns:
        Action dictionary for X250 follower
    """
    follower_action = {}
    
    # Base rotation: SO101 shoulder_pan → X250 base (INVERTED - moves opposite direction)
    if "shoulder_pan.pos" in leader_action:
        follower_action["base.pos"] = -leader_action["shoulder_pan.pos"]
    
    # Shoulder: SO101 shoulder_lift → X250 shoulder_1 AND shoulder_2
    # Both X250 shoulder servos move together to replicate SO101's single shoulder joint
    if "shoulder_lift.pos" in leader_action:
        shoulder_pos = leader_action["shoulder_lift.pos"]
        follower_action["shoulder_1.pos"] = shoulder_pos
        follower_action["shoulder_2.pos"] = shoulder_pos
    
    # Elbow: SO101 elbow_flex → X250 elbow (INVERTED - moves opposite direction)
    if "elbow_flex.pos" in leader_action:
        follower_action["elbow.pos"] = -leader_action["elbow_flex.pos"]
    
    # Wrist: SO101 wrist_flex → X250 wrist (INVERTED - moves opposite direction)
    if "wrist_flex.pos" in leader_action:
        follower_action["wrist.pos"] = -leader_action["wrist_flex.pos"]
    
    # Gripper: SO101 gripper → X250 gripper (open/close)
    if "gripper.pos" in leader_action:
        follower_action["gripper.pos"] = leader_action["gripper.pos"]
    
    # Tool (gripper rotation): SO101 wrist_roll → X250 tool
    # The X250's tool motor controls gripper rotation
    follower_action["tool.pos"] = leader_action.get("wrist_roll.pos", 0.0)
    
    return follower_action


# ============================================================================
# X250 Follower Robot Configuration and Implementation
# ============================================================================

@RobotConfig.register_subclass("x250_follower")
@dataclass
class X250FollowerConfig(RobotConfig):
    """Configuration for the Trossen X250 robot arm."""
    
    # Port to connect to the arm
    port: str
    
    # Baudrate for communication
    baudrate: int = 1000000
    
    # Disable torque when disconnecting
    disable_torque_on_disconnect: bool = True
    
    # Maximum relative target for safety
    max_relative_target: float | dict[str, float] | None = None
    
    # Cameras (optional)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    
    # Use degrees for motor normalization
    use_degrees: bool = False
    
    # Motor model for X250 (adjust based on your actual motors)
    # Can be a single string (all motors same) or dict with 'arm' and 'gripper' keys
    # Common models: "xl430-w250", "xm430-w350", "xl330-m077", "xl330-m288"
    # X250 typically uses XL430-W250 for arm joints and XL330-M077 for gripper/tool
    motor_model: str | dict[str, str] = field(default_factory=lambda: {"arm": "xl430-w250", "gripper": "xl330-m077"})
    
    # Motor IDs for each joint (X250 has base + 2 shoulder servos)
    motor_ids: dict[str, int] = field(default_factory=lambda: {
        "base": 1,          # Base rotation
        "shoulder_1": 2,    # First shoulder servo
        "shoulder_2": 3,    # Second shoulder servo
        "elbow": 4,         # Elbow joint
        "wrist": 5,         # Wrist joint
        "tool": 6,          # Tool/gripper rotation
        "gripper": 7,       # Gripper open/close
    })
    
    # Current limits (in mA) - adjust if motors stop under load
    arm_current_limit: int = 800      # Current limit for arm motors (0-1193 mA)
    gripper_current_limit: int = 600  # Current limit for gripper/tool (0-1193 mA)
    gripper_goal_current: int = 400   # Goal current for gripping force (0-1193 mA)


class X250Follower(Robot):
    """
    Trossen X250 Robot Arm - Custom implementation for LeRobot teleoperation.
    
    This robot uses Dynamixel motors and is compatible with the SO101 leader arm
    for teleoperation.
    """
    
    config_class = X250FollowerConfig
    name = "x250_follower"
    
    def __init__(self, config: X250FollowerConfig):
        super().__init__(config)
        self.config = config
        
        # Set up normalization mode
        norm_mode_body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        
        # Initialize motor bus with all 7 motors
        # Note: X250 typically has mixed motors - XL430-W250 for arm, XL330-M077 for gripper/tool
        # Get motor model for arm joints (can be single string or dict)
        if isinstance(config.motor_model, dict):
            arm_model = config.motor_model.get("arm", "xl430-w250")
            gripper_model = config.motor_model.get("gripper", "xl330-m077")
        else:
            arm_model = config.motor_model
            gripper_model = config.motor_model
        
        self.bus = DynamixelMotorsBus(
            port=self.config.port,
            motors={
                "base": Motor(
                    config.motor_ids["base"], 
                    arm_model, 
                    norm_mode_body
                ),
                "shoulder_1": Motor(
                    config.motor_ids["shoulder_1"], 
                    arm_model, 
                    norm_mode_body
                ),
                "shoulder_2": Motor(
                    config.motor_ids["shoulder_2"], 
                    arm_model, 
                    norm_mode_body
                ),
                "elbow": Motor(
                    config.motor_ids["elbow"], 
                    arm_model, 
                    norm_mode_body
                ),
                "wrist": Motor(
                    config.motor_ids["wrist"], 
                    arm_model, 
                    norm_mode_body
                ),
                "tool": Motor(
                    config.motor_ids["tool"], 
                    gripper_model, 
                    MotorNormMode.RANGE_0_100
                ),
                "gripper": Motor(
                    config.motor_ids["gripper"], 
                    gripper_model, 
                    MotorNormMode.RANGE_0_100
                ),
            },
            calibration=self.calibration,
        )
        
        self.cameras = make_cameras_from_configs(config.cameras)
    
    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}
    
    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) 
            for cam in self.cameras
        }
    
    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}
    
    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft
    
    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())
    
    def connect(self, calibrate: bool = True) -> None:
        """Connect to the X250 arm."""
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        
        self.bus.connect()
        
        if not self.is_calibrated and calibrate:
            logger.info(
                "Mismatch between calibration values in the motor and the calibration file "
                "or no calibration file found"
            )
            self.calibrate()
        
        for cam in self.cameras.values():
            cam.connect()
        
        self.configure()
        logger.info(f"{self} connected.")
    
    @property
    def is_calibrated(self) -> bool:
        return self.bus.is_calibrated
    
    def calibrate(self) -> None:
        """Calibrate the X250 arm."""
        self.bus.disable_torque()
        
        if self.calibration:
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, "
                f"or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info(f"Writing calibration file associated with the id {self.id} to the motors")
                self.bus.write_calibration(self.calibration)
                return
        
        logger.info(f"\nRunning calibration of {self}")
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.EXTENDED_POSITION.value)
        
        input(f"Move {self} to the middle of its range of motion and press ENTER....")
        homing_offsets = self.bus.set_half_turn_homings()
        
        print("✓ Homing offsets set for ALL motors (including base and wrist)")
        
        # Motors that can do full rotation (base and wrist typically)
        full_turn_motors = ["base", "wrist"]
        unknown_range_motors = [motor for motor in self.bus.motors if motor not in full_turn_motors]
        
        print(
            f"\nNow move joints {unknown_range_motors} sequentially through their entire "
            f"ranges of motion.\n({full_turn_motors} will be set to full range automatically)"
            "\nRecording positions. Press ENTER to stop..."
        )
        range_mins, range_maxes = self.bus.record_ranges_of_motion(unknown_range_motors)
        
        # Set full range for full-rotation motors
        print(f"\n✓ Setting {full_turn_motors} to full rotation range (0-4095)")
        for motor in full_turn_motors:
            range_mins[motor] = 0
            range_maxes[motor] = 4095
        
        self.calibration = {}
        for motor, m in self.bus.motors.items():
            self.calibration[motor] = MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=homing_offsets[motor],
                range_min=range_mins[motor],
                range_max=range_maxes[motor],
            )
        
        self.bus.write_calibration(self.calibration)
        self._save_calibration()
        
        # Show complete calibration summary
        print("\n" + "=" * 80)
        print("CALIBRATION COMPLETE - All Motors")
        print("=" * 80)
        for motor, calib in self.calibration.items():
            print(f"{motor:12} (ID {calib.id}): range [{calib.range_min:4} - {calib.range_max:4}], offset {calib.homing_offset:4}")
        print("=" * 80)
        
        logger.info(f"Calibration saved to {self.calibration_fpath}")
    
    def configure(self) -> None:
        """Configure motor settings."""
        with self.bus.torque_disabled():
            self.bus.configure_motors()
            
            # Use extended position mode for arm joints
            for motor in ["base", "shoulder_1", "shoulder_2", "elbow", "wrist"]:
                if motor in self.bus.motors:
                    self.bus.write("Operating_Mode", motor, OperatingMode.EXTENDED_POSITION.value)
                    # Set current limit to prevent stopping under load
                    # Range is 0-1193 for XL430 (in mA)
                    self.bus.write("Current_Limit", motor, self.config.arm_current_limit)
                    logger.info(f"Set {motor} current limit to {self.config.arm_current_limit}mA")
            
            # Use current-based position mode for tool (rotation) and gripper (open/close)
            for motor in ["tool", "gripper"]:
                if motor in self.bus.motors:
                    self.bus.write("Operating_Mode", motor, OperatingMode.CURRENT_POSITION.value)
                    # Set current limit FIRST (Goal_Current must be <= Current_Limit)
                    # Range is 0-1193 for XL330 (in mA)
                    self.bus.write("Current_Limit", motor, self.config.gripper_current_limit)
                    # Then set Goal Current for current-based position control
                    # Higher values = more force, but risk overheating if sustained
                    # Ensure goal_current doesn't exceed current_limit
                    goal_current = min(self.config.gripper_goal_current, self.config.gripper_current_limit)
                    self.bus.write("Goal_Current", motor, goal_current)
                    logger.info(f"Set {motor} current limit to {self.config.gripper_current_limit}mA, goal current to {goal_current}mA")
    
    def setup_motors(self) -> None:
        """Set up motor IDs (run this only once during initial setup)."""
        for motor in reversed(list(self.bus.motors.keys())):
            input(f"Connect the controller board to the '{motor}' motor only and press enter.")
            self.bus.setup_motor(motor)
            print(f"'{motor}' motor id set to {self.bus.motors[motor].id}")
    
    def get_observation(self) -> dict[str, Any]:
        """Get current state of the robot."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # Read arm position
        start = time.perf_counter()
        obs_dict = self.bus.sync_read("Present_Position")
        obs_dict = {f"{motor}.pos": val for motor, val in obs_dict.items()}
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")
        
        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")
        
        return obs_dict
    
    def check_and_clear_errors(self) -> bool:
        """
        Check for hardware errors and clear them if possible.
        Returns True if errors were found and cleared.
        """
        errors_found = False
        try:
            # Read hardware error status from all motors
            error_status = self.bus.sync_read("Hardware_Error_Status")
            
            for motor, error_code in error_status.items():
                if error_code != 0:
                    errors_found = True
                    logger.warning(f"Motor {motor} has hardware error: {error_code}")
                    
                    # Clear the error by rebooting the motor
                    try:
                        self.bus.write("Torque_Enable", motor, 0)  # Disable torque
                        time.sleep(0.1)
                        self.bus.write("Torque_Enable", motor, 1)  # Re-enable torque
                        logger.info(f"Cleared error on motor {motor}")
                    except Exception as e:
                        logger.error(f"Failed to clear error on motor {motor}: {e}")
        except Exception as e:
            logger.debug(f"Error checking hardware status: {e}")
        
        return errors_found
    
    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Send action command to the robot."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # Check if action contains SO101 motor names and map to X250 format if needed
        if "shoulder_pan.pos" in action:
            # Action is in SO101 format, need to map to X250
            action = map_so101_to_x250_action(action)
        
        goal_pos = {key.removesuffix(".pos"): val for key, val in action.items() if key.endswith(".pos")}
        
        # Cap goal position when too far away from present position
        if self.config.max_relative_target is not None:
            present_pos = self.bus.sync_read("Present_Position")
            goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in goal_pos.items()}
            goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
        
        # Send goal position to the arm
        self.bus.sync_write("Goal_Position", goal_pos)
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}
    
    def disconnect(self):
        """Disconnect from the robot."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        self.bus.disconnect(self.config.disable_torque_on_disconnect)
        for cam in self.cameras.values():
            cam.disconnect()
        
        logger.info(f"{self} disconnected.")


# ============================================================================
# Teleoperation Script
# ============================================================================

def teleoperate(
    x250_port: str,
    so101_port: str,
    fps: int = 30,
    use_visualization: bool = True,
    calibrate: bool = True,
    x250_id: str = "x250_follower",
    so101_id: str = "so101_leader",
    motor_model: str = '{"arm": "xl430-w250", "gripper": "xl330-m077"}',
    max_relative_target: float | None = None,
    arm_current_limit: int = 800,
    gripper_current_limit: int = 600,
    gripper_goal_current: int = 400,
):
    """
    Main teleoperation function.
    
    Args:
        x250_port: Serial port for X250 follower arm
        so101_port: Serial port for SO101 leader arm
        fps: Control loop frequency
        use_visualization: Whether to use Rerun visualization
        calibrate: Whether to calibrate on connection
        x250_id: ID for X250 robot (used for calibration files)
        so101_id: ID for SO101 leader (used for calibration files)
        motor_model: Dynamixel motor model for X250
        max_relative_target: Maximum relative position change for safety
        arm_current_limit: Current limit for arm motors (0-1193 mA)
        gripper_current_limit: Current limit for gripper/tool motors (0-1193 mA)
        gripper_goal_current: Goal current for gripping force (0-1193 mA)
    """
    # Parse motor model (handle both string and JSON dict)
    try:
        parsed_motor_model = json.loads(motor_model)
    except (json.JSONDecodeError, TypeError):
        # If it's not valid JSON, treat as single model string
        parsed_motor_model = motor_model
    
    logger.info("=" * 80)
    logger.info("X250 + SO101 Leader Teleoperation Script")
    logger.info("=" * 80)
    logger.info(f"X250 Follower Port: {x250_port}")
    logger.info(f"SO101 Leader Port: {so101_port}")
    logger.info(f"Control Frequency: {fps} Hz")
    logger.info(f"Motor Model: {parsed_motor_model}")
    logger.info("=" * 80)
    
    # Initialize X250 follower configuration
    follower_config = X250FollowerConfig(
        port=x250_port,
        id=x250_id,
        motor_model=parsed_motor_model,
        max_relative_target=max_relative_target,
        use_degrees=False,  # Use normalized values (-100 to 100 or 0 to 100)
        arm_current_limit=arm_current_limit,
        gripper_current_limit=gripper_current_limit,
        gripper_goal_current=gripper_goal_current,
    )
    
    # Initialize SO101 leader configuration
    leader_config = SO101LeaderConfig(
        port=so101_port,
        id=so101_id,
        use_degrees=False,  # Use normalized values to match follower
    )
    
    # Create robot and teleoperator instances
    logger.info("Creating robot instances...")
    follower = X250Follower(follower_config)
    leader = SO101Leader(leader_config)
    
    try:
        # Connect to devices
        logger.info("\nConnecting to X250 follower...")
        follower.connect(calibrate=calibrate)
        
        logger.info("\nConnecting to SO101 leader...")
        leader.connect(calibrate=calibrate)
        
        logger.info("\nBoth devices connected successfully!")
        
        # Initialize visualization if requested
        if use_visualization:
            logger.info("Initializing Rerun visualization...")
            init_rerun(session_name="x250_so101_teleop")
        
        # Teleoperation loop
        logger.info("\n" + "=" * 80)
        logger.info("Starting teleoperation loop...")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 80 + "\n")
        
        iteration = 0
        error_check_interval = fps * 2  # Check for errors every 2 seconds
        
        while True:
            t0 = time.perf_counter()
            
            try:
                # Periodically check for and clear hardware errors
                if iteration % error_check_interval == 0 and iteration > 0 and follower.check_and_clear_errors():
                    logger.info("Recovered from motor error - continuing operation")
                
                # Get observation from follower (current state)
                robot_obs = follower.get_observation()
                
                # Get action from leader (desired state)
                leader_action = leader.get_action()
                
                # Map SO101 action to X250 action (handle 7th motor)
                follower_action = map_so101_to_x250_action(leader_action, mirror_gripper_to_tool=True)
                
                # Send action to follower
                actual_action = follower.send_action(follower_action)
                
                # Visualization
                if use_visualization:
                    log_rerun_data(observation=robot_obs, action=actual_action)
                
                # Log status periodically
                if iteration % (fps * 5) == 0:  # Every 5 seconds
                    logger.info(f"Teleoperation running... (iteration {iteration})")
                
                iteration += 1
                
                # Maintain control frequency
                dt = time.perf_counter() - t0
                busy_wait(max(1.0 / fps - dt, 0.0))
                
            except KeyboardInterrupt:
                logger.info("\nReceived interrupt signal, stopping teleoperation...")
                break
            except Exception as e:
                logger.error(f"Error in teleoperation loop: {e}")
                import traceback
                traceback.print_exc()
                break
    
    finally:
        # Clean up
        logger.info("\nDisconnecting devices...")
        try:
            follower.disconnect()
            logger.info("X250 follower disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting follower: {e}")
        
        try:
            leader.disconnect()
            logger.info("SO101 leader disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting leader: {e}")
        
        logger.info("\nTeleoperation ended.")


def main():
    parser = argparse.ArgumentParser(
        description="Teleoperate Trossen X250 arm using SO101 leader arm",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--x250-port",
        type=str,
        default=os.getenv('X250_PORT', '/dev/tty.usbserial-FTA9DQBQ'),
        help="Serial port for X250 follower arm"
    )
    parser.add_argument(
        "--so101-port",
        type=str,
        default=os.getenv('SO101_PORT', '/dev/tty.usbmodem5A7A0187011'),
        help="Serial port for SO101 leader arm"
    )
    
    # Optional arguments
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Control loop frequency (Hz)"
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable Rerun visualization"
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Skip calibration on connection (use existing calibration)"
    )
    parser.add_argument(
        "--x250-id",
        type=str,
        default="x250_follower",
        help="ID for X250 robot (used for calibration files)"
    )
    parser.add_argument(
        "--so101-id",
        type=str,
        default="so101_leader",
        help="ID for SO101 leader (used for calibration files)"
    )
    parser.add_argument(
        "--motor-model",
        type=str,
        default='{"arm": "xl430-w250", "gripper": "xl330-m077"}',
        help="Dynamixel motor model for X250 (e.g., xl430-w250, xm430-w350, xl330-m288, or JSON dict for mixed models)"
    )
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=None,
        help="Maximum relative position change for safety (optional)"
    )
    parser.add_argument(
        "--arm-current-limit",
        type=int,
        default=800,
        help="Current limit for arm motors in mA (0-1193). Increase if motors stop under load. Default: 800"
    )
    parser.add_argument(
        "--gripper-current-limit",
        type=int,
        default=600,
        help="Current limit for gripper/tool motors in mA (0-1193). Default: 600"
    )
    parser.add_argument(
        "--gripper-goal-current",
        type=int,
        default=400,
        help="Goal current for gripping force in mA (0-1193). Higher = stronger grip. Default: 400"
    )
    
    args = parser.parse_args()
    
    # Run teleoperation
    teleoperate(
        x250_port=args.x250_port,
        so101_port=args.so101_port,
        fps=args.fps,
        use_visualization=not args.no_visualization,
        calibrate=not args.no_calibrate,
        x250_id=args.x250_id,
        so101_id=args.so101_id,
        motor_model=args.motor_model,
        max_relative_target=args.max_relative_target,
        arm_current_limit=args.arm_current_limit,
        gripper_current_limit=args.gripper_current_limit,
        gripper_goal_current=args.gripper_goal_current,
    )


if __name__ == "__main__":
    main()


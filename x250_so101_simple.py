#!/usr/bin/env python3

"""
Simplified teleoperation script for controlling Trossen X250 arm using SO101 Leader.

This is a minimal version that directly uses the motor buses without creating a full Robot class.
Use this if you want a quick start or need to customize the mapping heavily.

Example usage:
    python x250_so101_simple.py
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.dynamixel import DynamixelMotorsBus, OperatingMode
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_x250_calibration():
    """Load X250 calibration from standard location."""
    calib_path = Path.home() / ".cache/huggingface/lerobot/calibration/robots/x250_follower/x250_follower.json"
    
    if not calib_path.exists():
        logger.warning(f"No calibration file found at {calib_path}")
        logger.warning("You need to calibrate the X250 first:")
        logger.warning("  python calibrate_x250.py /dev/tty.usbserial-FTA9DQBQ")
        return None
    
    with open(calib_path) as f:
        calib_data = json.load(f)
    
    # Convert JSON to MotorCalibration objects
    calibration = {}
    for motor_name, calib_dict in calib_data.items():
        calibration[motor_name] = MotorCalibration(
            id=calib_dict['id'],
            drive_mode=calib_dict.get('drive_mode', 0),
            homing_offset=calib_dict['homing_offset'],
            range_min=calib_dict['range_min'],
            range_max=calib_dict['range_max'],
        )
    
    logger.info(f"✓ Loaded calibration for {len(calibration)} motors")
    return calibration


def simple_teleoperate(
    x250_port: str,
    so101_port: str,
    fps: int = 30,
    arm_motor_model: str = "xl430-w250",
    gripper_motor_model: str = "xl330-m077",
):
    """
    Simple teleoperation without full robot abstraction.
    
    Args:
        x250_port: Serial port for X250 follower arm
        so101_port: Serial port for SO101 leader arm
        fps: Control loop frequency
        arm_motor_model: Dynamixel motor model for arm joints (motors 1-5)
        gripper_motor_model: Dynamixel motor model for gripper/tool (motors 6-7)
    """
    logger.info("=" * 80)
    logger.info("Simple X250 + SO101 Teleoperation")
    logger.info("=" * 80)
    logger.info(f"Arm motors (1-5): {arm_motor_model}")
    logger.info(f"Gripper motors (6-7): {gripper_motor_model}")
    
    # Initialize SO101 Leader
    logger.info("Initializing SO101 leader...")
    leader_config = SO101LeaderConfig(
        port=so101_port,
        id="so101_leader",
        use_degrees=False,
    )
    leader = SO101Leader(leader_config)
    
    # Load X250 calibration
    logger.info("Loading X250 calibration...")
    x250_calibration = load_x250_calibration()
    if x250_calibration is None:
        logger.error("Cannot proceed without calibration!")
        return
    
    # Initialize X250 Dynamixel Bus with mixed motor models and calibration
    # X250 has: base + 2 shoulder servos + elbow + wrist + gripper + tool
    logger.info("Initializing X250 motor bus...")
    norm_mode = MotorNormMode.RANGE_M100_100
    x250_bus = DynamixelMotorsBus(
        port=x250_port,
        motors={
            "base": Motor(1, arm_motor_model, norm_mode),
            "shoulder_1": Motor(2, arm_motor_model, norm_mode),
            "shoulder_2": Motor(3, arm_motor_model, norm_mode),
            "elbow": Motor(4, arm_motor_model, norm_mode),
            "wrist": Motor(5, arm_motor_model, norm_mode),
            "tool": Motor(6, gripper_motor_model, MotorNormMode.RANGE_0_100),      # Motor 6 = gripper rotation
            "gripper": Motor(7, gripper_motor_model, MotorNormMode.RANGE_0_100),  # Motor 7 = gripper open/close
        },
        calibration=x250_calibration,
    )
    
    try:
        # Connect devices
        logger.info("Connecting to SO101 leader...")
        leader.connect(calibrate=True)
        
        logger.info("Connecting to X250...")
        x250_bus.connect()
        
        # Configure X250 motors
        logger.info("Configuring X250 motors...")
        with x250_bus.torque_disabled():
            x250_bus.configure_motors()
            
            # Extended position mode for arm joints
            for motor in ["base", "shoulder_1", "shoulder_2", "elbow", "wrist"]:
                x250_bus.write("Operating_Mode", motor, OperatingMode.EXTENDED_POSITION.value)
            
            # Current-based position mode for tool (rotation) and gripper (open/close)
            for motor in ["tool", "gripper"]:
                x250_bus.write("Operating_Mode", motor, OperatingMode.CURRENT_POSITION.value)
        
        logger.info("\n" + "=" * 80)
        logger.info("Starting teleoperation loop...")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 80 + "\n")
        
        iteration = 0
        while True:
            t0 = time.perf_counter()
            
            try:
                # Get action from leader
                leader_action = leader.get_action()
                
                # Prepare X250 action (map from SO101's 6 motors to X250's 7 motors)
                # SO101: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
                # X250: base, shoulder_1, shoulder_2, elbow, wrist, gripper, tool
                x250_action = {}
                
                # Base rotation: SO101 shoulder_pan → X250 base (INVERTED - moves opposite direction)
                if "shoulder_pan.pos" in leader_action:
                    x250_action["base"] = -leader_action["shoulder_pan.pos"]
                
                # Shoulder: SO101 shoulder_lift → BOTH X250 shoulder servos
                if "shoulder_lift.pos" in leader_action:
                    shoulder_pos = leader_action["shoulder_lift.pos"]
                    x250_action["shoulder_1"] = shoulder_pos
                    x250_action["shoulder_2"] = shoulder_pos
                
                # Elbow: SO101 elbow_flex → X250 elbow (INVERTED - moves opposite direction)
                if "elbow_flex.pos" in leader_action:
                    x250_action["elbow"] = -leader_action["elbow_flex.pos"]
                
                # Wrist: SO101 wrist_flex → X250 wrist (INVERTED - moves opposite direction)
                if "wrist_flex.pos" in leader_action:
                    x250_action["wrist"] = -leader_action["wrist_flex.pos"]
                
                # Gripper: SO101 gripper → X250 gripper (open/close)
                if "gripper.pos" in leader_action:
                    x250_action["gripper"] = leader_action["gripper.pos"]
                
                # Tool (gripper rotation): SO101 wrist_roll → X250 tool
                # The X250's tool motor controls gripper rotation
                if "wrist_roll.pos" in leader_action:
                    x250_action["tool"] = leader_action["wrist_roll.pos"]
                else:
                    # Keep tool at neutral if no wrist_roll input
                    x250_action["tool"] = 0.0
                
                # Send action to X250
                x250_bus.sync_write("Goal_Position", x250_action)
                
                # Log status periodically
                if iteration % (fps * 5) == 0:  # Every 5 seconds
                    logger.info(f"Running... iteration {iteration}")
                    logger.debug(f"Leader action: {leader_action}")
                    logger.debug(f"X250 action: {x250_action}")
                
                iteration += 1
                
                # Maintain control frequency
                dt = time.perf_counter() - t0
                sleep_time = max(1.0 / fps - dt, 0.0)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except KeyboardInterrupt:
                logger.info("\nStopping teleoperation...")
                break
            except Exception as e:
                logger.error(f"Error in loop: {e}")
                import traceback
                traceback.print_exc()
                break
    
    finally:
        # Disconnect
        logger.info("\nDisconnecting...")
        try:
            x250_bus.disconnect()
            logger.info("X250 disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting X250: {e}")
        
        try:
            leader.disconnect()
            logger.info("SO101 leader disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting leader: {e}")
        
        logger.info("Done.")


def main():
    parser = argparse.ArgumentParser(description="Simple X250 + SO101 teleoperation")
    
    parser.add_argument(
        "--x250-port",
        type=str,
        default=os.getenv('X250_PORT', '/dev/tty.usbserial-FTA9DQBQ'),
        help="Serial port for X250"
    )
    parser.add_argument(
        "--so101-port",
        type=str,
        default=os.getenv('SO101_PORT', '/dev/tty.usbmodem5A7A0187011'),
        help="Serial port for SO101 leader"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Control frequency (Hz)"
    )
    parser.add_argument(
        "--arm-motor-model",
        type=str,
        default="xl430-w250",
        help="Dynamixel motor model for arm joints (motors 1-5)"
    )
    parser.add_argument(
        "--gripper-motor-model",
        type=str,
        default="xl330-m077",
        help="Dynamixel motor model for gripper/tool (motors 6-7)"
    )
    
    args = parser.parse_args()
    
    simple_teleoperate(
        x250_port=args.x250_port,
        so101_port=args.so101_port,
        fps=args.fps,
        arm_motor_model=args.arm_motor_model,
        gripper_motor_model=args.gripper_motor_model,
    )


if __name__ == "__main__":
    main()
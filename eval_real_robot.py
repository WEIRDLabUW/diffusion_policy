"""
Evaluate a UWLab RGB DAgger student on the real robot.

Usage:
(robodiff)$ python eval_real_robot.py -i <exported/policy.pt> -o <save_dir> --robot_ip <ip_of_ur5>

The input is the TorchScript student that UWLab's play.py writes to exported/policy.pt
next to the checkpoint. It reads the side and wrist cameras.

================ Policy in control ==============
The policy takes control as soon as the script is ready.
Make sure you can hit the robot hardware emergency-stop button quickly! 

Recording control:
Click the opencv window (make sure it's in focus).
Press "S" to end the episode and start the next one.
Press "R" to reset robot to initial position and start new trajectory.
Press "G" to open the gripper for a few steps.
"""

# %%
import time
from multiprocessing.managers import SharedMemoryManager
import click
import cv2
import numpy as np
import torch
import json
import pathlib
from diffusion_policy.real_world.real_env import RealEnv
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.real_world.real_inference_util import (
    STUDENT_IMAGE_KEYS,
    STUDENT_IMAGE_RESOLUTION,
    get_student_obs
)

# Add imageio import for video saving
import imageio
from scipy.spatial.transform import Rotation as R

# Calibrated FK matching simulation (wrist_3_link in REP-103 base_link frame)
from diffusion_policy.real_world.ur5e_kinematics import get_ee_pose, quat_to_axis_angle, apply_delta_pose


def compute_calibrated_ee_pose(joint_positions):
    """Compute EE pose using calibrated FK to wrist_3_link (matching simulation).
    
    Uses calibrated URDF parameters with 180deg Z base rotation (REP-103 frame).
    Returns [x, y, z, rx, ry, rz] where rotation is axis-angle, matching sim's
    target_asset_pose_in_root_asset_frame with rotation_repr='axis_angle'.
    
    Args:
        joint_positions: (n_obs_steps, 6) joint angles in radians
    Returns:
        ee_poses: (n_obs_steps, 6) [x, y, z, rx, ry, rz]
    """
    n_steps = joint_positions.shape[0]
    ee_poses = np.zeros((n_steps, 6), dtype=np.float32)
    for t in range(n_steps):
        pos, quat = get_ee_pose(joint_positions[t])
        axis_angle = quat_to_axis_angle(quat)
        ee_poses[t, :3] = pos
        ee_poses[t, 3:] = axis_angle
    return ee_poses


@click.command()
@click.option('--input', '-i', required=True,
              help="Student exported by UWLab's play.py (exported/policy.pt)")
@click.option('--output', '-o', required=True, 
              help='Directory to save recording')
@click.option('--robot_ip', '-ri', required=True, 
              help="UR5's IP address e.g. 192.168.1.10")
@click.option('--vis_camera_idx', default=0, type=int, 
              help="Which RealSense camera to visualize.")
@click.option('--init_joints', '-j', is_flag=True, default=False, 
              help="Whether to initialize robot joint configuration in the "
                   "beginning.")
@click.option('--steps_per_inference', '-si', default=1, type=int, 
              help="Action horizon for inference.")
@click.option('--max_duration', '-md', default=1000, 
              help='Max duration for each epoch in seconds.')
@click.option('--frequency', '-f', default=10, type=float, 
              help="Control frequency in Hz.")
@click.option('--save_video', is_flag=True, default=False,
              help='Save video of concatenated camera views.')
@click.option('--action_noise', default=0.0, type=float,
              help='Std of Gaussian noise added to raw arm actions (pre-scale).')
@click.option('--collect_sysid', default=None, type=str,
              help='Save on-policy sysid data to .pt file (joint traj + OSC targets)')
def main(input, output, robot_ip,
         vis_camera_idx, init_joints, 
         steps_per_inference, max_duration,
         frequency, save_video, action_noise,
         collect_sysid):
    # Per-axis Cartesian scale of the simulation's relative OSC action (UWLab UR7E_ROBOTIQ_2F85_RELATIVE_OSC)
    CARTESIAN_SCALE = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.2])
    print(f"Cartesian OSC scale: {CARTESIAN_SCALE}")

    # Sysid data collection state
    sysid_records = []  # list of (joint_pos, target_pos, target_quat)

    def save_sysid_data():
        """Save 10Hz policy waypoints for 500Hz replay via test_real_ur5e_osc_cube.py --replay_eval."""
        if not collect_sysid or len(sysid_records) == 0:
            return
        import torch as _torch
        jp = np.array([r[0] for r in sysid_records])
        wp_pos = np.array([r[1] for r in sysid_records])
        wp_quat = np.array([r[2] for r in sysid_records])
        n = len(sysid_records)
        _torch.save({
            "joint_positions": _torch.tensor(jp, dtype=_torch.float32),
            "initial_joint_pos": _torch.tensor(jp[0], dtype=_torch.float32),
            "waypoint_step_indices": _torch.arange(n, dtype=_torch.long),
            "waypoint_target_pos": _torch.tensor(wp_pos, dtype=_torch.float32),
            "waypoint_target_quat": _torch.tensor(wp_quat, dtype=_torch.float32),
            "dt": dt,
        }, collect_sysid)
        print(f"\nSaved sysid data ({n} policy steps at {frequency}Hz) to: {collect_sysid}")

    # load the student: policy(proprio, [side_rgb, wrist_rgb]) -> action, one step in and one step out
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    configs = [
        json.load(open("diffusion_policy/real_world/realsense_config/"
                      "435_side.json")),
        json.load(open("diffusion_policy/real_world/realsense_config/"
                      "415_wrist.json"))
    ]
    policy = torch.jit.load(input, map_location=device).eval()

    # setup experiments
    dt = 1/frequency
    n_obs_steps = 1
    n_action_steps = 1
    print("n_obs_steps: ", n_obs_steps)
    print("steps_per_inference: ", steps_per_inference)
    print("n_action_steps: ", n_action_steps)

    with SharedMemoryManager() as shm_manager:
        with RealEnv(
            output_dir=output, 
            robot_ip=robot_ip, 
            frequency=frequency,
            n_obs_steps=n_obs_steps,
            obs_image_resolution=STUDENT_IMAGE_RESOLUTION,
            obs_float32=True,
            init_joints=init_joints,
            enable_multi_cam_vis=True,
            record_raw_video=True,
            rolling_action_buffer=True,
            action_mode='cartesian',
            camera_serial_numbers=['832112070487', '746112060198'],
            camera_configs=configs,
            camera_names=STUDENT_IMAGE_KEYS,
            # number of threads per camera view for video recording (H.264)
            thread_per_video=3,
            # video recording quality, lower is better (but slower).
            video_crf=21,
            shm_manager=shm_manager) as env:
            
            cv2.setNumThreads(1)

            print("Waiting for realsense")
            time.sleep(5.0)

            print("Warming up policy inference")
            obs = env.get_obs()
            # Override EE pose with calibrated FK (wrist_3_link in REP-103 frame)
            obs['end_effector_pose'] = compute_calibrated_ee_pose(obs['arm_joint_pos'])

            with torch.no_grad():
                action = policy(*get_student_obs(obs, device)).to('cpu').numpy()
                assert action.shape == (1, 7), action.shape

            print('Ready!')
            time.sleep(1.0)
            
            # Initialize video recording if enabled
            video_fps = int(frequency)
            episode_video_writer = None
            long_video_writer = None
            if save_video:
                long_video_path = pathlib.Path(output) / 'policy_cameras_full.mp4'
                long_video_writer = imageio.get_writer(
                    str(long_video_path), fps=video_fps, codec='libx264',
                    output_params=['-crf', '21', '-preset', 'fast'])
                print(f"Video recording enabled at {video_fps} fps")
                print(f"  Continuous video: {long_video_path}")

            actions = []
            gripper_open_steps_remaining = 0
            GRIPPER_OPEN_DURATION = 5  # timesteps to hold gripper open when 'g' pressed
            # Stuck detection: if robot doesn't move for this long, open gripper to get unstuck
            STUCK_WINDOW_S = 2.0
            STUCK_JOINT_THRESHOLD_RAD = 0.002  # ~0.1 deg max movement per joint over window
            STUCK_GRIPPER_OPEN_STEPS = int(frequency)  # 1 s open at control freq
            stuck_buffer = []  # list of (t, joint_pos)
            
            while True:
                # ========== policy control loop ==============
                try:
                    # start episode
                    start_delay = 1.0
                    eval_t_start = time.time() + start_delay
                    t_start = time.monotonic() + start_delay
                    env.start_episode(eval_t_start)
                    precise_wait(eval_t_start, time_func=time.time)
                    print("Started!")
                    stuck_buffer.clear()
                    if save_video:
                        episode_id_start = getattr(env.replay_buffer, 'n_episodes', 0)
                        ep_video_path = pathlib.Path(output) / f'policy_cameras_ep_{episode_id_start:03d}.mp4'
                        episode_video_writer = imageio.get_writer(
                            str(ep_video_path), fps=video_fps, codec='libx264',
                            output_params=['-crf', '21', '-preset', 'fast'])
                        print(f"  Episode video: {ep_video_path}")
                    iter_idx = 0
                    term_area_start_timestamp = float('inf')
                    while True:
                        # calculate timing
                        t_cycle_end = t_start + (iter_idx + steps_per_inference) * dt

                        # get obs
                        obs = env.get_obs()
                        obs_timestamps = obs['timestamp']
                        # Override EE pose with calibrated FK (wrist_3_link in REP-103 frame)
                        obs['end_effector_pose'] = compute_calibrated_ee_pose(obs['arm_joint_pos'])

                        # Capture frames for video if enabled (streamed to disk in real-time)
                        if save_video:
                            camera_names = STUDENT_IMAGE_KEYS
                            imgs = []
                            for cam_name in camera_names:
                                if cam_name in obs:
                                    img = obs[cam_name][-1]
                                    if img.dtype == np.float32 or img.dtype == np.float64:
                                        img = (img * 255).clip(0, 255).astype(np.uint8)
                                    imgs.append(img)
                            if len(imgs) == len(camera_names):
                                frame = np.concatenate(imgs, axis=1)
                                if episode_video_writer is not None:
                                    episode_video_writer.append_data(frame)
                                if long_video_writer is not None:
                                    long_video_writer.append_data(frame)

                        # run inference
                        with torch.no_grad():
                            action = policy(*get_student_obs(obs, device)).to('cpu').numpy()
                        
                        # action shape: (N, 7) where [:, :6] is Cartesian delta, [:, 6] is gripper
                        raw_arm_action = action[:, :6]  # Raw network output (pre-scale)
                        if action_noise > 0:
                            raw_arm_action = raw_arm_action + np.random.randn(*raw_arm_action.shape) * action_noise
                        gripper_actions = action[:, 6:7]

                        # Stuck detection: if robot barely moved for STUCK_WINDOW_S, open gripper to get unstuck
                        if gripper_open_steps_remaining == 0:
                            t_now = time.monotonic()
                            stuck_buffer.append((t_now, obs['arm_joint_pos'][-1].copy()))
                            # keep only last STUCK_WINDOW_S
                            while stuck_buffer and (t_now - stuck_buffer[0][0]) > STUCK_WINDOW_S:
                                stuck_buffer.pop(0)
                            if len(stuck_buffer) >= STUCK_WINDOW_S * frequency:
                                jps = np.array([b[1] for b in stuck_buffer])
                                range_per_joint = jps.max(axis=0) - jps.min(axis=0)
                                if np.max(range_per_joint) < STUCK_JOINT_THRESHOLD_RAD:
                                    gripper_open_steps_remaining = STUCK_GRIPPER_OPEN_STEPS
                                    stuck_buffer.clear()
                                    print("[Stuck detection] No movement for 2s, opening gripper")

                        # Gripper open macro: override policy gripper command
                        if gripper_open_steps_remaining > 0:
                            gripper_actions = np.ones_like(gripper_actions)  # >0 = open
                            gripper_open_steps_remaining -= 1
                            if gripper_open_steps_remaining == 0:
                                print("[Gripper macro] done, returning to policy control")

                        raw_actions = np.concatenate([raw_arm_action, gripper_actions], axis=1)  # for last_arm_action obs

                        # Cartesian OSC: scale delta, compute absolute target from observed pose
                        scaled_delta = raw_arm_action * CARTESIAN_SCALE
                        obs_jp = obs['arm_joint_pos'][-1]
                        obs_pos, obs_quat = get_ee_pose(obs_jp)
                        tgt_pos, tgt_quat = apply_delta_pose(obs_pos, obs_quat, scaled_delta[0])
                        tgt_aa = quat_to_axis_angle(tgt_quat)
                        abs_target = np.concatenate([tgt_pos, tgt_aa])[None]  # (1, 6)
                        target_actions = np.concatenate([abs_target, gripper_actions], axis=1)

                        if collect_sysid:
                            sysid_records.append((obs_jp.copy(), tgt_pos.copy(), tgt_quat.copy()))

                        # deal with timing
                        action_timestamps = (np.arange(len(action), dtype=np.float64)
                            ) * dt + obs_timestamps[-1]
                        action_exec_latency = 0.01
                        curr_time = time.time()
                        is_new = action_timestamps > (curr_time + action_exec_latency)
                        if np.sum(is_new) == 0:
                            # exceeded time budget, still do something
                            target_actions = target_actions[[-1]]
                            raw_actions = raw_actions[[-1]]
                            # schedule on next available step
                            next_step_idx = int(np.ceil((curr_time - eval_t_start) / dt))
                            action_timestamp = eval_t_start + (next_step_idx) * dt
                            action_timestamps = np.array([action_timestamp])
                        else:
                            target_actions = target_actions[is_new]
                            raw_actions = raw_actions[is_new]
                            action_timestamps = action_timestamps[is_new]

                        # Execute actions; store raw (pre-scale) in buffer so last_arm_action is raw
                        actions.append(target_actions)
                        env.exec_actions(
                            actions=target_actions[:n_action_steps],
                            timestamps=action_timestamps[:n_action_steps],
                            obs_actions=raw_actions[:n_action_steps]
                        )

                        # Visualize camera feed for key detection
                        episode_id = env.replay_buffer.n_episodes
                        camera_key = 'side_rgb'
                        if camera_key in obs:
                            vis_img = obs[camera_key][-1]
                            text = 'Episode: {}, Time: {:.1f}'.format(
                                episode_id, time.monotonic() - t_start
                            )
                            cv2.putText(
                                vis_img,
                                text,
                                (10,20),
                                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                fontScale=0.5,
                                thickness=1,
                                color=(255,255,255)
                            )
                            cv2.imshow('Policy Control', vis_img[...,::-1])


                        key_stroke = cv2.pollKey()
                        if key_stroke == ord('g'):
                            gripper_open_steps_remaining = GRIPPER_OPEN_DURATION
                            print(f"[Gripper macro] opening gripper for {GRIPPER_OPEN_DURATION} steps")
                        elif key_stroke == ord('s'):
                            # Stop episode
                            # Hand control back to human
                            save_sysid_data()
                            env.end_episode()
                            print('Stopped.')
                            break
                        elif key_stroke == ord('r'):
                            # Reset robot and start new trajectory
                            save_sysid_data()
                            sysid_records.clear()
                            stuck_buffer.clear()
                            print('Resetting robot for new trajectory...')
                            env.end_episode()
                            
                            # Close per-episode video writer
                            if save_video and episode_video_writer is not None:
                                episode_video_writer.close()
                                episode_video_writer = None
                                print(f"  Episode video saved.")
                            
                            # Move robot to initial position
                            env.robot.reset_to_initial_position()
                            
                            # Wait a moment for robot to settle
                            time.sleep(5.0)
                            
                            # Start new episode
                            start_delay = 1.0
                            eval_t_start = time.time() + start_delay
                            t_start = time.monotonic() + start_delay
                            env.start_episode(eval_t_start)
                            precise_wait(eval_t_start, time_func=time.time)
                            
                            # Reset iteration counter
                            iter_idx = 0
                            term_area_start_timestamp = float('inf')
                            
                            print('Robot reset complete! Starting new trajectory.')
                            continue

                        # auto termination
                        terminate = False
                        if time.monotonic() - t_start > max_duration:
                            terminate = True
                            print('Terminated by the timeout!')

                        # term_pose = np.array([ 3.40948500e-01,  2.17721816e-01,  4.59076878e-02,  2.22014183e+00, -2.22184883e+00, -4.07186655e-04])
                        # curr_pose = obs['robot_eef_pose'][-1]
                        # dist = np.linalg.norm((curr_pose - term_pose)[:2], axis=-1)
                        # if dist < 0.03:
                        #     # in termination area
                        #     curr_timestamp = obs['timestamp'][-1]
                        #     if term_area_start_timestamp > curr_timestamp:
                        #         term_area_start_timestamp = curr_timestamp
                        #     else:
                        #         term_area_time = curr_timestamp - term_area_start_timestamp
                        #         if term_area_time > 0.5:
                        #             terminate = True
                        # #             print('Terminated by the policy!')
                        # else:
                        #     # out of the area
                        #     term_area_start_timestamp = float('inf')

                        if terminate:
                            save_sysid_data()
                            env.end_episode()
                            if save_video and episode_video_writer is not None:
                                episode_video_writer.close()
                                episode_video_writer = None
                                print(f"  Episode video saved.")
                            break

                        # wait for execution
                        precise_wait(t_cycle_end)
                        iter_idx += steps_per_inference

                except Exception as e:
                    print(e)
                    print("Interrupted!")
                    save_sysid_data()
                    env.end_episode()
                    if save_video and episode_video_writer is not None:
                        episode_video_writer.close()
                        episode_video_writer = None
                        print(f"  Episode video saved.")
                    if save_video and long_video_writer is not None:
                        long_video_writer.close()
                        long_video_writer = None
                        print(f"  Continuous video saved.")
                    break
                
                print("Stopped.")
                if save_video and episode_video_writer is not None:
                    episode_video_writer.close()
                    episode_video_writer = None
                if save_video and long_video_writer is not None:
                    long_video_writer.close()
                    long_video_writer = None
                    print(f"  Continuous video saved.")



# %%
if __name__ == '__main__':

    main()

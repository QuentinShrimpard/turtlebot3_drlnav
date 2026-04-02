#!/usr/bin/env python3
import os
import sys
import time
import copy
import numpy as np

print("BBBBBBBBBBB")

# Apply hack to prevent utilities.py from throwing FileNotFoundError or missing stage var
tmp_dir = os.path.abspath('/tmp')
try:
    os.makedirs(tmp_dir, exist_ok=True)
    with open(os.path.join(tmp_dir, 'drlnav_current_stage.txt'), 'w') as f:
        f.write('9')
except Exception:
    pass

# Ensure we can import turtlebot3_drl if running from the root of Amogus folder
workspace_root = os.path.dirname(os.path.abspath(__file__))
#pkg_path = os.path.join(workspace_root, 'turtlebot3_drlnav', 'src', 'turtlebot3_drl')
pkg_path = os.path.join(workspace_root, 'turtlebot3_drl')
if pkg_path not in sys.path:
    sys.path.append(pkg_path)

import rclpy
from rclpy.node import Node

# Import from turtlebot3_drl package
from turtlebot3_drl.drl_environment.env_2d import TurtleBot2DEnv
from turtlebot3_drl.drl_agent.d2cbrl import D2CBRL_DQN
from turtlebot3_drl.common.replaybuffer import ReplayBuffer
from turtlebot3_drl.common import utilities as util
from turtlebot3_drl.common.settings import OBSERVE_STEPS, MODEL_STORE_INTERVAL, ENABLE_STACKING
from turtlebot3_drl.common.storagemanager import StorageManager
from turtlebot3_drl.common.graph import Graph
from turtlebot3_drl.common.logger import Logger

class DummyAgentNode(Node):
    """
    A minimal ROS2 Node to satisfy standard initialization without spinning.
    This lets us use ROS2 utilities seamlessly.
    """
    def __init__(self):
        super().__init__('train_d2cbrl_2d_node')

def main(args=None):
    # Instantiate standard ROS2 stuff
    rclpy.init(args=args)
    node = DummyAgentNode()

    # Provide stage if utilities.py failed to initialize it
    if not hasattr(util, 'stage'):
        util.stage = 9

    algorithm = 'd2cbrl'
    training = True
    load_session = ""
    episode = 0

    device = util.check_gpu()
    sim_speed = 1  # Standard speed mapping since there's no Gazebo to slow down

    # 1. Initialize Model & Replay Buffer
    model = D2CBRL_DQN(device, sim_speed)
    replay_buffer = ReplayBuffer(model.buffer_size)
    
    # 2. Initialize 2D Environment (visual disabled for speed)
    env = TurtleBot2DEnv(enable_visual=False)

    # 3. Setup Storage and Logging (Mimicking drl_agent.py)
    sm = StorageManager(algorithm, load_session, episode, device, util.stage)
    
    if load_session:
        # Minimalist load logic
        model = sm.load_model()
        model.device = device
        sm.load_weights(model.networks)
        print(f"Loaded model {load_session} (eps {episode})")
    else:
        sm.new_session_dir(util.stage)
        sm.store_model(model)
        
    graph = Graph()
    graph.session_dir = sm.session_dir
    logger = Logger(training, sm.machine_dir, sm.session_dir, sm.session, model.get_model_parameters(), model.get_model_configuration(), str(util.stage), algorithm, episode)

    total_steps = 0
    observe_steps = OBSERVE_STEPS
    MAX_EPISODES = 10000

    print(f"Starting extremely fast 2D Training Loop for {algorithm.upper()} on stage {util.stage}...")

    # Mimic the episodic loop
    for eps in range(episode + 1, MAX_EPISODES + 1):
        # Using a fixed spawn position (Robot: (-1.5, -1.5), Goal: (1.5, 1.5))
        state = env.reset(robot_pos=[1.65, -1.8], goal_pos=[-1.5, 1.1], robot_theta=np.pi/2)
        episode_done = False
        step = 0
        reward_sum = 0.0
        loss_critic = 0.0
        loss_actor = 0.0

        if ENABLE_STACKING:
            frame_buffer = [0.0] * (model.state_size * model.stack_depth * model.frame_skip)
            state = [0.0] * (model.state_size * (model.stack_depth - 1)) + list(state)
            next_state_stacked = [0.0] * (model.state_size * model.stack_depth)

        episode_start = time.perf_counter()

        while not episode_done:
            # Get Action
            if total_steps < observe_steps:
                action = model.get_action_random()
            else:
                action = model.get_action(state, is_training=True, step=step, visualize=False)

            # Map the D2CBRL discrete action integer to continuous velocity limits
            action_current = model.possible_actions[action]

            # Take Env Step
            next_state_raw, reward, episode_done, info = env.step(action_current)
            next_state_raw = list(next_state_raw)
            next_state = copy.deepcopy(next_state_raw)
            
            reward_sum += reward

            # Stack handling if enabled
            if ENABLE_STACKING:
                frame_buffer = frame_buffer[model.state_size:] + next_state_raw
                next_state_stacked = []
                for depth in range(model.stack_depth):
                    start = model.state_size * (model.frame_skip - 1) + (model.state_size * model.frame_skip * depth)
                    next_state_stacked += frame_buffer[start : start + model.state_size]
                next_state = copy.deepcopy(next_state_stacked)

            # Optional model step hooks
            if hasattr(model, 'on_step_end'):
                model.on_step_end(state, action, reward)

            # Train
            replay_buffer.add_sample(state, action, [reward], next_state, [episode_done])
            
            if replay_buffer.get_length() >= model.batch_size:
                loss_c, loss_a = model._train(replay_buffer)
                # Ensure values are float rather than tensors for accumulation
                loss_critic += float(loss_c)
                loss_actor += float(loss_a)

            state = copy.deepcopy(next_state)
            step += 1
            total_steps += 1
            
            # Explicitly NOT calling `time.sleep()` to maximize inference/training speed, bypassing gazebo delays
            # Explicitly NOT calling `rclpy.spin()`

        # --- Episode Finished ---
        eps_duration = time.perf_counter() - episode_start

        if hasattr(model, 'window_tick_step'):
            model.window_tick_step(step)

        if hasattr(model, 'episode_end_update'):
            model.episode_end_update(info == "SUCCESS", reward_sum)

        if total_steps < observe_steps:
            print(f"Observe phase: {total_steps}/{observe_steps} steps")
            continue

        # Map outcome string to integer enum from utilities (1: SUCCESS, 3: COLLISION_OBSTACLE, 0: UNKNOWN)
        outcome_idx = util.SUCCESS if info == "SUCCESS" else (util.COLLISION_OBSTACLE if info == "COLLISION" else util.UNKNOWN)
        dist_traveled = 0.0  # mock dist

        # Logging output matching drl_agent.py format
        print(f"Epi: {eps:<5}R: {reward_sum:<8.0f}outcome: {info:<13}", end='')
        print(f"steps: {step:<6}steps_total: {total_steps:<7}time: {eps_duration:<6.2f}")

        # Update graphs and file logs
        avg_lc = loss_critic / step if step > 0 else 0
        avg_la = loss_actor / step if step > 0 else 0
        
        graph.update_data(step, total_steps, outcome_idx, reward_sum, avg_lc, avg_la)
        logger.file_log.write(f"{eps}, {reward_sum}, {outcome_idx}, {eps_duration}, {step}, {total_steps}, {replay_buffer.get_length()}, {avg_lc}, {avg_la}\n")
        logger.file_log.flush()

        # Regular Saves
        if eps % MODEL_STORE_INTERVAL == 0:
            print(f"Storing model at episode {eps}")
            sm.store_model(model)
            sm.store_graphdata(graph.graphdata)

    # Clean shutdown
    rclpy.shutdown()
    node.destroy_node()

if __name__ == '__main__':
    main()

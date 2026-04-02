from ..common.settings import REWARD_FUNCTION, COLLISION_OBSTACLE, COLLISION_WALL, TUMBLE, SUCCESS, TIMEOUT, RESULTS_NUM

goal_dist_initial = 0

reward_function_internal = None

def get_reward(succeed, action_linear, action_angular, distance_to_goal, goal_angle, min_obstacle_distance):
    return reward_function_internal(succeed, action_linear, action_angular, distance_to_goal, goal_angle, min_obstacle_distance)

def get_reward_A(succeed, action_linear, action_angular, goal_dist, goal_angle, min_obstacle_dist):
        # [-3.14, 0]
        #r_yaw = -1 * abs(goal_angle) #a+ dans le bus

        # [-4, 0]
        r_vangular = -0.1 * (action_angular**2)

        # [-1, 1]
        r_distance = ((2 * goal_dist_initial) / (goal_dist_initial + goal_dist) - 1) * 2

        # [-20, 0]
        #if min_obstacle_dist < 0.22:
        #    r_obstacle = -20
        #else:
        #    r_obstacle = 0
        if min_obstacle_dist < 0.35: # commence à stresser à 35cm
            # plus smooth qu'avant
            r_obstacle = 1.5*max(-20.0, -1.0 / min_obstacle_dist) 
        else:
            r_obstacle = 0.0

        # [-2 * (2.2^2), 0]
        #r_vlinear = -1 * (((0.22 - action_linear) * 10) ** 2)

        reward =  r_distance + r_obstacle + r_vangular - 0.75 # + r_yaw + r_vlinear supprimé pour qu'il prenne son temps

        #print(f"reward components: distance {r_distance:.2f}, obstacle {r_obstacle:.2f}, vangular {r_vangular:.2f}")
        
        if succeed == SUCCESS:
            reward += 2500
        elif succeed == COLLISION_OBSTACLE or succeed == COLLISION_WALL:
            reward -= 2000
        elif succeed == TIMEOUT:
            reward -= 1000
        return float(reward)

# Define your own reward function by defining a new function: 'get_reward_X'
# Replace X with your reward function name and configure it in settings.py

def reward_initalize(init_distance_to_goal):
    global goal_dist_initial
    goal_dist_initial = init_distance_to_goal

function_name = "get_reward_" + REWARD_FUNCTION
reward_function_internal = globals()[function_name]
if reward_function_internal == None:
    quit(f"Error: reward function {function_name} does not exist")

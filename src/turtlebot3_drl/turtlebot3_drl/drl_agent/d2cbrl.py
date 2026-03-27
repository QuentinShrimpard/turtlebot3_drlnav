import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import random
from ..common.settings import DQN_ACTION_SIZE, TARGET_UPDATE_FREQUENCY
from ..common.settings import D2CBRL_P_CBR, D2CBRL_MIN_TRUST, D2CBRL_MAX_CASE_DIST, D2CBRL_NEG_MIN_BADNESS
from ..common.settings import D2CBRL_NEG_WINDOW_SIZE, D2CBRL_NEG_MAX_BADNESS
from ..common.settings import D2CBRL_WINDOW_SIZE, D2CBRL_WINDOW_STRIDE, D2CBRL_MIN_WINDOWS, D2CBRL_WIN_DELTA, D2CBRL_WIN_ABS_FLOOR

from .off_policy_agent import OffPolicyAgent, Network

LINEAR = 0
ANGULAR = 1

POSSIBLE_ACTIONS = [[0.0, -1.0],[0.3, -1.0], [0.3, -0.5], [1.0, 0.0], [0.3, 0.5], [0.3, 1.0], [0.0, 1.0]]

class Case:
    # -------- Positive (pos) trust updates --------
    INCREMENT_SUCCESS = 0.1
    DECREMENT_UNSUCCESS = 0.1
    DECREMENT_SUCCESS_NO_CASE = 0.1
    DEL_THRESHOLD = 0.1
    MATCH_THRESHOLD = 1.0  # Adjust as needed for 1D flat distances

    # -------- Negative (neg) trust updates (badness) --------
    NEG_INC_ON_FAIL = 0.2
    NEG_DEC_ON_SUCCESS = 0.1
    NEG_DEC_ON_SUCCESS_NO_CASE = 0.05
    NEG_DEL_THRESHOLD = 0.1

    def __init__(
        self,
        problem_array: np.ndarray,
        solution: int,
        trust_value=0.5,
        reward=None,
        reward_mean=0.0,
        is_negative=False,
    ):
        self.problem = np.asarray(problem_array, dtype=np.float32)
        self.solution = int(solution)
        self.trust_value = float(trust_value)
        self.reward = reward
        self.reward_mean = float(reward_mean)
        self.is_negative = bool(is_negative)

    @staticmethod
    def _dist(p1, p2) -> float:
        return float(np.linalg.norm(p1 - p2))

    @staticmethod
    def retrieve(case_base, current_problem, min_trust=0.0, max_dist=1.0):
        best, best_d = None, float("inf")
        for c in case_base:
            if c.trust_value < min_trust:
                continue
            d = Case._dist(c.problem, current_problem)
            if d < best_d:
                best, best_d = c, d
        return best if best_d < max_dist else None

    @staticmethod
    def retrieve_negative(case_base_neg, current_problem, max_dist=1.0):
        best, best_d = None, float("inf")
        for c in case_base_neg:
            d = Case._dist(c.problem, current_problem)
            if d < best_d:
                best, best_d = c, d
        return best if best_d < max_dist else None

    # ---------------- POSITIVE revise/retain ----------------
    @staticmethod
    def revise(case_base, temporary_case_base, successful_episode: bool):
        for case in case_base:
            case_found = False
            for temp_case in temporary_case_base:
                d = Case._dist(case.problem, temp_case.problem)
                if d < Case.MATCH_THRESHOLD and temp_case.solution == case.solution:
                    case_found = True
                    break

            if case_found:
                if successful_episode:
                    case.trust_value += Case.INCREMENT_SUCCESS
                else:
                    case.trust_value -= Case.DECREMENT_UNSUCCESS
            else:
                if successful_episode:
                    case.trust_value -= Case.DECREMENT_SUCCESS_NO_CASE

            case.trust_value = max(0.0, min(1.0, case.trust_value))

    @staticmethod
    def retain(case_base, own_temp_case_base, successful_episode: bool, threshold=DEL_THRESHOLD):
        temp_case_dict = {}
        for temp_case in own_temp_case_base:
            key = tuple(np.round(temp_case.problem, 4))
            temp_case_dict[key] = temp_case

        if successful_episode:
            for _, new_case in temp_case_dict.items():
                found = False
                new_key = tuple(np.round(new_case.problem, 4))
                for i, old_case in enumerate(case_base):
                    old_key = tuple(np.round(old_case.problem, 4))
                    if old_key == new_key:
                        found = True
                        if new_case.reward_mean >= old_case.reward_mean:
                            case_base[i] = new_case
                        break
                if not found:
                    case_base.append(new_case)

        case_base = [c for c in case_base if c.trust_value >= threshold]
        return case_base

    # ---------------- NEGATIVE revise/retain ----------------
    @staticmethod
    def revise_negative(case_base_neg, temp_case_base_neg, successful_episode: bool):
        for case in case_base_neg:
            case_found = False
            for temp_case in temp_case_base_neg:
                d = Case._dist(case.problem, temp_case.problem)
                if d < Case.MATCH_THRESHOLD and temp_case.solution == case.solution:
                    case_found = True
                    break

            if case_found:
                if successful_episode:
                    case.trust_value -= Case.NEG_DEC_ON_SUCCESS
                else:
                    case.trust_value += Case.NEG_INC_ON_FAIL
            else:
                if successful_episode:
                    case.trust_value -= Case.NEG_DEC_ON_SUCCESS_NO_CASE

            case.trust_value = max(0.0, min(1.0, case.trust_value))

    @staticmethod
    def retain_negative(case_base_neg, temp_case_base_neg, successful_episode: bool, threshold=NEG_DEL_THRESHOLD):
        temp_case_dict = {}
        for temp_case in temp_case_base_neg:
            key = (tuple(np.round(temp_case.problem, 4)), int(temp_case.solution))
            temp_case_dict[key] = temp_case

        if not successful_episode:
            for (kprob, ksol), new_case in temp_case_dict.items():
                found = False
                for i, old_case in enumerate(case_base_neg):
                    old_key = (tuple(np.round(old_case.problem, 4)), int(old_case.solution))
                    if old_key == (kprob, ksol):
                        found = True
                        if new_case.reward_mean >= old_case.reward_mean:
                            case_base_neg[i] = new_case
                        break
                if not found:
                    case_base_neg.append(new_case)

        case_base_neg = [c for c in case_base_neg if c.trust_value >= threshold]
        return case_base_neg


class Actor(Network):
    def __init__(self, name, state_size, action_size, hidden_size):
        super(Actor, self).__init__(name)

        self.fa1 = nn.Linear(state_size, hidden_size)
        self.fa2 = nn.Linear(hidden_size, hidden_size)
        self.fa3 = nn.Linear(hidden_size, action_size)

        self.apply(super().init_weights)

    def forward(self, states, visualize=False):
        x1 = torch.relu(self.fa1(states))
        x2 = torch.relu(self.fa2(x1))
        q_values = self.fa3(x2)

        if visualize and getattr(self, 'visual', None):
            vis_action = torch.from_numpy(np.asarray(POSSIBLE_ACTIONS[q_values.argmax().item()], np.float32))
            self.visual.update_layers(states, vis_action, [x1, x2], [self.fa1.bias, self.fa2.bias])
            
        return q_values

class D2CBRL_DQN(OffPolicyAgent):
    def __init__(self, device, sim_speed):
        super().__init__(device, sim_speed)

        self.action_size = DQN_ACTION_SIZE
        self.possible_actions = POSSIBLE_ACTIONS
        self.target_update_frequency = TARGET_UPDATE_FREQUENCY

        self.actor = self.create_network(Actor, 'actor')
        self.actor_target = self.create_network(Actor, 'target_actor')
        self.actor_optimizer = self.create_optimizer(self.actor)

        self.hard_update(self.actor_target, self.actor)

        # D2CBRL parameters
        self.p_cbr = D2CBRL_P_CBR
        self.min_trust = D2CBRL_MIN_TRUST
        self.max_case_dist = D2CBRL_MAX_CASE_DIST
        self.neg_min_badness = D2CBRL_NEG_MIN_BADNESS
        
        # D2CBRL storages
        self.case_base = []
        self.case_base_neg = []
        self.episode_temp_cases = []
        self.episode_temp_cases_neg = []

        # window stats
        self.window_size = D2CBRL_WINDOW_SIZE
        self.window_stride = D2CBRL_WINDOW_STRIDE
        self.min_windows_for_stats = D2CBRL_MIN_WINDOWS
        self.win_delta = D2CBRL_WIN_DELTA
        self.win_abs_floor = D2CBRL_WIN_ABS_FLOOR

        self.online_window_r = []
        self.online_window_cases = []
        self.window_tick = 0
        self.global_w_r_mean = 0.0
        self.global_w_r_count = 0

        self.latest_policy_type = "dqn"
        self.latest_chosen_case = None

    def get_action(self, state, is_training, step=0, visualize=False):
        state_np = np.asarray(state, dtype=np.float32)

        def is_veto(proposed_a: int):
            neg_case = Case.retrieve_negative(self.case_base_neg, state_np, max_dist=self.max_case_dist)
            if (
                neg_case is not None
                and int(neg_case.solution) == int(proposed_a)
                and float(neg_case.trust_value) >= float(self.neg_min_badness)
            ):
                return True, neg_case
            return False, None

        if is_training and np.random.random() < self.epsilon:
            proposed = self.get_action_random()
            veto, neg = is_veto(proposed)
            if veto:
                for _ in range(10):
                    ra = self.get_action_random()
                    if ra != proposed:
                        self.latest_policy_type = "veto_random"
                        self.latest_chosen_case = neg
                        return ra
                self.latest_policy_type = "veto_random"
                self.latest_chosen_case = neg
                return self.get_action_random()
            
            self.latest_policy_type = "random"
            self.latest_chosen_case = None
            return proposed

        # (2) maybe CBR
        if is_training and random.random() < self.p_cbr:
            chosen_case = Case.retrieve(
                self.case_base,
                state_np,
                min_trust=self.min_trust,
                max_dist=self.max_case_dist,
            )
            if chosen_case is not None:
                proposed = int(chosen_case.solution)
                veto, neg = is_veto(proposed)
                if veto:
                    for _ in range(10):
                        ra = self.get_action_random()
                        if ra != proposed:
                            self.latest_policy_type = "veto_random"
                            self.latest_chosen_case = neg
                            return ra
                    self.latest_policy_type = "veto_random"
                    self.latest_chosen_case = neg
                    return self.get_action_random()
                
                self.latest_policy_type = "cbr"
                self.latest_chosen_case = chosen_case
                return proposed

        # (3) DQN greedy
        state_t = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            Q_values = self.actor(state_t, visualize)
            proposed = torch.argmax(Q_values, dim=1).item()

        veto, neg = is_veto(proposed)
        if veto and is_training:
            for _ in range(10):
                ra = self.get_action_random()
                if ra != proposed:
                    self.latest_policy_type = "veto_random"
                    self.latest_chosen_case = neg
                    return ra
            self.latest_policy_type = "veto_random"
            self.latest_chosen_case = neg
            return self.get_action_random()

        self.latest_policy_type = "dqn"
        self.latest_chosen_case = None
        return proposed

    def get_action_random(self):
        return np.random.randint(0, self.action_size)

    def train(self, state, action, reward, state_next, done):
        action = action.long().view(-1,1)
        reward = reward.view(-1,1)
        done = done.view(-1,1)

        with torch.no_grad():
            Q_next = self.actor_target(state_next).max(1, keepdim=True)[0]
            Q_target = reward + (self.discount_factor * Q_next * (1 - done))
        
        Q = self.actor(state).gather(1, action)
        loss = F.smooth_l1_loss(Q, Q_target)

        self.actor_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        # Target update handled slightly differently in this implementation loop,
        # self.iteration is incremented inside _train of OffPolicyAgent
        if self.iteration % self.target_update_frequency == 0:
            self.hard_update(self.actor_target, self.actor)
        return 0, loss.item()
    
    def on_step_end(self, state, action, reward):
        # We process temp cases here so we can hook it into the agent loop 
        state_np = np.asarray(state, dtype=np.float32)
        r_float = float(reward)
        new_case = Case(state_np, action, reward=r_float, reward_mean=r_float)
        self.episode_temp_cases.append(new_case)
        self.online_window_cases.append(new_case)
        
        self.online_window_r.append(r_float)

        if self.latest_policy_type == "veto_random":
            self.add_or_update_negative_case(Case(state_np, action, is_negative=True, reward=reward, reward_mean=reward))
    
    def add_or_update_negative_case(self, new_case: Case):
        self.episode_temp_cases_neg.append(new_case)
        new_key = (tuple(np.round(new_case.problem, 4)), int(new_case.solution))
        for old in self.case_base_neg:
            old_key = (tuple(np.round(old.problem, 4)), int(old.solution))
            if old_key == new_key:
                old.trust_value = min(1.0, old.trust_value + 0.05)
                if new_case.reward_mean >= old.reward_mean:
                    old.reward_mean = new_case.reward_mean
                    old.reward = new_case.reward
                return
        self.case_base_neg.append(new_case)

    def window_tick_step(self, total_steps_in_episode: int):
        self.window_tick += 1

        if self.window_tick % self.window_stride != 0:
            return
        if len(self.online_window_r) < self.window_size:
            return

        w_r = float(np.mean(self.online_window_r[-self.window_size:]))
        window_cases = self.online_window_cases[-self.window_size:]

        cnt = self.global_w_r_count
        mu_prev = self.global_w_r_mean

        eps = 1e-6
        good_window = (
            (cnt >= self.min_windows_for_stats)
            and (w_r > mu_prev + self.win_delta)
            and (w_r > self.win_abs_floor + eps)
        )

        mu_new = (mu_prev * cnt + w_r) / (cnt + 1)
        self.global_w_r_mean = mu_new
        self.global_w_r_count = cnt + 1

        if good_window:
            Case.revise(self.case_base, window_cases, successful_episode=True)
            self.case_base = Case.retain(self.case_base, window_cases, successful_episode=True)

    def episode_end_update(self, success_flag: bool, reward_sum: float):
        if len(self.episode_temp_cases) > 0:
            Case.revise(self.case_base, self.episode_temp_cases, successful_episode=success_flag)
            self.case_base = Case.retain(self.case_base, self.episode_temp_cases, successful_episode=success_flag)

        # Retrospectively add negative cases with linear decay if episode failed
        if not success_flag and len(self.episode_temp_cases) > 0:
            n_cases = min(D2CBRL_NEG_WINDOW_SIZE, len(self.episode_temp_cases))
            #print("Adding/updating negative cases for last {} steps".format(n_cases))
            for steps_backward in range(n_cases):
                c = self.episode_temp_cases[-(steps_backward + 1)]
                badness = D2CBRL_NEG_MAX_BADNESS * (1.0 - (steps_backward / n_cases))
                neg_case = Case(
                    problem_array=c.problem,
                    solution=c.solution,
                    trust_value=badness,
                    is_negative=True,
                    reward=c.reward,
                    reward_mean=c.reward_mean
                )
                self.add_or_update_negative_case(neg_case)

        if len(self.episode_temp_cases_neg) > 0 or len(self.case_base_neg) > 0:
            Case.revise_negative(self.case_base_neg, self.episode_temp_cases_neg, successful_episode=success_flag)
            self.case_base_neg = Case.retain_negative(
                self.case_base_neg, self.episode_temp_cases_neg, successful_episode=success_flag
            )

        # Clear temp episodic stats
        self.episode_temp_cases.clear()
        self.episode_temp_cases_neg.clear()
        self.online_window_r.clear()
        self.online_window_cases.clear()
        self.window_tick = 0
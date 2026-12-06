import numpy as np
 
try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYM = True
except ImportError:
    HAS_GYM = False
 
 
class TrafficSignalEnv:
    """
    Single-intersection traffic signal queue environment.
 
    Approaches:
        0: North-South (NS)
        1: East-West (EW)
 
    Actions:
        0: Hold current phase
        1: Switch phase (triggers a short yellow/clearance interval if allowed)
    """
 
    PHASE_NS = 0
    PHASE_EW = 1
 
    ACTION_HOLD = 0
    ACTION_SWITCH = 1
 
    def __init__(
        self,
        arrival_rates=(0.25, 0.25),   # Expected vehicles arriving per step for (NS, EW)
        departure_rate=1,             # Max vehicles clearing per step on active green approach
        max_queue=30,                 # Queue cap per approach
        min_green_steps=3,            # Minimum steps green must stay active before switching
        clearance_steps=1,            # Steps spent clearing intersection when switching
        switch_penalty=0.5,           # Penalty applied when initiating a phase switch
        max_steps=200,                # Episode horizon
        seed=None,
    ):
        self.arrival_rates = np.array(arrival_rates, dtype=np.float32)
        self.departure_rate = int(departure_rate)
        self.max_queue = int(max_queue)
        self.min_green_steps = int(min_green_steps)
        self.clearance_steps = int(clearance_steps)
        self.switch_penalty = float(switch_penalty)
        self.max_steps = int(max_steps)
 
        self.rng = np.random.default_rng(seed)
 
        # State: [queue_ns, queue_ew, active_phase, time_in_phase, clearance_timer]
        self.state_dim = 5
        self.action_dim = 2
 
        if HAS_GYM:
            self.observation_space = spaces.Box(
                low=0.0,
                high=float(max(self.max_queue, self.max_steps)),
                shape=(self.state_dim,),
                dtype=np.float32,
            )
            self.action_space = spaces.Discrete(self.action_dim)
 
        # Episode state variables
        self.queues = np.zeros(2, dtype=np.int32)
        self.active_phase = self.PHASE_NS
        self.time_in_phase = 0
        self.clearance_timer = 0
        self.current_step = 0
        self.total_switches = 0
        self.total_cleared = 0
 
    def reset(self, seed=None, arrival_rates=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if arrival_rates is not None:
            self.arrival_rates = np.array(arrival_rates, dtype=np.float32)
 
        # Start with small initial queues so early steps have immediate dynamics
        self.queues = self.rng.integers(low=0, high=4, size=2, dtype=np.int32)
        self.active_phase = int(self.rng.integers(low=0, high=2))
        self.time_in_phase = 0
        self.clearance_timer = 0
        self.current_step = 0
        self.total_switches = 0
        self.total_cleared = 0
 
        info = self._get_info(cleared_this_step=0, switched_this_step=False)
        return self._get_obs(), info
 
    def step(self, action):
        action = int(action)
        self.current_step += 1
        switched_this_step = False
        cleared_this_step = 0
 
        # 1. Handle signal phase / clearance logic
        if self.clearance_timer > 0:
            self.clearance_timer -= 1
            self.time_in_phase += 1
            if self.clearance_timer == 0:
                # Complete transition to the opposite phase
                self.active_phase = self.PHASE_EW if self.active_phase == self.PHASE_NS else self.PHASE_NS
                self.time_in_phase = 0
        else:
            if action == self.ACTION_SWITCH and self.time_in_phase >= self.min_green_steps:
                switched_this_step = True
                self.total_switches += 1
                if self.clearance_steps > 0:
                    self.clearance_timer = self.clearance_steps
                else:
                    self.active_phase = self.PHASE_EW if self.active_phase == self.PHASE_NS else self.PHASE_NS
                    self.time_in_phase = 0
            else:
                self.time_in_phase += 1
 
        # 2. Vehicles arrive stochastically (Poisson arrivals)
        arrivals = self.rng.poisson(lam=self.arrival_rates).astype(np.int32)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue)
 
        # 3. Vehicles depart on active green phase (only when not in clearance)
        if self.clearance_timer == 0:
            q_idx = self.active_phase
            departures = min(int(self.queues[q_idx]), self.departure_rate)
            self.queues[q_idx] -= departures
            cleared_this_step = departures
            self.total_cleared += departures
 
        # 4. Compute reward (negative queue pressure + switch penalty + small clearance reward)
        queue_penalty = float(np.sum(self.queues))
        switch_cost = self.switch_penalty if switched_this_step else 0.0
        clearance_bonus = 0.2 * float(cleared_this_step)
 
        reward = -queue_penalty - switch_cost + clearance_bonus
 
        # 5. Termination / truncation
        terminated = False
        truncated = self.current_step >= self.max_steps
 
        obs = self._get_obs()
        info = self._get_info(
            cleared_this_step=cleared_this_step,
            switched_this_step=switched_this_step,
            arrivals=arrivals,
        )
        return obs, reward, terminated, truncated, info
 
    def _get_obs(self):
        return np.array(
            [
                self.queues[0],
                self.queues[1],
                self.active_phase,
                self.time_in_phase,
                self.clearance_timer,
            ],
            dtype=np.float32,
        )
 
    def _get_info(self, cleared_this_step=0, switched_this_step=False, arrivals=None):
        return {
            "step": self.current_step,
            "queue_ns": int(self.queues[0]),
            "queue_ew": int(self.queues[1]),
            "total_queue": int(np.sum(self.queues)),
            "active_phase": int(self.active_phase),
            "time_in_phase": int(self.time_in_phase),
            "clearance_timer": int(self.clearance_timer),
            "cleared_this_step": int(cleared_this_step),
            "switched_this_step": bool(switched_this_step),
            "total_switches": int(self.total_switches),
            "total_cleared": int(self.total_cleared),
            "arrivals": arrivals.tolist() if arrivals is not None else [0, 0],
        }
 
    def render(self, mode="ascii"):
        phase_str = "YELLOW/CLR" if self.clearance_timer > 0 else ("NS GREEN" if self.active_phase == 0 else "EW GREEN")
        if mode == "ascii":
            print(
                f"t={self.current_step:03d} | {phase_str:10s} (dur={self.time_in_phase:02d}) | "
                f"NS Queue: {self.queues[0]:2d} | EW Queue: {self.queues[1]:2d} | "
                f"Cleared: {self.total_cleared:3d} | Switches: {self.total_switches:2d}"
            )
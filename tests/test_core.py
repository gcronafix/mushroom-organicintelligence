import unittest
import numpy as np
from src.env.bio_env import BioInterfaceEnv
from src.model.rewards import RewardFunctions
import yaml

class TestBioEnv(unittest.TestCase):
    def setUp(self):
        # Load a dummy config
        self.config = {
            'experiment': {'max_steps': 10, 'name': 'test'},
            'environment': {'observation_window': 5, 'target_response_pattern': 'static'},
            'stimulation': {
                'min_frequency': 0, 'max_frequency': 10,
                'min_amplitude': 0, 'max_amplitude': 5
            },
            'hardware': {'port': 'COM1', 'baud_rate': 9600, 'timeout': 1, 
                         'safety_limits': {'max_voltage': 5, 'max_current': 1}}
        }
        self.env = BioInterfaceEnv(self.config, mode='simulation')

    def test_step_shape(self):
        action = np.array([0.0, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.assertEqual(obs.shape, (5,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)

    def test_reset(self):
        obs, info = self.env.reset()
        self.assertTrue(np.all(obs == 0))

class TestRewards(unittest.TestCase):
    def test_target_match(self):
        reward = RewardFunctions.target_match(1.0, target=1.0)
        self.assertEqual(reward, 1.0)
        
        reward_bad = RewardFunctions.target_match(0.0, target=1.0)
        self.assertEqual(reward_bad, -1.0)

if __name__ == '__main__':
    unittest.main()

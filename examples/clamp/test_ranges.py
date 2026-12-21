import unittest
from ranges import clamp

class TestClamp(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual([clamp(n, 2, 5) for n in (-1, 2, 3, 5, 9)], [2, 2, 3, 5, 5])

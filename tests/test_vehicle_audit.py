import unittest
from snowlab.metrics import crossing_match
from snowlab.vehicle_audit import stratified_direction
class DirectionAudit(unittest.TestCase):
    def test_opposite_directions_close_in_time(self):
        truth=[{"time_s":1.0,"direction":"up"},{"time_s":1.05,"direction":"down"}]
        pred=[{"time_s":.98,"direction":"down"},{"time_s":1.08,"direction":"up"}]
        self.assertEqual(crossing_match(pred,truth,.2)["direction_match"]["matched"],1)
        self.assertEqual(stratified_direction(pred,truth,.2)["matched"],2)
    def test_unknowns_not_direction_matches(self):
        self.assertEqual(stratified_direction([{"time_s":1,"direction":"unknown"}],[{"time_s":1,"direction":"up"}],.2)["matched"],0)
if __name__=="__main__":unittest.main()

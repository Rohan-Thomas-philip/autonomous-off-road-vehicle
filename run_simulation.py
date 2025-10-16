import json
import numpy as np
from car_simulation import CarSimulation

# Load waypoints from JSON file
with open('waypoints.json', 'r') as f:
    waypoints_data = json.load(f)
    
# Extract the 2D waypoints (ignoring the altitude/Z value)
waypoints = [[point[0], point[1]] for point in waypoints_data['waypoints']]

# Load vehicle and sensor configuration (optional - can be used for modifying parameters)
with open('vehicle_sensor_data.json', 'r') as f:
    config_data = json.load(f)

# Initialize the simulation with the loaded waypoints
sim = CarSimulation(waypoints, use_filter="ekf")

# Run the simulation
sim.run_simulation()

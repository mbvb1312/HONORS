import os
import json
import math

# Save directory
save_dir = r"C:\Users\vicky\Desktop\COME GOOD\labels\labels"

# Make sure directory exists
os.makedirs(save_dir, exist_ok=True)

# Ask number of lanes
num_lanes = int(input("How many lanes are there? "))

lane_data = {}

def compute_angle(x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 360
    return round(angle, 4)

for i in range(1, num_lanes + 1):
    print(f"\n--- Lane {i} ---")
    
    x1 = float(input("Enter ENTRY x coordinate: "))
    y1 = float(input("Enter ENTRY y coordinate: "))
    x2 = float(input("Enter EXIT x coordinate: "))
    y2 = float(input("Enter EXIT y coordinate: "))
    
    angle = compute_angle(x1, y1, x2, y2)
    
    lane_data[f"lane{i}"] = {
        "entry": [x1, y1],
        "exit": [x2, y2],
        "angle_degrees": angle
    }

# Ask filename
filename = input("\nEnter filename (without .json): ")
save_path = os.path.join(save_dir, filename + ".json")

# Save JSON
with open(save_path, "w") as f:
    json.dump(lane_data, f, indent=4)

print("\nSaved successfully at:")
print(save_path)

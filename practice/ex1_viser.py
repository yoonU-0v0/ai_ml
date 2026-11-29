# ===============================================
# BlazePose Motion Data Slicing + Viser
# ===============================================

import pandas as pd
import numpy as np
import time
import viser

# -----------------------------------------------
# 1. Load CSV
# -----------------------------------------------

csv_path = "pose3d_data_1999.csv"
df = pd.read_csv(csv_path)

print("Original data:")
print(df.head())

print("\nNumber of frames:", df["frame"].nunique())
print("Number of landmarks:", df["landmark"].nunique())


# -----------------------------------------------
# 2. Frame Slicing
# -----------------------------------------------

# Example:
# Select the 60th to 98th frames
#
# Python indexing starts from 0.
# 60th frame -> index 59
# 98th frame -> index 97

frames = df["frame"].unique()
selected_frames = frames[:-30]

print("\nSelected frames:")
print(selected_frames)

# Select rows corresponding to the sliced frames
df = df[df["frame"].isin(selected_frames)].copy()


# -----------------------------------------------
# 3. Coordinate Adjustment
# -----------------------------------------------

# Flip Y-axis
df["y"] = -df["y"]
adjusted = []
for f, group in df.groupby("frame"):

    try:
        left_foot_y = group[group["landmark"] == 31]["y"].values[0]
        right_foot_y = group[group["landmark"] == 32]["y"].values[0]

    except IndexError:
        continue

    # Set the lowest foot position as ground
    ground_y = min(left_foot_y, right_foot_y)

    group = group.copy()
    group["y"] = group["y"] - ground_y

    adjusted.append(group)
df = pd.concat(adjusted)


# -----------------------------------------------
# 4. Prepare Motion Data
# -----------------------------------------------

frames = df["frame"].unique()
n_points = df["landmark"].nunique()
print(
    f"\nVisualizing {len(frames)} frames "
    f"with {n_points} landmarks."
)


# -----------------------------------------------
# 5. Start Viser
# -----------------------------------------------

server = viser.ViserServer()
print(
    f"Open browser: http://localhost:{server.get_port()}"
)


# -----------------------------------------------
# BlazePose Skeleton Connections
# -----------------------------------------------

POSE_CONNECTIONS = [

    # Arms
    (11, 12),
    (12, 14),
    (14, 16),

    (11, 13),
    (13, 15),

    # Torso
    (11, 23),
    (12, 24),
    (23, 24),

    # Legs
    (23, 25),
    (25, 27),

    (24, 26),
    (26, 28),

    # Feet
    (27, 29),
    (29, 31),

    (28, 30),
    (30, 32),
]


# -----------------------------------------------
# 6. Ground Grid
# -----------------------------------------------
grid_size = 2.0
grid_spacing = 0.2

x = np.arange(
    -grid_size,
    grid_size + grid_spacing,
    grid_spacing
)

z = np.arange(
    -grid_size,
    grid_size + grid_spacing,
    grid_spacing
)

vertical_lines = np.array([
    [[xi, 0, -grid_size],
     [xi, 0, grid_size]]
    for xi in x
])

horizontal_lines = np.array([
    [[-grid_size, 0, zi],
     [grid_size, 0, zi]]
    for zi in z
])

grid_lines = np.concatenate(
    [vertical_lines, horizontal_lines],
    axis=0
)

grid_colors = np.tile(
    np.array([[0.8, 0.8, 0.8]]),
    (len(grid_lines), 2, 1)
)

server.scene.add_line_segments(
    name="/ground_grid",
    points=grid_lines,
    colors=grid_colors,
    line_width=2.0,
)


# -----------------------------------------------
# 7. Create Pose Objects
# -----------------------------------------------

init_pts = np.zeros((n_points, 3))

init_colors = np.tile(
    np.array([[0.2, 0.7, 1.0]]),
    (n_points, 1)
)

pose_points = server.scene.add_point_cloud(
    name="/pose_points",
    points=init_pts,
    colors=init_colors,
    point_size=0.03,
)

seg_points = np.zeros(
    (len(POSE_CONNECTIONS), 2, 3)
)

seg_colors = np.tile(
    np.array([[1.0, 0.8, 0.2]]),
    (len(POSE_CONNECTIONS), 2, 1)
)

pose_lines = server.scene.add_line_segments(
    name="/pose_lines",
    points=seg_points,
    colors=seg_colors,
    line_width=3.0,
)


# -----------------------------------------------
# 8. Play Sliced Motion
# -----------------------------------------------

try:

    while True:

        for f in frames:

            sub = (
                df[df["frame"] == f]
                .sort_values("landmark")
            )

            pts = sub[
                ["x", "y", "z"]
            ].to_numpy()

            pts[:, 2] *= -1

            pose_points.points = pts

            seg_points = np.array([
                [pts[a], pts[b]]
                for (a, b) in POSE_CONNECTIONS
            ])

            pose_lines.points = seg_points

            time.sleep(1 / 30)

except KeyboardInterrupt:

    print("Visualization stopped.")
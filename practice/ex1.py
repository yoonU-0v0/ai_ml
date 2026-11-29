import torch as th
import numpy as np
import mediapipe as mp

print(th.__version__)
print(np.__version__)
print(mp.__version__)
th.random.manual_seed(1024)
np.random.seed(1024)

# Motion Data
tensor_motion = th.rand([100,25,3])
print(tensor_motion.shape)

np_motion = np.random.normal(1,2,[100,25,3]) # mean=1 , standard deviation=2 , size=(100,25,3)
print(np_motion.shape) 

trs_np_tensor = th.from_numpy(np_motion)
print(trs_np_tensor.shape)
# print(np_motion - trs_np_tensor) # Error! these are different variables in numpy and pytorch, respectively

# Slicing
print(f"the shape : {tensor_motion[0].shape}")
print(f"the shape of tensor_motion[0,10] : {tensor_motion[0,10].shape}")

# TODO Tensor indexing starts at 0. For example, the 1st frame has index 0.
print(f"What is the pose of 8th frame? : {tensor_motion[7]}")
print(f"What is the position of the 13th joint in the last frame? : { tensor_motion[-1,12]}")
print(f"What is the motion sequence from the 13th frame to the last frame? : {tensor_motion[12:]}")
print(f"What is the second to 10th joint sequence from 60 frame to the 98 th frame? : {tensor_motion[59:98,1:11]}")
print(f"What is the second to 10th joint sequence from 60 frame to the 98 th frame? : {tensor_motion[59:-2,1:11]}")

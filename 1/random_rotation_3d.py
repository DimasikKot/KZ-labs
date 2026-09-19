from scipy.spatial.transform import Rotation

def random_rotation_3d():
    return Rotation.random().as_matrix()
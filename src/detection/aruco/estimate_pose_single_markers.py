import numpy as np
import cv2

def estimate_pose_single_markers(corners, marker_length, camera_matrix, dist_coeffs):
    """
    Alternative to the deprecated aruco.estimatePoseSingleMarkers.
    """
    # Define the 3D coordinates of the marker corners in the marker's coordinate system
    # The marker is centered at (0,0,0) on the XY plane
    obj_points = np.array([
        [-marker_length / 2,  marker_length / 2, 0],
        [ marker_length / 2,  marker_length / 2, 0],
        [ marker_length / 2, -marker_length / 2, 0],
        [-marker_length / 2, -marker_length / 2, 0]
    ], dtype=np.float32)

    rvecs = []
    tvecs = []

    for corner in corners:
        _, rvec, tvec = cv2.solvePnP(obj_points, corner, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        rvecs.append(rvec)
        tvecs.append(tvec)

    return np.array(rvecs), np.array(tvecs)
import cv2.aruco as aruco
import cv2
import numpy as np
import glob

from src.detection.aruco.enum_aruco import ArucoEnum

'''
Reference: https://medium.com/perceptron-perspectives/camera-calibration-explained-enhancing-accuracy-in-computer-vision-applications-8ad1494cc5f2
         https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html   

1. Prepare calibration target: chessboard pattern;
2. Capture images of the chessboard pattern from different angles and distances;
3. Detect corners;
4. Calculate parameters: using detected corners and known dimensions of the squares, compute intrinsic and extrinsic parameters;
5. Reprojection error to assess accuracy of the calibration;
6. Save calibration parameters: save intrinsic and extrinsic parameters for later use in camera applications.
'''

def load_camera_params(npz_path: str) -> dict:
      '''
      Load camera parameters from a .npz file.
      
      Args:
         npz_path (str): path to .npz file containing camera parameters.
         
      Returns:
         dict: dictionary containing camera matrix, distortion coefficients, rotation vectors, and translation vectors.
      '''
      
      if not npz_path.endswith('.npz'):
         raise ValueError("The provided path must be a .npz file.")
      if not glob.glob(npz_path):
         raise FileNotFoundError(f"No file found at the specified path: {npz_path}")
      if not npz_path:
         raise ValueError("The provided path is empty.")
      
      with np.load(npz_path) as data:
         camera_matrix = data['camera_matrix']
         dist_coeffs = data['dist_coeffs']
         rvecs = data['rvecs']
         tvecs = data['tvecs']
      
      return {
         'camera_matrix': camera_matrix,
         'dist_coeffs': dist_coeffs,
         'rvecs': rvecs,
         'tvecs': tvecs
      }

def save_camera_params(npz_path: str, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, rvecs: list, tvecs: list) -> None:
   '''
   Save camera parameters to a .npz file.
   Args:
      npz_path (str): path to save the .npz file.
      camera_matrix (np.ndarray): Camera matrix from calibration.
      dist_coeffs (np.ndarray): Distortion coefficients from calibration.
      rvecs (list): Rotation vectors from calibration.
      tvecs (list): Translation vectors from calibration.
   '''

   np.savez(npz_path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, rvecs=rvecs, tvecs=tvecs)

def reprojection_error(object_points: list, image_points: list, rvecs: list, tvecs: list, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> float:
   '''
   Calculate the reprojection error for camera calibration.
   
   Args:
      object_points (list): List of 3D points in the real world.
      image_points (list): List of 2D points in the image plane.
      rvecs (list): Rotation vectors from calibration.
      tvecs (list): Translation vectors from calibration.
      camera_matrix (np.ndarray): Camera matrix from calibration.
      dist_coeffs (np.ndarray): Distortion coefficients from calibration.
      
   Returns:
      float: The average reprojection error.
   '''
   mean_error = 0
   
   for i in range(len(object_points)):
      imgpoints2, _ = cv2.projectPoints(object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
      error = cv2.norm(image_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2) # euclidean distance
      mean_error += error
      
   mean_error /= len(object_points)
      
   if mean_error > 1:
      print(f"Reprojection error is too high: {mean_error:.2f} pixels. Please check the calibration process.")
      print("Possible causes:")
      print("1. Poor quality images (blurry, low resolution).")
      print("2. Low number of images or insufficient variation in angles/distances.")
      print("3. Incorrect chessboard size or pattern.")
      return None
   
   return mean_error

# TO-DO: Implement undistortion function

def camera_calibration(
    images_path: str, 
    npz_path: str = 'assets/output/camera_params.npz', 
    chessboard_size: tuple = (9, 6),
    images_extension: str = 'jpg', 
    charuco: bool = False,
    aruco_dict_type: int = ArucoEnum.DICT_6X6_50.value,
    square_length: float = 0.03, 
    marker_length: float = 0.02 
) -> dict:
    '''
    Camera calibration using chessboard or charuco patterns.
      Args:
         images_path (str): Path to the folder containing calibration images.
         npz_path (str): Path to save/load the camera parameters (.npz file).
         chessboard_size (tuple): Number of inner corners per chessboard row and column (columns, rows).
         images_extension (str): Extension of the calibration images (e.g., 'jpg', 'png').
         charuco (bool): Whether to use Charuco board for calibration instead of a regular chessboard.
         aruco_dict_type (int): Predefined ArUco dictionary type for Charuco board.
         square_length (float): Length of the squares in the Charuco board (in meters).
         marker_length (float): Length of the ArUco markers in the Charuco board (in meters).
      Returns:
         dict: A dictionary containing the camera matrix, distortion coefficients, rotation vectors, and translation vectors from the calibration process.
    '''

    npz_path = npz_path.replace('.npz', f'_{images_path.split("/")[-1]}.npz')
    
    if glob.glob(npz_path):
        camera_params = load_camera_params(npz_path)
        if camera_params:
            print("Camera parameters already exist. Skipping calibration.")
            return camera_params
    
    all_object_points = [] 
    all_image_points = []  
    
    try:
        images = glob.glob(f"{images_path}/*.{images_extension}")
        images.sort()
    except Exception as e:
        raise FileNotFoundError(f"Error accessing images in {images_path}: {str(e)}")
    
    if not images:
        raise ValueError(f"No images found in {images_path} with extension {images_extension}. Please check the path and file extension.")

    if charuco:
        dictionary = cv2.aruco.getPredefinedDictionary(ArucoEnum(aruco_dict_type).value)
        
        # CharucoBoard expects number of squares, which is one more than the number of inner corners (used in chessboard)
        charuco_squares = (chessboard_size[0] + 1, chessboard_size[1] + 1)
        board = cv2.aruco.CharucoBoard(charuco_squares, square_length, marker_length, dictionary)

        #board.setLegacyPattern(True)
        
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR 
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        
        charuco_params = cv2.aruco.CharucoParameters()
        charuco_detector = cv2.aruco.CharucoDetector(board, charuco_params, params)
        
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        objp = np.zeros((chessboard_size[1] * chessboard_size[0], 3), np.float32)
        objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    
    image_size = None

    for i, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None: continue
        
        if image_size is None:
            image_size = img.shape[:2][::-1]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if charuco:
            charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)

            # Debug
            if marker_ids is not None and len(marker_ids) > 0:
               img_debug = cv2.aruco.drawDetectedMarkers(img.copy(), marker_corners, marker_ids)
               
               if charuco_corners is not None and len(charuco_corners) > 0:
                   img_debug = cv2.aruco.drawDetectedCornersCharuco(img_debug, charuco_corners, charuco_ids, (0, 255, 0))
               
               scale_factor = 1000 / img_debug.shape[1]
               if scale_factor < 1:
                   img_debug = cv2.resize(img_debug, (0, 0), fx=scale_factor, fy=scale_factor)
                   
               cv2.imshow("Debug Detect", img_debug)
               cv2.waitKey(0)
            
            if charuco_ids is not None and len(charuco_ids) > 4:
                obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)
                
                all_object_points.append(obj_points)
                all_image_points.append(img_points)
                print(f"[{i+1}/{len(images)}] Charuco detected: {fname} (Corners: {len(charuco_ids)})")

                cv2.aruco.drawDetectedCornersCharuco(img, charuco_corners, charuco_ids, (0, 255, 0))
                cv2.imshow("Charuco Corners", img)
                cv2.waitKey(0)
            else:
                print(f"[{i+1}/{len(images)}] Failed to detect Charuco board: {fname} (Detected corners: {len(charuco_ids) if charuco_ids is not None else 0})")
        else:
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, 
                         cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
            
            if ret:
                all_object_points.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                all_image_points.append(corners2)
                print(f"[{i+1}/{len(images)}] Chessboard detected: {fname}")

                #cv2.drawChessboardCorners(img, chessboard_size, corners2, ret)
                # resize and window for better visualization
                #scale_factor = 1000 / img.shape[1]
                #if scale_factor < 1:
                #    img = cv2.resize(img, (0, 0), fx=scale_factor, fy=scale_factor)
                #cv2.imshow("Chessboard Corners", img)  
                #cv2.waitKey(500)
            else:
                print(f"[{i+1}/{len(images)}] Failed to detect Chessboard: {fname}")

    cv2.destroyAllWindows()
    
    if not all_object_points:
        raise ValueError("No valid calibration images found. Please check the images and ensure the calibration pattern is clearly visible.")
        
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_object_points, all_image_points, image_size, None, None
    )

    if not ret:
        raise RuntimeError("Calibration failed. Please check the input images and parameters.")
    
    print("Calibration completed successfully.")
    print(f"Camera Matrix:\n{camera_matrix}")
    print(f"Distortion Coefficients:\n{dist_coeffs.ravel()}")
    print(f"Rotation Vectors:\n{rvecs}")
    print(f"Translation Vectors:\n{tvecs}")
    print(f"RMS re-projection error: {ret:.4f} pixels")
    
    # mean_error = reprojection_error(all_object_points, all_image_points, rvecs, tvecs, camera_matrix, dist_coeffs)
    # if mean_error:
    #  print(f"Mean reprojection error: {mean_error:.4f} pixels")
    
    save_camera_params(npz_path, camera_matrix, dist_coeffs, rvecs, tvecs)

    return {
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'rvecs': rvecs,
        'tvecs': tvecs
    }
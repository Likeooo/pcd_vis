"""
Point Cloud Visualization Tool for Windows

This script visualizes point clouds along with camera frustums and bounding boxes.
It's designed to run on Windows systems with GUI support.

Features:
- Display 3D point clouds
- Visualize camera frustums (viewing pyramids)
- Show workspace bounding boxes
- Support for single or multiple frame visualization
- Extract and print point cloud statistics

Author: AGIBot Team
Date: 2024
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass

import open3d as o3d
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """Configuration for point cloud visualization."""
    
    # File paths
    task_id: str = "agibot_task_356"
    assets_dir: str = "assets"
    
    # Visualization parameters
    frustum_scale: float = 0.3
    coord_frame_size: float = 0.3
    bbox_color: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # Red
    frustum_color: Tuple[float, float, float] = (0.0, 1.0, 1.0)  # Cyan
    
    # Camera parameters (for fallback if not in file)
    default_image_width: int = 848
    default_image_height: int = 480
    
    # Frame indices to visualize (None = auto-detect all available)
    frame_indices: Optional[List[int]] = None


def create_camera_frustum(
    intrinsics: np.ndarray,
    image_width: int,
    image_height: int,
    cam_to_world: np.ndarray,
    frustum_scale: float = 0.1,
    frustum_color: Tuple[float, float, float] = (0, 1, 1)
) -> o3d.geometry.TriangleMesh:
    """
    Create camera frustum (viewing pyramid) geometry.
    
    Constructs a 3D representation of the camera's field of view as a pyramid,
    showing what the camera can see in the world coordinate system.
    
    Args:
        intrinsics: Camera intrinsics [fx, fy, ppx, ppy], shape (4,)
        image_width: Image width in pixels
        image_height: Image height in pixels
        cam_to_world: Camera-to-world transformation matrix, shape (4, 4)
        frustum_scale: Scale factor for frustum depth
        frustum_color: RGB color tuple (0-1 range)
    
    Returns:
        frustum: Open3D TriangleMesh representing the camera frustum
    """
    fx, fy, ppx, ppy = intrinsics
    
    # Camera coordinate system corner points at frustum_scale distance
    z = frustum_scale
    corners_image = np.array([
        [0, 0, 1],
        [image_width, 0, 1],
        [image_width, image_height, 1],
        [0, image_height, 1]
    ], dtype=np.float32)
    
    # Reproject to 3D (camera coordinate frame)
    corners_3d = np.zeros((4, 3))
    for i in range(4):
        x_img, y_img = corners_image[i, 0], corners_image[i, 1]
        corners_3d[i, 0] = (x_img - ppx) * z / fx
        corners_3d[i, 1] = (y_img - ppy) * z / fy
        corners_3d[i, 2] = z
    
    # Camera origin
    camera_origin = np.array([0, 0, 0])
    
    # Construct vertices: camera origin + 4 corner points
    vertices = np.vstack([
        camera_origin,  # Vertex 0: camera origin
        corners_3d      # Vertices 1-4: four corner points
    ])
    
    # Construct triangle faces (pyramid)
    triangles = np.array([
        [0, 1, 2],  # Right face
        [0, 2, 3],  # Bottom face
        [0, 3, 4],  # Left face
        [0, 4, 1],  # Top face
        [1, 2, 3],  # Back face (rectangle)
        [1, 3, 4]
    ])
    
    # Create mesh
    frustum = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles)
    )
    
    # Set color
    frustum.paint_uniform_color(frustum_color)
    
    # Apply camera extrinsic transformation (cam_to_world)
    frustum.transform(cam_to_world)
    
    return frustum


def convert_extrinsics_to_matrix(extrinsics: np.ndarray) -> np.ndarray:
    """
    Convert extrinsics from [R(9), t(3)] or (4,4) to 4x4 transformation matrix.
    
    Args:
        extrinsics: Either shape (12,) as [R_flattened, t] or (4,4) matrix
    
    Returns:
        cam_to_world: 4x4 transformation matrix
    """
    if extrinsics.ndim == 1 and len(extrinsics) == 12:
        R = extrinsics[:9].reshape(3, 3)
        t = extrinsics[9:12]
    elif extrinsics.ndim == 2 and extrinsics.shape == (4, 4):
        return extrinsics
    else:
        raise ValueError(f"Unexpected extrinsics shape: {extrinsics.shape}")
    
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = R
    cam_to_world[:3, 3] = t
    
    return cam_to_world


def estimate_image_size(intrinsics: np.ndarray) -> Tuple[int, int]:
    """
    Estimate image resolution from intrinsic parameters.
    
    Args:
        intrinsics: Camera intrinsics [fx, fy, ppx, ppy]
    
    Returns:
        (width, height): Estimated image dimensions
    """
    width = int(2 * intrinsics[2])   # ppx * 2
    height = int(2 * intrinsics[3])  # ppy * 2
    
    return width, height


def print_point_cloud_statistics(pcd: o3d.geometry.PointCloud) -> None:
    """
    Extract and print point cloud statistics.
    
    Args:
        pcd: Open3D PointCloud object
    """
    num_points = len(pcd.points)
    max_bound = pcd.get_max_bound()
    min_bound = pcd.get_min_bound()
    center = pcd.get_center()
    
    logger.info(f"Point count: {num_points}")
    logger.info(f"Max bound (x, y, z): {max_bound}")
    logger.info(f"Min bound (x, y, z): {min_bound}")
    logger.info(f"Center position: {center}")
    logger.info(f"Spatial extent: "
                f"x=[{min_bound[0]:.3f}, {max_bound[0]:.3f}], "
                f"y=[{min_bound[1]:.3f}, {max_bound[1]:.3f}], "
                f"z=[{min_bound[2]:.3f}, {max_bound[2]:.3f}]")


def visualize_with_custom_view(geometries: List) -> None:
    """
    Visualize geometries with custom camera view looking along the X axis.
    
    The camera is positioned to view the world from the Y-Z plane,
    looking towards the positive X direction.
    
    Args:
        geometries: List of Open3D geometry objects to visualize
    """
    # 创建可视化对象
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # 添加几何体
    for geometry in geometries:
        vis.add_geometry(geometry)

    # 获取实时控制器并设置视角
    # 视角：从Y-Z平面向X轴方向看（即观看者在X轴的负方向）
    ctr = vis.get_view_control()

    # 获取点云的中心和范围，用于计算合适的相机距离
    center = geometries[0].get_center()
    bounds = geometries[0].get_axis_aligned_bounding_box()
    extent = bounds.get_extent()
    max_extent = np.max(extent)

    # 设置相机的视点：从Y-Z平面的远处看向原点
    # 相机位置：(-distance, center_y, center_z)，即在X轴负方向
    camera_distance = max_extent * 2
    camera_eye = np.array([center[0] - camera_distance, center[1], center[2]])  # 从左边看
    camera_lookat = center  # 看向中心
    camera_up = np.array([0, 0, 1])  # Z轴向上

    ctr.set_lookat(camera_lookat)
    ctr.set_front(camera_eye - camera_lookat)  # 视线方向
    ctr.set_up(camera_up)
    ctr.set_zoom(0.8)

    vis.run()
    vis.destroy_window()


def discover_available_frames(
    task_id: str,
    assets_dir: str
) -> List[int]:
    """
    Discover all available frames by scanning for point cloud files.
    
    Args:
        task_id: Task identifier
        assets_dir: Assets directory path
    
    Returns:
        frames: Sorted list of available frame indices
    """
    assets_path = Path(assets_dir)
    pattern = f"{task_id}_frame_*.ply"
    
    frames = []
    for file_path in assets_path.glob(pattern):
        # Extract frame number from filename
        # Format: {task_id}_frame_{frame_id:04d}_point_cloud.ply
        parts = file_path.stem.split('_')
        if 'frame' in parts:
            frame_idx = parts[parts.index('frame') + 1]
            try:
                frames.append(int(frame_idx))
            except ValueError:
                logger.warning(f"Could not parse frame index from: {file_path.name}")
    
    return sorted(set(frames))


def load_frame_data(
    task_id: str,
    assets_dir: str,
    frame_index: int
) -> Tuple[o3d.geometry.PointCloud, np.ndarray, np.ndarray, str]:
    """
    Load all data for a specific frame.
    
    Args:
        task_id: Task identifier
        assets_dir: Assets directory path
        frame_index: Frame index to load
    
    Returns:
        pcd: Open3D PointCloud object
        intrinsics: Camera intrinsics [fx, fy, ppx, ppy]
        extrinsics: Camera extrinsics
        frame_id: Formatted frame identifier string
    """
    frame_id = f"{task_id}_frame_{frame_index:04d}"
    assets_path = Path(assets_dir)
    
    # Load point cloud
    pcd_path = assets_path / f"{frame_id}_point_cloud.ply"
    if not pcd_path.exists():
        raise FileNotFoundError(f"Point cloud file not found: {pcd_path}")
    
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    logger.info(f"Loaded point cloud: {pcd_path}")
    
    # Load intrinsics
    intrinsics_path = assets_path / f"{frame_id}_intrinsics.npy"
    if not intrinsics_path.exists():
        raise FileNotFoundError(f"Intrinsics file not found: {intrinsics_path}")
    
    intrinsics = np.load(intrinsics_path)
    logger.info(f"Loaded intrinsics: {intrinsics}")
    
    # Load extrinsics
    extrinsics_path = assets_path / f"{frame_id}_extrinsics.npy"
    if not extrinsics_path.exists():
        raise FileNotFoundError(f"Extrinsics file not found: {extrinsics_path}")
    
    extrinsics = np.load(extrinsics_path)
    logger.info(f"Loaded extrinsics shape: {extrinsics.shape}")
    
    return pcd, intrinsics, extrinsics, frame_id


def visualize_frame(
    task_id: str,
    assets_dir: str,
    frame_index: int,
    config: VisualizationConfig
) -> None:
    """
    Visualize a single frame with point cloud, camera frustum, and bounding box.
    
    Args:
        task_id: Task identifier
        assets_dir: Assets directory path
        frame_index: Frame index to visualize
        config: Visualization configuration
    """
    logger.info("=" * 70)
    logger.info(f"Visualizing frame {frame_index}")
    logger.info("=" * 70)
    
    try:
        # Load frame data
        pcd, intrinsics, extrinsics, frame_id = load_frame_data(
            task_id, assets_dir, frame_index
        )
        
        # Convert extrinsics to 4x4 matrix
        cam_to_world = convert_extrinsics_to_matrix(extrinsics)
        
        # Estimate image size
        image_width, image_height = estimate_image_size(intrinsics)
        
        # Build geometry list
        geometries = [pcd]
        
        # Add coordinate frame
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=config.coord_frame_size,
            origin=[0, 0, 0]
        )
        geometries.append(axes)
        
        # # Add camera frustum
        # if len(intrinsics) == 9:
        #     intrinsics = [intrinsics[0], intrinsics[4], intrinsics[2], intrinsics[5]]  # fx, fy, ppx, ppy
        # camera_frustum = create_camera_frustum(
        #     intrinsics,
        #     image_width,
        #     image_height,
        #     cam_to_world,
        #     frustum_scale=config.frustum_scale,
        #     frustum_color=config.frustum_color
        # )
        # geometries.append(camera_frustum)
        # logger.info(f"Added camera frustum (cyan pyramid)")
        
        # Load and add bounding box if available
        voxel_bounds_path = Path(assets_dir) / f"{task_id}_voxel_bounds.npy"
        if voxel_bounds_path.exists():
            voxel_bounds = np.load(voxel_bounds_path, allow_pickle=True)
            print(voxel_bounds)
            if len(voxel_bounds) == 2:
                min_b, max_b = voxel_bounds
                bbox = o3d.geometry.AxisAlignedBoundingBox(
                    min_bound=min_b,
                    max_bound=max_b
                )
                bbox.color = config.bbox_color
                geometries.append(bbox)
                logger.info(f"Added bounding box (red frame)")
            else:
                logger.warning(f"Voxel bounds format unexpected: {voxel_bounds}")
        
        # Print statistics
        print_point_cloud_statistics(pcd) 
        
        # Print camera information
        logger.info(f"Image resolution: {image_width} x {image_height}")
        logger.info(f"Camera position (cam_to_world): {cam_to_world[:3, 3]}")
        logger.info(f"Camera intrinsics: fx={intrinsics[0]:.2f}, "
                   f"fy={intrinsics[1]:.2f}, "
                   f"ppx={intrinsics[2]:.2f}, "
                   f"ppy={intrinsics[3]:.2f}")
        
        # Visualize with custom camera view looking along X axis
        logger.info("Opening 3D visualization window...")
        visualize_with_custom_view(geometries)
        
    except Exception as e:
        logger.error(f"Error visualizing frame {frame_index}: {e}", exc_info=True)


def main(config: Optional[VisualizationConfig] = None) -> None:
    """
    Main visualization function.
    
    Supports single or multiple frame visualization.
    If frame_indices not specified, auto-detects all available frames.
    
    Args:
        config: Visualization configuration
    """
    if config is None:
        config = VisualizationConfig()
    
    logger.info(f"Starting point cloud visualization for {config.task_id}")
    
    # Determine frames to visualize
    if config.frame_indices is None or len(config.frame_indices) == 0:
        available_frames = discover_available_frames(
            config.task_id,
            config.assets_dir
        )
        if not available_frames:
            logger.error(f"No point cloud files found for {config.task_id} "
                        f"in {config.assets_dir}")
            return
        config.frame_indices = available_frames
        logger.info(f"Auto-detected available frames: {config.frame_indices}")
    
    # Visualize each frame
    for frame_index in config.frame_indices:
        try:
            visualize_frame(
                config.task_id,
                config.assets_dir,
                frame_index,
                config
            )
        except Exception as e:
            logger.error(f"Failed to visualize frame {frame_index}: {e}")
            continue
    
    logger.info("=" * 70)
    logger.info("Visualization complete")


if __name__ == "__main__":
    # Example 1: Single frame visualization (new naming convention)
    config_single = VisualizationConfig(
        task_id="agibot_task_356",
        assets_dir="assets",
        frame_indices=[0]  # Specify frame index
    )
    
    # Example 2: Multiple frames visualization
    # Uncomment to visualize multiple frames
    # config_multi = VisualizationConfig(
    #     task_id="agibot_task_356",
    #     assets_dir="assets",
    #     frame_indices=[0, 5, 10]  # Specify frame indices
    # )
    # main(config_multi)
    
    # Example 3: Auto-detect all available frames
    # Uncomment to auto-detect all frames
    # config_auto = VisualizationConfig(
    #     task_id="agibot_task_356",
    #     assets_dir="assets",
    #     frame_indices=None  # Auto-detect
    # )
    # main(config_auto)
    
    main(config_single)
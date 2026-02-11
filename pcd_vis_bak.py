# 这个脚本用于可视化点云数据以及相机位置和视锥体，人眼验证bbox是否正确覆盖了点云范围。请确保你已经安装了Open3D库，并且在当前目录下有对应的PLY和Numpy文件。
# 注意：这个文件应该复制到windows系统上运行，因为它使用了Open3D的可视化功能，Linux系统可能需要额外配置显示环境。

import open3d as o3d
import numpy as np

def create_camera_frustum(intrinsics, image_width, image_height, cam_to_world, frustum_scale=0.1):
    """
    创建相机的视锥体 (frustum) 几何体
    
    Args:
        intrinsics: [fx, fy, ppx, ppy] 相机内参
        image_width, image_height: 图像分辨率
        cam_to_world: 4x4 变换矩阵 (cam_to_world)
        frustum_scale: 视锥体大小缩放因子
    
    Returns:
        o3d.geometry.TriangleMesh: 相机视锥体网格
    """
    fx, fy, ppx, ppy = intrinsics
    
    # 相机坐标系中的四个角点（在中心的距离处）
    # 图像四个角的归一化坐标
    z = frustum_scale
    corners_image = np.array([
        [0, 0, 1],
        [image_width, 0, 1],
        [image_width, image_height, 1],
        [0, image_height, 1]
    ], dtype=np.float32)
    
    # 反投影到3D (相机坐标系)
    corners_3d = np.zeros((4, 3))
    for i in range(4):
        x_img, y_img = corners_image[i, 0], corners_image[i, 1]
        corners_3d[i, 0] = (x_img - ppx) * z / fx
        corners_3d[i, 1] = (y_img - ppy) * z / fy
        corners_3d[i, 2] = z
    
    # 相机原点
    camera_origin = np.array([0, 0, 0])
    
    # 构造顶点：相机原点 + 4个角点
    vertices = np.vstack([
        camera_origin,  # 顶点 0：相机原点
        corners_3d      # 顶点 1-4：四个角点
    ])
    
    # 构造三角形面 (金字塔)
    triangles = np.array([
        [0, 1, 2],  # 右侧面
        [0, 2, 3],  # 底部面
        [0, 3, 4],  # 左侧面
        [0, 4, 1],  # 顶部面
        [1, 2, 3],  # 后面（矩形）
        [1, 3, 4]
    ])
    
    # 创建网格
    frustum = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles)
    )
    
    # 设置颜色（青色）
    frustum.paint_uniform_color([0, 1, 1])
    
    # 应用相机外参变换 (cam_to_world)
    frustum.transform(cam_to_world)
    
    return frustum

# 读取文件
task_id = "agibot_task_356"  # 替换为你的任务ID或文件前缀
pcd = o3d.io.read_point_cloud(f"assets/{task_id}_point_cloud_visualization.ply") 
# 如果是带面片的模型，使用 o3d.io.read_triangle_mesh
voxel_bounds= np.load(f"assets/{task_id}_voxel_bounds.npy", allow_pickle=True) 
intrinsics = np.load(f"assets/{task_id}_intrinsics.npy") # fx, fy, ppx, ppy
extrinsics = np.load(f"assets/{task_id}_extrinsics.npy") # cam_to_world 变换 ，R(9), t(3)

# 将外参转换为 4x4 变换矩阵
R = np.array(extrinsics[:9]).reshape(3, 3)
t = np.array(extrinsics[9:12]).reshape(3, 1)
cam_to_world = np.eye(4)
cam_to_world[:3, :3] = R
cam_to_world[:3, 3] = t.flatten()

# 图像分辨率 (如果不确定，可以根据内参估计或手动设置)
image_width = int(2 * intrinsics[2])  # ppx * 2
image_height = int(2 * intrinsics[3])  # ppy * 2

pcds = [pcd]

# 创建坐标轴
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
geometries = pcds + [axes]

# # 创建相机可视化
# print("intrinsics:", intrinsics) # 内参的形式有可能是[fx, fy, ppx, ppy]，也有可能是一个3x3矩阵的展平形式
# print("extrinsics (cam_to_world):", cam_to_world)
# if len(intrinsics) == 9:
#     intrinsics = [intrinsics[0], intrinsics[4], intrinsics[2], intrinsics[5]]  # fx, fy, ppx, ppy
# camera_frustum = create_camera_frustum(intrinsics, image_width, image_height, cam_to_world, frustum_scale=0.3)
# geometries.append(camera_frustum)

# 如果有 Voxel 范围，画个框
if voxel_bounds.all() is not None:
    min_b, max_b = voxel_bounds
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_b, max_bound=max_b)
    bbox.color = (1, 0, 0) # 红色框
    geometries.append(bbox)

# 可视化 - 使用Visualizer来控制视角
print("相机可视化已添加(青色金字塔)")
print(f"图像分辨率: {image_width} x {image_height}")
print(f"相机位置 (cam_to_world): {cam_to_world[:3, 3]}")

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
center = pcd.get_center()
bounds = pcd.get_axis_aligned_bounding_box()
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

# 1. 获取点数
num_points = len(pcd.points)
print(f"点云数量: {num_points}")

# 2. 获取坐标范围 (Bounding Box)
max_bound = pcd.get_max_bound()
min_bound = pcd.get_min_bound()
print(f"最大坐标 (x, y, z): {max_bound}")
print(f"最小坐标 (x, y, z): {min_bound}")

# 3. 计算中心点
center = pcd.get_center()
print(f"中心点位置: {center}")
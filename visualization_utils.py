import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def get_surface_voxels(grid):
    filled = grid.astype(bool)
    padded = np.pad(filled, 1, mode='constant', constant_values=0)
    surface = filled & (
        ~padded[:-2, 1:-1, 1:-1] | ~padded[2:, 1:-1, 1:-1]  |
        ~padded[1:-1, :-2, 1:-1] | ~padded[1:-1, 2:, 1:-1]  |
        ~padded[1:-1, 1:-1, :-2] | ~padded[1:-1, 1:-1, 2:]
    )
    return surface

def draw_3d_aircraft(ax, center, heading_vec=None, size=2.0, color='#00ff00'):

    # 1. 기본 모델 (기수가 +x 방향을 향함)
    # 코(Nose), 꼬리왼쪽(L), 꼬리오른쪽(R), 꼬리위(Top)
    # 길쭉한 델타익 형태
    scale = size / 2.0
    v = np.array([
        [ 2.0,  0.0,  0.0], # 0: Nose
        [-1.0,  1.5, -0.2], # 1: Wing L
        [-1.0, -1.5, -0.2], # 2: Wing R
        [-1.0,  0.0,  0.8], # 3: Tail Top (Vertical Stabilizer)
        [-1.0,  0.0, -0.5], # 4: Body Bottom
    ]) * scale

    # 2. 회전 (Heading 정렬)
    if heading_vec is not None and np.linalg.norm(heading_vec) > 1e-6:
        # 목표 방향 벡터 (정규화)
        target = heading_vec / np.linalg.norm(heading_vec)
        current = np.array([1.0, 0.0, 0.0]) # 기본 모델 방향 (+x)
        
        # 회전축과 각도 계산
        if not np.allclose(target, current):
            axis = np.cross(current, target)
            if np.linalg.norm(axis) < 1e-6: # 180도 반대인 경우
                axis = np.array([0.0, 0.0, 1.0])
            
            axis = axis / np.linalg.norm(axis)
            angle = np.arccos(np.clip(np.dot(current, target), -1.0, 1.0))
            
            # 로드리게스 회전 공식 (Rodrigues' rotation formula)
            K = np.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0]
            ])
            R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
            
            # 모든 정점에 회전 적용
            v = (R @ v.T).T

    # 3. 이동 (위치 설정)
    v = v + center

    # 4. 면 구성 (Vertices to Faces)
    verts = [
        [v[0], v[1], v[3]], # 몸통 좌측 상부
        [v[0], v[2], v[3]], # 몸통 우측 상부
        [v[0], v[1], v[4]], # 몸통 좌측 하부
        [v[0], v[2], v[4]], # 몸통 우측 하부
        [v[1], v[2], v[4]], # 뒤쪽 덮개 (엔진부)
        [v[1], v[2], v[3]]  # 뒤쪽 덮개 (상부)
    ]

    # 5. 렌더링
    poly = Poly3DCollection(verts, alpha=0.9, facecolors=color, edgecolors='white', linewidths=0.5)
    ax.add_collection3d(poly)

def visualize_result(obstacle_grid, start_world, goal_world, path_world, resolution=1.0):
    """
    3D 경로 시각화
    """
    print("[Vis] 3D 경로 시각화 생성 중... (Aircraft Model Added)")
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.grid(False) 
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    def to_grid(coord):
        return np.array(coord) / resolution

    start_g = to_grid(start_world)
    goal_g = to_grid(goal_world)
    
    # 1. 장애물 그리기 (Hollow Optimization)
    surface_grid = get_surface_voxels(obstacle_grid)
    ax.voxels(surface_grid, facecolors='#3498db40', edgecolor='#2980b9', linewidth=0.3, shade=True)

    # 2. 경로 및 항공기 그리기
    if path_world:
        path_g = np.array([to_grid(p) for p in path_world])
        
        # 경로선
        ax.plot(path_g[:, 0], path_g[:, 1], path_g[:, 2], 
                color='#00ff00', linewidth=2, linestyle='-', 
                label='Flight Path', zorder=10)
        
        # [수정] 시작점 아이콘 -> 3D 항공기 모델
        # 항공기 방향 벡터 계산 (시작점 -> 첫 번째 웨이포인트)
        if len(path_g) > 1:
            heading = path_g[1] - start_g
        else:
            heading = np.array([1, 0, 0]) # 경로 없으면 x축 방향

        # 항공기 그리기 (크기는 맵 해상도의 3배 정도)
        draw_3d_aircraft(ax, start_g, heading_vec=heading, size=3.0, color='#00ff00')

    else:
        # 경로가 없을 경우 그냥 시작점에 비행기만 그림
        draw_3d_aircraft(ax, start_g, size=3.0, color='#ff0000')

    # 3. 목표점 (Goal)
    ax.scatter(goal_g[0], goal_g[1], goal_g[2], 
               c='#ff00ff', s=300, marker='*', edgecolors='white', linewidth=1.5,
               label='Landing Goal', zorder=20)

    # 4. 설정
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Height (m)')
    ax.set_title('eVTOL Emergency Landing Simulation', color='white', pad=20, fontsize=15)
    
    ax.set_xlim(0, obstacle_grid.shape[0])
    ax.set_ylim(0, obstacle_grid.shape[1])
    ax.set_zlim(0, obstacle_grid.shape[2])

    try:
        ax.set_box_aspect(np.ptp(np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]), axis=1))
    except:
        pass

    # 범례 (커스텀 핸들러 추가)
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#00ff00', lw=2, label='Flight Path'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#00ff00', markersize=10, label='Start (Aircraft)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#ff00ff', markersize=15, label='Goal'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.3)

    plt.tight_layout()
    plt.show()
    print("[Vis] 완료.")
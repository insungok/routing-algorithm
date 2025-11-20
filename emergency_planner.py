import numpy
import time
from a_star_planner import AStarPlanner

try:
    from visualization_utils import visualize_result
except ImportError:
    visualize_result = None

def find_optimal_emergency_landing(
    obstacle_grid, 
    current_pose_world, 
    resolution, 
    landing_size_cells=(3, 3),
    min_glide_distance=5.0,
    safe_margin=1.0
):
    """ 
    [main logics] 안전 거리(Vehicle Size)까지 고려한 최적 탐색

    Param:
        obstacle_grid : 3D Space Information by VIO
        current_pose_world : current 3D Coordinates by EKF

    """
    print(f"[Planner] 플래너 가동 (안전 거리: {safe_margin}m)...")
    start_time = time.time()

    try:
        planner = AStarPlanner(obstacle_grid, resolution, safe_margin=safe_margin)
    except TypeError as e:
        return None, None, float('inf')
    except Exception as e:
        return None, None, float('inf')

    # 1. 후보지 스캔
    ground_map = obstacle_grid[:, :, 0] 
    map_shape = ground_map.shape
    size_x, size_y = landing_size_cells
    candidate_spots_grid = [] 
    
    start_node = planner._world_to_grid(current_pose_world)
    min_dist_sq = (min_glide_distance / resolution) ** 2

    for x in range(map_shape[0] - size_x + 1):
        for y in range(map_shape[1] - size_y + 1):
            if numpy.all(ground_map[x:x+size_x, y:y+size_y] == 0):
                cx = x + size_x // 2
                cy = y + size_y // 2
                if (cx - start_node[0])**2 + (cy - start_node[1])**2 >= min_dist_sq:
                    candidate_spots_grid.append((cx, cy, 0))
                
    if not candidate_spots_grid:
        print("[Planner] 실패: 조건(거리/크기)에 맞는 착륙지가 없습니다.")
        return None, None, float('inf')

    # 2. 경로 탐색
    print(f"[Planner] {len(candidate_spots_grid)}개 후보지 분석 중...")
    min_cost = float('inf')
    best_path = None
    best_goal = None
    
    for goal_node in candidate_spots_grid:
        goal_world = planner._grid_to_world(goal_node)
        path, cost = planner.find_path(current_pose_world, goal_world)
        
        if path is not None and cost < min_cost:
            min_cost = cost
            best_path = path
            best_goal = goal_world
            
    print(f"[Planner] 완료 (소요시간: {time.time() - start_time:.4f}초)")

    if best_path:
        print(f"[Planner] 최적 목표: {numpy.round(best_goal, 2)}, 비용: {min_cost:.2f}")
        return best_path, best_goal, min_cost
    else:
        print("[Planner] 실패: 모든 후보지로 가는 길이 막혀있습니다.")
        return None, None, float('inf')
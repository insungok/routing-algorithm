import numpy as np
from emergency_planner import find_optimal_emergency_landing

try:
    from visualization_utils import visualize_result
except ImportError:
    visualize_result = None

def create_compact_city_map():
    
    # 50x50x20 shape map
    # if you want test other situation, change the variable below

    resolution = 1.0
    shape = (50, 50, 20) # map shape
    grid = np.zeros(shape, dtype=int)

    # 1. 지면(Ground) 전체 차단
    grid[:, :, 0] = 1 

    # 2. 건물 배치 (4개의 블록)
    # 건물 사이 골목길 폭은 약 4~6m 유지
    
    # Block A (좌하단)
    grid[5:20, 5:20, 0:12] = 1
    
    # Block B (우하단)
    grid[30:45, 5:20, 0:10] = 1
    
    # Block C (좌상단, 가장 높음)
    grid[5:20, 30:45, 0:15] = 1
    
    # Block D (우상단)
    grid[30:45, 30:45, 0:8] = 1

    # 3. 추가 장애물 (공중 육교)
    # 중앙 교차로 상공을 가로지르는 구조물
    grid[20:30, 24:26, 6:8] = 1

    # 4. 비상 착륙장 (Safety Zones)
    # 이 구역들만 지면(z=0)을 0으로 뚫어줍니다.

    # Spot 1: 중앙 교차로 (25, 25)
    # 가장 가깝지만 사방이 막혀있어 수직 하강 필요 (위험)
    grid[22:28, 22:28, 0] = 0 
    
    # Spot 2: 남쪽 공터 (25, 2)
    # 건물 A, B 사이의 넓은 진입로
    grid[20:30, 1:8, 0] = 0
    
    # Spot 3: 동쪽 주차장 (48, 25)
    # 건물 B, D 사이 뒤쪽 공간
    grid[46:49, 20:30, 0] = 0

    return grid, resolution

def run_simulation():
    print("=== 도심지(50x50) 비상 착륙 시뮬레이션 ===")
    
    obstacle_grid, grid_res = create_compact_city_map()
    start_xyz = (25.0, 25.0, 18.0) # the center sky
    
    print(f"상황: {start_xyz}에서 비상 상황 발생.")

    # safe_margin=1.0
    best_path, best_goal, min_cost = find_optimal_emergency_landing(
        obstacle_grid, 
        start_xyz, 
        grid_res, 
        landing_size_cells=(3, 3),
        min_glide_distance=10.0,
        safe_margin=1.0 
    )

    # 4. result visualization
    if best_path:
        print(f"\n✅ [결과] 최적 착륙지 선정: {np.round(best_goal, 2)}")
        print(f"      총 이동 거리: {min_cost:.2f}m")
        
        if visualize_result:
            visualize_result(obstacle_grid, start_xyz, best_goal, best_path, grid_res)
        else:
            print("시각화 모듈 없음.")
    else:
        print("\n❌ 실패: 안전한 경로를 찾지 못했습니다.")

if __name__ == "__main__":
    run_simulation()
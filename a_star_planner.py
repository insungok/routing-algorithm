import numpy
import heapq

class AStarPlanner:
    
    def __init__(self, grid, resolution=1.0, safe_margin=0.0):
        self.grid = grid
        self.grid_shape = grid.shape
        self.resolution = float(resolution)
        
        # 안전 거리를 그리드 칸 수(인덱스)로 변환
        self.margin_cells = int(numpy.ceil(safe_margin / self.resolution))
        
        self.motions = [
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1)
        ]
        self.motion_cost = self.resolution

    def _world_to_grid(self, world_coord):
        grid_coord = (numpy.array(world_coord) / self.resolution).astype(int)
        for i in range(3):
            grid_coord[i] = numpy.clip(grid_coord[i], 0, self.grid_shape[i] - 1)
        return tuple(grid_coord)

    def _grid_to_world(self, grid_coord):
        world_coord = (numpy.array(grid_coord) * self.resolution) + (self.resolution / 2.0)
        return world_coord

    def _heuristic(self, a, b):
        return numpy.linalg.norm(numpy.array(a) - numpy.array(b))

    def _is_valid_node(self, node):

        x, y, z = node
        
        # 1. 맵 범위 검사
        if not (0 <= x < self.grid_shape[0] and \
                0 <= y < self.grid_shape[1] and \
                0 <= z < self.grid_shape[2]):
            return False
            
        # 안전 거리(Margin) 범위 계산
        r = self.margin_cells
        
        if r == 0:
            if self.grid[x, y, z] == 1:
                return False
        else:
            x_min = max(0, x - r)
            x_max = min(self.grid_shape[0], x + r + 1)
            y_min = max(0, y - r)
            y_max = min(self.grid_shape[1], y + r + 1)
            z_min = max(0, z - r)
            z_max = min(self.grid_shape[2], z + r + 1)

            if numpy.any(self.grid[x_min:x_max, y_min:y_max, z_min:z_max] == 1):
                return False

        return True

    def _reconstruct_path(self, came_from, current_node):
        path_world = []
        while current_node in came_from:
            path_world.append(self._grid_to_world(current_node))
            current_node = came_from[current_node]
        path_world.append(self._grid_to_world(current_node))
        path_world.reverse()
        return path_world

    def find_path(self, start_world, goal_world):
        start_node = self._world_to_grid(numpy.array(start_world))
        goal_node = self._world_to_grid(numpy.array(goal_world))

        if not self._is_valid_node(start_node) or not self._is_valid_node(goal_node):
            return None, float('inf')

        open_set = [] 
        heapq.heappush(open_set, (0, start_node))
        came_from = {} 
        g_score = {start_node: 0}
        
        f_score_start = self._heuristic(start_node, goal_node)
        
        open_set_hash = {start_node}

        while open_set:
            _, current_node = heapq.heappop(open_set)
            
            if current_node not in open_set_hash:
                 continue
            open_set_hash.remove(current_node)

            if current_node == goal_node:
                final_cost = g_score[current_node]
                path = self._reconstruct_path(came_from, current_node)
                return path, final_cost

            for motion in self.motions:
                neighbor_node = (
                    current_node[0] + motion[0],
                    current_node[1] + motion[1],
                    current_node[2] + motion[2]
                )

                if not self._is_valid_node(neighbor_node):
                    continue
                
                tentative_g_score = g_score.get(current_node, float('inf')) + self.motion_cost

                if tentative_g_score < g_score.get(neighbor_node, float('inf')):
                    came_from[neighbor_node] = current_node
                    g_score[neighbor_node] = tentative_g_score
                    h_score = self._heuristic(neighbor_node, goal_node)
                    f_score = tentative_g_score + h_score
                    
                    if neighbor_node not in open_set_hash:
                        heapq.heappush(open_set, (f_score, neighbor_node))
                        open_set_hash.add(neighbor_node)

        return None, float('inf')
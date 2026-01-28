"""
Scene Loader Module

Provides dataclasses and utilities for loading scene files that define
site obstacles (fountains, edge obstructions, etc.) which block building
placement and cast shadows in sunlight simulation.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import yaml


@dataclass
class Obstacle:
    """
    Represents a rectangular obstacle in the scene.
    
    Obstacles block building placement and cast shadows in the sunlight
    simulation. They are defined by their center position and dimensions.
    
    Attributes:
        name: Human-readable identifier for the obstacle
        x: Center X coordinate (East-West) in meters
        y: Center Y coordinate (North-South) in meters
        width: East-West dimension in meters
        depth: North-South dimension in meters
        height: Vertical height in meters (affects shadow casting)
    """
    name: str
    x: int
    y: int
    width: float
    depth: float
    height: float
    
    def get_footprint_bounds(self) -> Tuple[int, int, int, int]:
        """
        Get the footprint bounding box of the obstacle.
        
        Returns:
            Tuple of (x_min, x_max, y_min, y_max) in integer grid coordinates
        """
        half_w = self.width / 2
        half_d = self.depth / 2
        
        x_min = int(self.x - half_w)
        x_max = int(self.x + half_w)
        y_min = int(self.y - half_d)
        y_max = int(self.y + half_d)
        
        return x_min, x_max, y_min, y_max
    
    def overlaps_building(
        self, 
        bx: int, 
        by: int, 
        building_width: float = 35.0, 
        building_depth: float = 16.0,
        min_spacing: float = 0.0
    ) -> bool:
        """
        Check if a building at (bx, by) would overlap or be too close to this obstacle.
        
        Args:
            bx: Building center X coordinate
            by: Building center Y coordinate
            building_width: Building width (E-W dimension)
            building_depth: Building depth (N-S dimension)
            min_spacing: Minimum required spacing between building and obstacle edges
        
        Returns:
            True if the building overlaps or is too close to the obstacle
        """
        # Calculate edge-to-edge distances
        dx = abs(bx - self.x)
        dy = abs(by - self.y)
        
        # Sum of half-widths (edge-to-edge distance when touching)
        half_width_sum = (building_width + self.width) / 2
        half_depth_sum = (building_depth + self.depth) / 2
        
        # Check for overlap (including minimum spacing)
        x_overlap = dx < half_width_sum + min_spacing
        y_overlap = dy < half_depth_sum + min_spacing
        
        return x_overlap and y_overlap
    
    def to_dict(self) -> dict:
        """Convert obstacle to dictionary representation."""
        return {
            'name': self.name,
            'x': self.x,
            'y': self.y,
            'width': self.width,
            'depth': self.depth,
            'height': self.height,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Obstacle':
        """Create an Obstacle from a dictionary."""
        return cls(
            name=data.get('name', 'unnamed'),
            x=int(data['x']),
            y=int(data['y']),
            width=float(data['width']),
            depth=float(data['depth']),
            height=float(data['height']),
        )


@dataclass
class Scene:
    """
    Represents a complete scene configuration.
    
    A scene defines the site layout including any obstacles that affect
    building placement and sunlight simulation.
    
    Attributes:
        name: Human-readable scene identifier
        description: Optional description of the scene
        obstacles: List of obstacles in the scene
        site_width: Site width in meters (East-West dimension)
        site_height: Site height in meters (North-South dimension)
    """
    name: str
    description: str = ""
    obstacles: List[Obstacle] = field(default_factory=list)
    site_width: int = 200   # Default for backward compatibility
    site_height: int = 200  # Default for backward compatibility
    
    def get_obstacle_positions(self) -> List[Tuple[int, int]]:
        """
        Get list of obstacle center positions.
        
        Returns:
            List of (x, y) tuples for each obstacle
        """
        return [(obs.x, obs.y) for obs in self.obstacles]
    
    def is_position_blocked(
        self, 
        x: int, 
        y: int, 
        building_width: float = 35.0, 
        building_depth: float = 16.0,
        min_spacing: float = 0.0
    ) -> bool:
        """
        Check if a building position is blocked by any obstacle.
        
        Args:
            x: Building center X coordinate
            y: Building center Y coordinate
            building_width: Building width (E-W dimension)
            building_depth: Building depth (N-S dimension)
            min_spacing: Minimum required spacing
        
        Returns:
            True if the position is blocked by any obstacle
        """
        for obstacle in self.obstacles:
            if obstacle.overlaps_building(x, y, building_width, building_depth, min_spacing):
                return True
        return False
    
    def to_dict(self) -> dict:
        """Convert scene to dictionary representation."""
        return {
            'name': self.name,
            'description': self.description,
            'site': {
                'width': self.site_width,
                'height': self.site_height,
            },
            'obstacles': [obs.to_dict() for obs in self.obstacles],
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Scene':
        """Create a Scene from a dictionary."""
        obstacles = [
            Obstacle.from_dict(obs_data) 
            for obs_data in data.get('obstacles', [])
        ]
        # Parse site dimensions with defaults for backward compatibility
        site_data = data.get('site', {})
        return cls(
            name=data.get('name', 'unnamed'),
            description=data.get('description', ''),
            obstacles=obstacles,
            site_width=int(site_data.get('width', 200)),
            site_height=int(site_data.get('height', 200)),
        )
    
    @classmethod
    def empty(cls, site_width: int = 200, site_height: int = 200) -> 'Scene':
        """Create an empty scene with no obstacles.
        
        Args:
            site_width: Site width in meters (default 200)
            site_height: Site height in meters (default 200)
        """
        return cls(
            name='empty',
            description='Empty site with no obstacles',
            obstacles=[],
            site_width=site_width,
            site_height=site_height,
        )


def load_scene(path: str) -> Scene:
    """
    Load a scene from a YAML file.
    
    Args:
        path: Path to the scene YAML file
    
    Returns:
        Scene object loaded from the file
    
    Raises:
        FileNotFoundError: If the scene file does not exist
        yaml.YAMLError: If the file is not valid YAML
    """
    scene_path = Path(path)
    
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {path}")
    
    with open(scene_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    return Scene.from_dict(data)


def save_scene(scene: Scene, path: str) -> None:
    """
    Save a scene to a YAML file.
    
    Args:
        scene: Scene object to save
        path: Path to the output YAML file
    """
    scene_path = Path(path)
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(scene_path, 'w', encoding='utf-8') as f:
        yaml.dump(scene.to_dict(), f, default_flow_style=False, allow_unicode=True)


def get_default_scene_path() -> str:
    """
    Get the default path to the scenes directory.
    
    Returns:
        Path to the scenes directory relative to project root
    """
    return str(Path(__file__).parent.parent / "scenes")


def list_available_scenes(scenes_dir: Optional[str] = None) -> List[str]:
    """
    List all available scene files in the scenes directory.
    
    Args:
        scenes_dir: Optional path to scenes directory. Uses default if None.
    
    Returns:
        List of scene file paths
    """
    if scenes_dir is None:
        scenes_dir = get_default_scene_path()
    
    scenes_path = Path(scenes_dir)
    if not scenes_path.exists():
        return []
    
    return [str(p) for p in scenes_path.glob("*.yaml")]

"""
Serialization Utilities

Functions for saving and loading building layouts and experiment data.
"""
import os
import json
import pickle
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional, Union

import numpy as np


def save_layout(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    filepath: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save a building layout to a JSON file.
    
    Args:
        buildings: List of (x, y) or (x, y, rotation_deg) tuples
        filepath: Path to save the layout
        metadata: Optional metadata dictionary
    """
    serialized_buildings = []
    for building in buildings:
        if len(building) >= 3:
            x, y, rotation = building[0], building[1], building[2]
            serialized_buildings.append({'x': int(x), 'y': int(y), 'rotation': float(rotation)})
        else:
            x, y = building[0], building[1]
            serialized_buildings.append({'x': int(x), 'y': int(y)})
    
    data = {
        'buildings': serialized_buildings,
        'num_buildings': len(buildings),
        'saved_at': datetime.now().isoformat(),
    }
    
    if metadata:
        data['metadata'] = metadata
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_layout(
    filepath: str
) -> Tuple[List[Union[Tuple[int, int], Tuple[int, int, float]]], Dict[str, Any]]:
    """
    Load a building layout from a JSON file.
    
    Args:
        filepath: Path to the layout file
    
    Returns:
        Tuple of (buildings list, metadata dict)
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    buildings = []
    for building in data['buildings']:
        if 'rotation' in building:
            buildings.append((building['x'], building['y'], building['rotation']))
        else:
            buildings.append((building['x'], building['y']))
    metadata = data.get('metadata', {})
    metadata['num_buildings'] = data['num_buildings']
    metadata['saved_at'] = data.get('saved_at')
    
    return buildings, metadata


def save_episode_data(
    episode_data: Dict[str, Any],
    filepath: str,
) -> None:
    """
    Save complete episode data including history.
    
    Args:
        episode_data: Dictionary containing episode information
        filepath: Path to save the data
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_data = _make_serializable(episode_data)
    
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_data, f, indent=2)


def load_episode_data(filepath: str) -> Dict[str, Any]:
    """
    Load episode data from a JSON file.
    
    Args:
        filepath: Path to the episode data file
    
    Returns:
        Episode data dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_evaluation_results(
    results: Dict[str, Any],
    episodes: List[Dict[str, Any]],
    filepath: str,
) -> None:
    """
    Save evaluation results and episode summaries.
    
    Args:
        results: Aggregate evaluation results
        episodes: List of individual episode results
        filepath: Path to save the results
    """
    data = {
        'summary': _make_serializable(results),
        'episodes': [_make_serializable(ep) for ep in episodes],
        'evaluated_at': datetime.now().isoformat(),
    }
    
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_evaluation_results(filepath: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Load evaluation results from a JSON file.
    
    Args:
        filepath: Path to the results file
    
    Returns:
        Tuple of (summary dict, episodes list)
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return data['summary'], data['episodes']


def save_training_state(
    agent_state: Dict[str, Any],
    filepath: str,
) -> None:
    """
    Save training state for resuming later.
    
    This saves additional state not captured in the model checkpoint.
    
    Args:
        agent_state: Dictionary of training state
        filepath: Path to save the state
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(agent_state, f)


def load_training_state(filepath: str) -> Dict[str, Any]:
    """
    Load training state.
    
    Args:
        filepath: Path to the state file
    
    Returns:
        Training state dictionary
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def _make_serializable(obj: Any) -> Any:
    """
    Convert an object to a JSON-serializable format.
    
    Args:
        obj: Object to convert
    
    Returns:
        JSON-serializable version of the object
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif hasattr(obj, '__dict__'):
        return _make_serializable(obj.__dict__)
    else:
        return obj


def export_layout_for_grasshopper(
    buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
    filepath: str,
) -> None:
    """
    Export a building layout in a format suitable for Grasshopper.
    
    Args:
        buildings: List of (x, y) or (x, y, rotation_deg) tuples
        filepath: Path to save the export file
    """
    # Format matching test.py building_dict structure
    coords = [list(building) for building in buildings]
    data = {
        'coords': coords,
        'plot': [[0, 0], [0, 200], [200, 200], [200, 0]],
        'num_buildings': len(buildings),
    }
    
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def import_layout_from_grasshopper(
    filepath: str
) -> List[Union[Tuple[int, int], Tuple[int, int, float]]]:
    """
    Import a building layout from a Grasshopper export file.
    
    Args:
        filepath: Path to the import file
    
    Returns:
        List of (x, y) or (x, y, rotation_deg) tuples
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return [tuple(coord) for coord in data['coords']]


class LayoutDatabase:
    """
    Simple database for storing and retrieving building layouts.
    
    Stores layouts with metadata for later analysis and comparison.
    """
    
    def __init__(self, db_path: str):
        """
        Initialize the layout database.
        
        Args:
            db_path: Path to the database file
        """
        self.db_path = db_path
        self._load_db()
    
    def _load_db(self) -> None:
        """Load the database from disk."""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                self.data = json.load(f)
        else:
            self.data = {'layouts': [], 'metadata': {'created_at': datetime.now().isoformat()}}
    
    def _save_db(self) -> None:
        """Save the database to disk."""
        os.makedirs(os.path.dirname(self.db_path) if os.path.dirname(self.db_path) else '.', exist_ok=True)
        with open(self.db_path, 'w') as f:
            json.dump(self.data, f, indent=2)
    
    def add_layout(
        self,
        buildings: List[Union[Tuple[int, int], Tuple[int, int, float]]],
        reward: float,
        source: str = 'unknown',
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Add a layout to the database.
        
        Args:
            buildings: List of building center coordinates (optionally with rotation)
            reward: Associated reward
            source: Source of the layout (e.g., 'training', 'evaluation')
            tags: Optional list of tags
            metadata: Optional additional metadata
        
        Returns:
            Layout ID
        """
        layout_id = len(self.data['layouts'])
        
        serialized_buildings = []
        for building in buildings:
            if len(building) >= 3:
                x, y, rotation = building[0], building[1], building[2]
                serialized_buildings.append({'x': int(x), 'y': int(y), 'rotation': float(rotation)})
            else:
                x, y = building[0], building[1]
                serialized_buildings.append({'x': int(x), 'y': int(y)})
        
        entry = {
            'id': layout_id,
            'buildings': serialized_buildings,
            'num_buildings': len(buildings),
            'reward': float(reward),
            'source': source,
            'tags': tags or [],
            'metadata': metadata or {},
            'added_at': datetime.now().isoformat(),
        }
        
        self.data['layouts'].append(entry)
        self._save_db()
        
        return layout_id
    
    def get_layout(self, layout_id: int) -> Optional[Dict[str, Any]]:
        """
        Get a layout by ID.
        
        Args:
            layout_id: Layout ID
        
        Returns:
            Layout entry or None if not found
        """
        for layout in self.data['layouts']:
            if layout['id'] == layout_id:
                return layout
        return None
    
    def get_best_layouts(self, n: int = 10) -> List[Dict[str, Any]]:
        """
        Get the top N layouts by reward.
        
        Args:
            n: Number of layouts to return
        
        Returns:
            List of layout entries sorted by reward (descending)
        """
        sorted_layouts = sorted(self.data['layouts'], key=lambda x: x['reward'], reverse=True)
        return sorted_layouts[:n]
    
    def search_by_tags(self, tags: List[str]) -> List[Dict[str, Any]]:
        """
        Search layouts by tags.
        
        Args:
            tags: List of tags to match (any match)
        
        Returns:
            List of matching layout entries
        """
        matching = []
        for layout in self.data['layouts']:
            if any(tag in layout.get('tags', []) for tag in tags):
                matching.append(layout)
        return matching
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        if not self.data['layouts']:
            return {'num_layouts': 0}
        
        rewards = [l['reward'] for l in self.data['layouts']]
        buildings = [l['num_buildings'] for l in self.data['layouts']]
        
        return {
            'num_layouts': len(self.data['layouts']),
            'mean_reward': np.mean(rewards),
            'max_reward': np.max(rewards),
            'min_reward': np.min(rewards),
            'mean_buildings': np.mean(buildings),
            'max_buildings': np.max(buildings),
        }


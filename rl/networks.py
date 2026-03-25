"""
Custom neural network architectures for Building Layout RL.

Provides feature extractors that primarily reason over the spatial layout map
and optionally fuse small frontier-aware scalar context vectors.
"""
from typing import Dict, Type, Union

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _extract_obs_spaces(
    observation_space: Union[spaces.Box, spaces.Dict],
) -> tuple[spaces.Box, Union[spaces.Box, None]]:
    """Return the spatial subspace and optional scalar subspace."""
    if isinstance(observation_space, spaces.Dict):
        spatial_space = observation_space.spaces["spatial"]
        scalar_space = observation_space.spaces.get("scalars")
        if not isinstance(spatial_space, spaces.Box):
            raise TypeError("Expected 'spatial' entry in Dict observation space to be Box")
        if scalar_space is not None and not isinstance(scalar_space, spaces.Box):
            raise TypeError("Expected 'scalars' entry in Dict observation space to be Box")
        return spatial_space, scalar_space
    if isinstance(observation_space, spaces.Box):
        return observation_space, None
    raise TypeError(f"Unsupported observation space type: {type(observation_space)!r}")


def _split_observation_tensor(
    observations: Union[torch.Tensor, Dict[str, torch.Tensor]],
) -> tuple[torch.Tensor, Union[torch.Tensor, None]]:
    """Return the spatial tensor and optional scalar tensor from a batch."""
    if isinstance(observations, dict):
        return observations["spatial"], observations.get("scalars")
    return observations, None


class CustomCNN(BaseFeaturesExtractor):
    """
    Custom CNN feature extractor for the BuildingLayoutEnv.
    
    Designed to handle the (4, 200, 200) observation space with channels for:
    - Occupancy grid
    - Building height grid  
    - Sunlight map
    - Valid action mask
    
    The architecture uses progressive downsampling to capture both local
    building features and global site patterns.
    """
    
    def __init__(
        self,
        observation_space: Union[spaces.Box, spaces.Dict],
        features_dim: int = 256,
    ):
        """
        Initialize the custom CNN feature extractor.
        
        Args:
            observation_space: The observation space of the environment
            features_dim: Number of features extracted by the CNN
        """
        super().__init__(observation_space, features_dim)
        spatial_space, scalar_space = _extract_obs_spaces(observation_space)
        n_input_channels = spatial_space.shape[0]
        self.has_scalar_branch = scalar_space is not None
        self.scalar_features_dim = 0
        
        # CNN architecture with progressive downsampling
        # Input: (batch, 4, 200, 200)
        self.cnn = nn.Sequential(
            # Block 1: 200x200 -> 100x100
            nn.Conv2d(n_input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            # Block 2: 100x100 -> 50x50
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # Block 3: 50x50 -> 25x25
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # Block 4: 25x25 -> 12x12 (with some padding adjustment)
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # Block 5: 12x12 -> 6x6
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # Global pooling to handle variable sizes
            nn.AdaptiveAvgPool2d((4, 4)),
            
            nn.Flatten(),
        )
        
        # Compute shape by doing one forward pass
        with torch.no_grad():
            sample = torch.zeros(1, *spatial_space.shape)
            n_flatten = self.cnn(sample).shape[1]

        linear_input_dim = n_flatten
        if scalar_space is not None:
            scalar_dim = int(np.prod(scalar_space.shape))
            self.scalar_features_dim = max(scalar_dim, features_dim // 4)
            self.scalar_net = nn.Sequential(
                nn.Linear(scalar_dim, self.scalar_features_dim),
                nn.ReLU(),
            )
            linear_input_dim += self.scalar_features_dim
        else:
            self.scalar_net = None
        
        # Linear layer to get desired feature dimension
        self.linear = nn.Sequential(
            nn.Linear(linear_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, features_dim),
            nn.ReLU(),
        )
    
    def forward(self, observations: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Forward pass through the feature extractor.
        
        Args:
            observations: Batch of observations (batch, 4, 200, 200)
        
        Returns:
            Feature tensor of shape (batch, features_dim)
        """
        spatial_obs, scalar_obs = _split_observation_tensor(observations)
        cnn_features = self.cnn(spatial_obs)
        if self.scalar_net is not None and scalar_obs is not None:
            scalar_features = self.scalar_net(scalar_obs)
            cnn_features = torch.cat([cnn_features, scalar_features], dim=1)
        return self.linear(cnn_features)


class LightweightCNN(BaseFeaturesExtractor):
    """
    Lightweight CNN for faster training and inference.
    
    Uses fewer parameters while still capturing essential spatial patterns.
    Suitable for initial experimentation and debugging.
    """
    
    def __init__(
        self,
        observation_space: Union[spaces.Box, spaces.Dict],
        features_dim: int = 128,
    ):
        """
        Initialize the lightweight CNN feature extractor.
        
        Args:
            observation_space: The observation space of the environment
            features_dim: Number of features extracted by the CNN
        """
        super().__init__(observation_space, features_dim)
        spatial_space, scalar_space = _extract_obs_spaces(observation_space)
        n_input_channels = spatial_space.shape[0]
        
        # Simpler CNN with aggressive downsampling
        self.cnn = nn.Sequential(
            # 200x200 -> 50x50
            nn.Conv2d(n_input_channels, 16, kernel_size=7, stride=4, padding=3),
            nn.ReLU(),
            
            # 50x50 -> 12x12
            nn.Conv2d(16, 32, kernel_size=5, stride=4, padding=2),
            nn.ReLU(),
            
            # 12x12 -> 4x4
            nn.Conv2d(32, 64, kernel_size=3, stride=3, padding=1),
            nn.ReLU(),
            
            nn.Flatten(),
        )
        
        # Compute flatten size
        with torch.no_grad():
            sample = torch.zeros(1, *spatial_space.shape)
            n_flatten = self.cnn(sample).shape[1]

        linear_input_dim = n_flatten
        if scalar_space is not None:
            scalar_dim = int(np.prod(scalar_space.shape))
            scalar_features_dim = max(scalar_dim, features_dim // 4)
            self.scalar_net = nn.Sequential(
                nn.Linear(scalar_dim, scalar_features_dim),
                nn.ReLU(),
            )
            linear_input_dim += scalar_features_dim
        else:
            self.scalar_net = None

        self.linear = nn.Sequential(
            nn.Linear(linear_input_dim, features_dim),
            nn.ReLU(),
        )
    
    def forward(self, observations: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Forward pass through the feature extractor."""
        spatial_obs, scalar_obs = _split_observation_tensor(observations)
        features = self.cnn(spatial_obs)
        if self.scalar_net is not None and scalar_obs is not None:
            features = torch.cat([features, self.scalar_net(scalar_obs)], dim=1)
        return self.linear(features)


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class DeepCNN(BaseFeaturesExtractor):
    """
    Deeper CNN with residual connections for complex pattern learning.
    
    Uses residual blocks to enable training deeper networks and capture
    more complex spatial relationships in the building layout.
    """
    
    def __init__(
        self,
        observation_space: Union[spaces.Box, spaces.Dict],
        features_dim: int = 256,
    ):
        """
        Initialize the deep CNN feature extractor.
        
        Args:
            observation_space: The observation space of the environment
            features_dim: Number of features extracted by the CNN
        """
        super().__init__(observation_space, features_dim)
        spatial_space, scalar_space = _extract_obs_spaces(observation_space)
        n_input_channels = spatial_space.shape[0]
        
        # Initial convolution
        self.initial = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        
        # Residual blocks with downsampling
        self.layer1 = self._make_layer(32, 64, stride=2)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        
        # Compute output size
        with torch.no_grad():
            sample = torch.zeros(1, *spatial_space.shape)
            n_flatten = self._forward_cnn(sample).shape[1]

        linear_input_dim = n_flatten
        if scalar_space is not None:
            scalar_dim = int(np.prod(scalar_space.shape))
            scalar_features_dim = max(scalar_dim, features_dim // 4)
            self.scalar_net = nn.Sequential(
                nn.Linear(scalar_dim, scalar_features_dim),
                nn.ReLU(),
            )
            linear_input_dim += scalar_features_dim
        else:
            self.scalar_net = None

        self.fc = nn.Sequential(
            nn.Linear(linear_input_dim, features_dim),
            nn.ReLU(),
        )
    
    def _make_layer(self, in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        """Create a residual layer with optional downsampling."""
        layers = []
        
        # Downsampling convolution
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        
        # Residual block
        layers.append(ResidualBlock(out_channels))
        
        return nn.Sequential(*layers)
    
    def _forward_cnn(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through CNN layers only."""
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return x
    
    def forward(self, observations: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Forward pass through the feature extractor."""
        spatial_obs, scalar_obs = _split_observation_tensor(observations)
        x = self._forward_cnn(spatial_obs)
        if self.scalar_net is not None and scalar_obs is not None:
            x = torch.cat([x, self.scalar_net(scalar_obs)], dim=1)
        return self.fc(x)


# Dictionary mapping network names to classes
NETWORK_REGISTRY: Dict[str, Type[BaseFeaturesExtractor]] = {
    'CustomCNN': CustomCNN,
    'LightweightCNN': LightweightCNN,
    'DeepCNN': DeepCNN,
}


def get_feature_extractor(name: str) -> Type[BaseFeaturesExtractor]:
    """
    Get a feature extractor class by name.
    
    Args:
        name: Name of the feature extractor ('CustomCNN', 'LightweightCNN', 'DeepCNN')
    
    Returns:
        Feature extractor class
    
    Raises:
        ValueError: If name is not in registry
    """
    if name not in NETWORK_REGISTRY:
        raise ValueError(f"Unknown feature extractor: {name}. Available: {list(NETWORK_REGISTRY.keys())}")
    return NETWORK_REGISTRY[name]


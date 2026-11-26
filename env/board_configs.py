"""
Standard Board Configurations for Smart Dice Board Game
Experiment 1: N=30, 3 Snakes, 3 Ladders
Experiment 2: N=50, 5 Snakes, 5 Ladders
Experiment 3: N=100, 8 Snakes, 8 Ladders
"""

BOARD_CONFIGS = {
    "small": {
        "board_size": 30,
        "ladders": {3: 11, 8: 18, 15: 25},
        "snakes": {17: 4, 21: 9, 27: 12},
        "description": "Small Board (N=30, 3 Snakes, 3 Ladders)"
    },
    "medium": {
        "board_size": 50,
        "ladders": {4: 16, 12: 31, 19: 38, 28: 42, 36: 46},
        "snakes": {22: 7, 33: 14, 39: 20, 44: 23, 48: 29},
        "description": "Medium Board (N=50, 5 Snakes, 5 Ladders)"
    },
    "large": {
        "board_size": 100,
        "ladders": {
            4: 25, 13: 46, 33: 49, 42: 63,
            50: 69, 62: 81, 74: 92, 84: 98
        },
        "snakes": {
            27: 5, 40: 3, 43: 18, 54: 31,
            66: 45, 76: 58, 89: 53, 99: 41
        },
        "description": "Large Board (N=100, 8 Snakes, 8 Ladders)"
    }
}

def get_board_config(name_or_size):
    """Retrieve board configuration by key or board size."""
    if isinstance(name_or_size, int):
        for cfg in BOARD_CONFIGS.values():
            if cfg["board_size"] == name_or_size:
                return cfg
        raise ValueError(f"No predefined configuration for board size {name_or_size}")
    if name_or_size in BOARD_CONFIGS:
        return BOARD_CONFIGS[name_or_size]
    raise ValueError(f"Unknown board configuration: {name_or_size}")

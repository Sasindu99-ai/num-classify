"""Small shared helpers: seeding and config logging."""
import json, os, random, platform, sys
import numpy as np


def set_seed(seed=42):
    """Fix every global random source we use."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def write_config(path, cfg):
    """Save settings plus library versions so results can be reproduced."""
    import sklearn, scipy, pandas
    cfg = dict(cfg, python=sys.version.split()[0], platform=platform.platform(),
               numpy=np.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, pandas=pandas.__version__)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)

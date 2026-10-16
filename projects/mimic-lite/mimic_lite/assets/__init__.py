import os

from . import l0_v2, l0_v5

if os.environ.get("MIMIC_LITE_LOCAL_ASSETS_ONLY") != "1":
    from . import atom, g1

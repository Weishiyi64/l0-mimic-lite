import os

from . import l0_v2

if os.environ.get("MIMIC_LITE_LOCAL_ASSETS_ONLY") != "1":
    from . import atom, g1

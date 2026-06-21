from __future__ import annotations

import sys

from white_box_probes.eval_probe import main


if __name__ == "__main__":
    if "--split" not in sys.argv:
        sys.argv.extend(["--split", "ood_test"])
    main()

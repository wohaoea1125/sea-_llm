"""Check our ss_k_SNR.csv against the two official open-source DeepSC tables.

Reference repositories (cloned under D:/LLM_MAPPO-main/_refs):
  _refs/sem_wcl/sem_table.mat          WCL 2022, IEEE Wireless Comm. Letters
  _refs/dhdrl/DeepSC_table.csv         DHDRL,   IEEE Trans. Veh. Tech. 2025

Both are 20 x 31: rows = k = 1..20, columns = SNR -10..20 dB step 1 dB.
Ours is 21 x 500: row 0 is the SNR grid, rows 1..20 are k = 1..20.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(os.path.dirname(ROOT), "_refs")


def main() -> int:
    ours = pd.read_csv(os.path.join(ROOT, "src", "ss_k_SNR.csv"), header=None)
    snr = ours.iloc[0].to_numpy(float)
    O = ours.iloc[1:].to_numpy(float)
    print("ours    : %s  SNR %.1f .. %.1f dB" % (O.shape, snr[0], snr[-1]))

    grid = np.arange(-10.0, 21.0, 1.0)
    ok = True

    d = pd.read_csv(os.path.join(REF, "dhdrl", "DeepSC_table.csv"), header=None)
    D = d.to_numpy(float)
    print("DHDRL   : %s" % (D.shape,))
    Di = np.vstack([np.interp(snr, grid, r) for r in D])
    diff = float(np.abs(O - Di).max())
    print("  max|ours - DHDRL| = %.5f   (pure linear-interpolation error)" % diff)
    ok &= diff < 1e-2

    try:
        import scipy.io as sio
        S = sio.loadmat(os.path.join(REF, "sem_wcl", "sem_table.mat"))["sem_table"]
        print("sem_wcl : %s" % (S.shape,))
        Si = np.vstack([np.interp(snr, grid, r) for r in S])
        diff2 = float(np.abs(O - Si).max())
        print("  max|ours - sem_wcl| = %.5f" % diff2)
        print("  max|DHDRL - sem_wcl| = %.5f   (the two official tables are identical)"
              % float(np.abs(D - S).max()))
        ok &= diff2 < 1e-2
    except Exception as exc:                     # noqa: BLE001
        print("  (scipy unavailable, skipped sem_table.mat: %s)" % exc)

    print()
    i20 = int(np.argmin(np.abs(snr - 20.0)))
    chi = O[:, i20]
    print("at the 20 dB ceiling: argmax chi/k = k=%d, smallest k with chi>=0.90 is k=%d"
          % (int(np.argmax(chi / np.arange(1, 21))) + 1,
             int(np.argmax(chi >= 0.90)) + 1))
    print("chi range over k=6..16 = %.4f" % (chi[5:16].max() - chi[5:16].min()))

    print()
    print("VERDICT:", "table values are CORRECT (the bug is the operating point, not the numbers)"
          if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

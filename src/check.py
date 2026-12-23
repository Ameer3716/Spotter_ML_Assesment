
"""Run the supplied format checker without changing it."""
import subprocess
import sys

from audit import ROOT


if __name__ == "__main__":
    subprocess.run([sys.executable,"score.py","--predictions","validation_predictions.csv",
                    "--december-predictions","data/december_chart_inputs.csv"],cwd=ROOT,check=True)

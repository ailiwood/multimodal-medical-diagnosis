# /home/a/PycharmProjects/crpc/util/logger.py
# ======================================
# util/logger.py
# ======================================
import csv
import os

def log_to_csv(filename, row, header=None):
    file_exists = os.path.exists(filename)
    with open(filename, mode='a', newline='') as f:
        writer = csv.writer(f)
        if (not file_exists) and (header is not None):
            writer.writerow(header)
        writer.writerow(row)

def create_run_dir(base_output_dir, run_name):
    """
    Creates a directory runs/run_<run_name>.
    """
    run_dir = os.path.join(base_output_dir, f"run_{run_name}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

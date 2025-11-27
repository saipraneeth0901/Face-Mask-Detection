import csv
from datetime import datetime

def log_counts(counts, total, logfile='mask_log.csv'):
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(logfile, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([now, counts['mask'], counts['no_mask'], total])
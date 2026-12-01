"""Validate the Tianchi September CSV independently of the forecast code."""
import argparse
import csv
import re
from datetime import date, timedelta


def validate(path):
    with open(path, encoding='utf-8', newline='') as source:
        rows = list(csv.reader(source))
    if len(rows) != 30:
        raise ValueError(f'Expected 30 rows, got {len(rows)}')
    for i, row in enumerate(rows):
        expected = (date(2014, 9, 1) + timedelta(days=i)).strftime('%Y%m%d')
        if len(row) != 3:
            raise ValueError(f'Row {i + 1}: expected exactly 3 columns')
        if row[0] != expected:
            raise ValueError(f'Row {i + 1}: expected date {expected}, got {row[0]!r}')
        if not all(re.fullmatch(r'[0-9]+', amount) for amount in row[1:]):
            raise ValueError(f'Row {i + 1}: purchase/redeem must be nonnegative integers')
    print(f'Submission validated: 30 chronological rows, 3 columns, no header ({path})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', nargs='?', default='outputs/submission.csv')
    args = parser.parse_args()
    validate(args.path)

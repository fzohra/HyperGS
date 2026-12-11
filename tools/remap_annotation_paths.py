"""Rewrite the absolute video/frame paths stored in annotation CSVs.

Every annotation CSV under datasets/annotations/ lists one video (or frame
directory) per line as an absolute path, optionally followed by ",<label>".
Use this to point them at wherever the datasets live on your machine.

Example:
    python tools/remap_annotation_paths.py \
        --old /ibex/project/c2104/datasets/Kinetics-400 \
        --new /data/kinetics400 \
        datasets/annotations/k400/*.csv
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--old', required=True, help='path prefix to replace')
    parser.add_argument('--new', required=True, help='replacement path prefix')
    parser.add_argument('--dry-run', action='store_true', help='report counts without writing')
    parser.add_argument('files', nargs='+', help='annotation CSV files to rewrite in place')
    args = parser.parse_args()

    for path in args.files:
        with open(path) as f:
            lines = f.read().split('\n')
        n = 0
        for i, line in enumerate(lines):
            if line.startswith(args.old):
                lines[i] = args.new + line[len(args.old):]
                n += 1
        print(f'{path}: {n}/{sum(1 for l in lines if l)} lines remapped')
        if n and not args.dry_run:
            with open(path, 'w') as f:
                f.write('\n'.join(lines))


if __name__ == '__main__':
    main()

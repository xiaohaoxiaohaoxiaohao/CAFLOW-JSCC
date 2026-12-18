"""Write the DiffJSCC datalists our baseline configs expect.

The upstream repository ships lists of absolute image paths; those are useless
on another machine, so regenerate them from the split folders:

    python make_datalists.py --data-root /path/to/data
    # -> datalist/CelebAHQ/celeba256_split_{train,val}.list
    # -> datalist/AFHQ/afhq256_{train,val}.list

Run it from the DiffJSCC clone root (the configs reference the lists by
relative path), after copying our configs into `configs/`.
"""
import argparse
import glob
import os


def write_list(files, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for p in files:
            f.write(os.path.abspath(p) + '\n')
    print('%-52s %d images' % (path, len(files)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True,
                    help='the directory exported as LDSC_DATA')
    ap.add_argument('--out-root', default='datalist')
    args = ap.parse_args()

    def split(ds, part):
        d = os.path.join(args.data_root, 'splits', ds, part, 'data')
        return sorted(glob.glob(os.path.join(d, '*.png')))

    write_list(split('celeba_hq_256', 'train'),
               os.path.join(args.out_root, 'CelebAHQ', 'celeba256_split_train.list'))
    write_list(split('celeba_hq_256', 'test'),
               os.path.join(args.out_root, 'CelebAHQ', 'celeba256_split_val.list'))
    write_list(split('afhq_256', 'train'),
               os.path.join(args.out_root, 'AFHQ', 'afhq256_train.list'))
    write_list(split('afhq_256', 'test'),
               os.path.join(args.out_root, 'AFHQ', 'afhq256_val.list'))


if __name__ == '__main__':
    main()
